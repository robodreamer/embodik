// EXPERIMENTAL: TaskSolveMode::kCertifiedBend for solve_position_step().
//
// A CERTIFIED_BEND FrameTask is solved exactly like SCALE. When its position
// error stalls, the solver rolls out a few short candidate detours (waypoint
// sequences that end at the goal) through the unchanged position-step core and
// commits the best one only if the rollout certifies that it ends in a strictly
// better error band while the position-error regression stays within the
// task's budget: at most bend_epsilon (m) above the stall anchor, back to the
// anchor within bend_duration (s), and a regression integral within
// bend_total_budget (m*s) per goal. A runtime monitor aborts the bend and falls
// back to a plain SCALE step if any bound would be exceeded during execution.
//
// Only the primary task's target is bent. Joint limits, collision distance and
// CoM/capture-point constraints are applied by the unchanged core on every
// step, so they are never relaxed. With a zero budget the mode is SCALE.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include <limits>

#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/geometry.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>

#include "kinematics_solver_internal.hpp"

namespace embodik {

namespace {

constexpr std::size_t kStallWindow = 20;    // ticks used for stall detection
constexpr double kStallProgress = 1e-3;     // m of progress over the window
constexpr double kGoalTolerance = 1e-2;     // m: never bend inside this
constexpr double kErrorBand = 1e-2;         // m: lexicographic ranking band
constexpr double kWaypointTolerance = 2e-2; // m: waypoint reached
constexpr double kAmplitudeMargin = 0.9;    // fraction of epsilon used
constexpr int kMaxHorizonSteps = 400;
constexpr int kMaxSearchBackoff = 4; // cooldown up to 16x the stall window
// Async commit is rejected if any joint moved more than this since launch.
constexpr double kStaleJointTolerance = 0.02; // rad
constexpr double kBendClearanceTolerance = 1e-4; // m, as the solver's own collision tolerance
constexpr int kBendBacktrackSteps = 6;

long error_band(double error) {
  return static_cast<long>(std::floor(error / kErrorBand));
}

double position_step_tick(const PositionStepOptions &options,
                          double solver_dt) {
  const double dt = options.dt > 0.0 ? options.dt : solver_dt;
  return dt * static_cast<double>(std::max(1, options.max_steps));
}

void copy_bend_budget(Task &task, const PositionStepOptions &options) {
  task.setBendEpsilon(options.bend_epsilon);
  task.setBendDuration(options.bend_duration);
  task.setBendTotalBudget(options.bend_total_budget);
  task.setBendHorizon(options.bend_horizon);
}

/// Per-call CERTIFIED_BEND options never stick: the task's mode and budget are
/// put back when the call returns, so a later call with another
/// primary_solve_mode does not bend. (A task whose own solve mode was set to
/// CERTIFIED_BEND stays that way: that is an explicit task-level opt-in.)
class BendOptionRestore {
public:
  BendOptionRestore() = default;
  BendOptionRestore(const BendOptionRestore &) = delete;
  BendOptionRestore &operator=(const BendOptionRestore &) = delete;
  ~BendOptionRestore() {
    for (auto it = saved_.rbegin(); it != saved_.rend(); ++it) {
      it->task->setSolveMode(it->mode);
      it->task->setBendEpsilon(it->epsilon);
      it->task->setBendDuration(it->duration);
      it->task->setBendTotalBudget(it->total);
      it->task->setBendHorizon(it->horizon);
    }
  }
  void save(const std::shared_ptr<Task> &task) {
    for (const auto &entry : saved_) {
      if (entry.task == task) {
        return; // first (pre-call) values win
      }
    }
    saved_.push_back({task, task->getSolveMode(), task->getBendEpsilon(),
                      task->getBendDuration(), task->getBendTotalBudget(),
                      task->getBendHorizon()});
  }

private:
  struct Saved {
    std::shared_ptr<Task> task;
    TaskSolveMode mode;
    double epsilon, duration, total, horizon;
  };
  std::vector<Saved> saved_;
};

/// PositionStepOptions::primary_allow_min_error_fallback is a per-call option:
/// solve_position_step() writes it onto the step's target task(s), so the
/// task-level flag of every task is put back when the outermost call returns.
/// A flag set on the task itself (Task::allow_min_error_fallback) is kept.
class FallbackFlagRestore {
public:
  explicit FallbackFlagRestore(const std::vector<std::shared_ptr<Task>> &tasks) {
    saved_.reserve(tasks.size());
    for (const auto &task : tasks) {
      if (task) {
        saved_.emplace_back(task, task->getAllowMinErrorFallback());
      }
    }
  }
  FallbackFlagRestore(const FallbackFlagRestore &) = delete;
  FallbackFlagRestore &operator=(const FallbackFlagRestore &) = delete;
  ~FallbackFlagRestore() {
    for (const auto &item : saved_) {
      item.first->setAllowMinErrorFallback(item.second);
    }
  }

private:
  std::vector<std::pair<std::shared_ptr<Task>, bool>> saved_;
};

/// Mirror apply_position_step_primary_task_options() for CERTIFIED_BEND for the
/// duration of one call (see BendOptionRestore). Returns options with
/// CERTIFIED_BEND mapped to SCALE.
PositionStepOptions
apply_certified_bend_options(const std::shared_ptr<Task> &task,
                             const PositionStepOptions &options,
                             BendOptionRestore &restore) {
  if (options.primary_solve_mode != TaskSolveMode::kCertifiedBend) {
    return options;
  }
  if (task && task->getSolveMode() != TaskSolveMode::kMinError) {
    restore.save(task);
    task->setSolveMode(TaskSolveMode::kCertifiedBend);
    copy_bend_budget(*task, options);
  }
  PositionStepOptions scale_options = options;
  scale_options.primary_solve_mode = TaskSolveMode::kScale;
  return scale_options;
}

// Bend steps can be large (the target is a detour waypoint, not the stalled
// goal), and the solver's collision rows are first order: a 0.1 rad step of a
// 0.3 m link can end ~1 mm inside the margin (RB-Y1 shelf_var #5 in the
// real-time run sat at 28.7 mm for hundreds of ticks). Detour steps therefore
// get an exact post-step check: a step that ends below
// min(margin - tolerance, distance before the step) is shortened along the
// joint-space segment, or held, instead of being applied. Steps that start
// inside the margin may recover as long as they do not get worse. The extra
// scan only runs when the cheap broadphase test already says the step ends
// below the margin, and it is not applied to direct (SCALE) continuation
// steps, so a zero budget stays bit-identical to SCALE.
void guard_bend_step_clearance(KinematicsSolver &solver,
                               const Eigen::VectorXd &q_prev,
                               PositionIKResult &r) {
  const double margin = solver.get_collision_min_distance();
  if (!(margin > 0.0) || r.q_solution.size() != q_prev.size()) {
    return;
  }
  const double limit = margin - kBendClearanceTolerance;
  if (!solver.collision_distance_below(r.q_solution, limit)) {
    return;
  }
  const auto distance = [&](const Eigen::VectorXd &q) {
    const auto d = solver.evaluate_min_collision_distance(q);
    return d ? *d : std::numeric_limits<double>::infinity();
  };
  const double floor_distance = std::min(limit, distance(q_prev)) - 1e-6;
  if (distance(r.q_solution) >= floor_distance) {
    return; // not worse than where it started (recovery) or inside the limit
  }
  const auto &model = solver.robot()->model();
  const Eigen::VectorXd target = r.q_solution;
  double alpha = 0.5;
  for (int i = 0; i < kBendBacktrackSteps; ++i, alpha *= 0.5) {
    const Eigen::VectorXd trial =
        pinocchio::interpolate(model, q_prev, target, alpha);
    if (distance(trial) >= floor_distance) {
      r.q_solution = trial;
      return;
    }
  }
  r.q_solution = q_prev; // safe hold
}

} // namespace

// ---------------------------------------------------------------------------
// Mode scope
// ---------------------------------------------------------------------------

KinematicsSolver::CertifiedBendModeScope::CertifiedBendModeScope(
    const std::vector<std::shared_ptr<Task>> &tasks) {
  for (const auto &task : tasks) {
    if (task && task->getSolveMode() == TaskSolveMode::kCertifiedBend) {
      task->setSolveMode(TaskSolveMode::kScale);
      flipped_.push_back(task.get());
    }
  }
}

KinematicsSolver::CertifiedBendModeScope::~CertifiedBendModeScope() {
  for (Task *task : flipped_) {
    task->setSolveMode(TaskSolveMode::kCertifiedBend);
  }
}

bool KinematicsSolver::CertifiedBendModeScope::contains(
    const Task *task) const {
  return std::find(flipped_.begin(), flipped_.end(), task) != flipped_.end();
}

// ---------------------------------------------------------------------------
// Public diagnostics
// ---------------------------------------------------------------------------

bool KinematicsSolver::certified_bend_enabled() const {
  return std::any_of(tasks_.begin(), tasks_.end(), [](const auto &task) {
    return task && task->getSolveMode() == TaskSolveMode::kCertifiedBend &&
           task->hasBendBudget();
  });
}

double KinematicsSolver::certified_bend_max_delta() const {
  return certified_bend_state_ && certified_bend_state_->active
             ? certified_bend_state_->last_delta
             : 0.0;
}

bool KinematicsSolver::certified_bend_is_expanded() const {
  return certified_bend_state_ && certified_bend_state_->active;
}

double KinematicsSolver::certified_bend_budget_used() const {
  return certified_bend_state_ ? certified_bend_state_->budget_used : 0.0;
}

void KinematicsSolver::reset_certified_bend() {
  certified_bend_state_.reset(); // cancels a pending search; never waits
  certified_bend_task_budgets_.clear();
}

void KinematicsSolver::configure_certified_bend(double rollout_dt_scale,
                                                int commit_delay_ticks,
                                                bool early_stop, bool parallel,
                                                int max_candidates,
                                                bool rollout_stall_recovery,
                                                bool nonblocking_commit) {
  certified_bend_config_.rollout_dt_scale =
      std::isfinite(rollout_dt_scale) ? std::max(1.0, rollout_dt_scale) : 1.0;
  certified_bend_config_.commit_delay_ticks = std::max(0, commit_delay_ticks);
  certified_bend_config_.early_stop = early_stop;
  certified_bend_config_.parallel = parallel;
  certified_bend_config_.max_candidates = std::max(0, max_candidates);
  certified_bend_config_.rollout_stall_recovery = rollout_stall_recovery;
  certified_bend_config_.nonblocking_commit = nonblocking_commit;
}

void KinematicsSolver::set_certified_bend_workers(
    std::vector<std::shared_ptr<KinematicsSolver>> workers) {
  certified_bend_state_.reset(); // cancels any pending certificate
  certified_bend_workers_.clear();
  for (auto &worker : workers) {
    if (worker && worker.get() != this) {
      certified_bend_workers_.push_back(std::move(worker));
    }
  }
}

std::size_t KinematicsSolver::certified_bend_worker_count() const {
  return certified_bend_workers_.size();
}

void KinematicsSolver::configure_certified_bend_recurrence(bool enable, int k,
                                                           double window,
                                                           int sample_every,
                                                           double engage_margin) {
  auto &c = certified_bend_config_;
  c.recurrence = enable;
  c.recurrence_k = std::max(1, k);
  c.recurrence_window = std::isfinite(window) && window > 0.0 ? window : 0.5;
  c.recurrence_sample_every = std::max(1, sample_every);
  c.recurrence_engage_margin =
      std::isfinite(engage_margin) ? std::max(0.0, engage_margin) : 0.02;
  if (certified_bend_state_) {
    certified_bend_state_->detector.reset(); // re-created with the new parameters
  }
}

bool KinematicsSolver::certified_bend_recurrence_fired() const {
  return certified_bend_state_ && certified_bend_state_->detector &&
         certified_bend_state_->detector->fired().has_value();
}

int KinematicsSolver::certified_bend_recurrence_count() const {
  return certified_bend_state_ && certified_bend_state_->detector
             ? certified_bend_state_->detector->count()
             : 0;
}

void KinematicsSolver::configure_certified_bend_all_rejected_alarm(
    bool enable, double horizon, int max_tested, double window,
    int min_windows, double tail, int sample_every, double engage_margin) {
  auto &c = certified_bend_config_;
  const auto positive = [](double v, double fallback) {
    return std::isfinite(v) && v > 0.0 ? v : fallback;
  };
  c.alarm = enable;
  c.alarm_horizon = positive(horizon, 1.0);
  c.alarm_max_tested = std::max(1, max_tested);
  c.alarm_window = positive(window, 0.5);
  c.alarm_min_windows = std::max(1, min_windows);
  c.alarm_tail = positive(tail, 2.0);
  c.alarm_sample_every = std::max(1, sample_every);
  c.alarm_engage_margin =
      std::isfinite(engage_margin) ? std::max(0.0, engage_margin) : 0.02;
}

int KinematicsSolver::certified_bend_alarm_count() const {
  return certified_bend_state_ ? certified_bend_state_->alarm_count : 0;
}

void KinematicsSolver::interrupt_certified_bend() {
  if (!certified_bend_state_) {
    return;
  }
  CertifiedBendState &st = *certified_bend_state_;
  st.pending.reset(); // cancels without waiting
  st.active = false;
  st.last_delta = 0.0;
  st.recent_errors.clear();
  st.search_cooldown = static_cast<int>(kStallWindow);
  st.attempt_tick = -1;
  st.pending_launch_tick = -1;
}

// ---------------------------------------------------------------------------
// Public solve_position_step() wrappers
// ---------------------------------------------------------------------------

PositionIKResult KinematicsSolver::solve_position_step(
    const Eigen::VectorXd &current_q, const Eigen::Matrix4d &target_pose,
    const std::string &frame_task_name, const PositionStepOptions &options) {
  if (position_step_call_depth_ > 0) {
    // Internal retries re-enter here; bending is decided only at top level.
    return solve_position_step_entry(current_q, target_pose, frame_task_name,
                                     options);
  }
  const FallbackFlagRestore fallback_restore(tasks_);
  const auto task = get_task(frame_task_name);
  BendOptionRestore option_restore;
  const PositionStepOptions effective =
      apply_certified_bend_options(task, options, option_restore);
  const CertifiedBendModeScope scope(tasks_);
  const bool bend = task && scope.contains(task.get()) &&
                    task->hasBendBudget() &&
                    std::dynamic_pointer_cast<FrameTask>(task) != nullptr;
  if (!bend) {
    if (certified_bend_state_ &&
        certified_bend_state_->task_name == frame_task_name) {
      certified_bend_state_.reset();
    }
    return solve_position_step_entry(current_q, target_pose, frame_task_name,
                                     effective);
  }
  return solve_position_step_certified_bend(
      current_q, frame_task_name, target_pose, effective,
      [frame_task_name](KinematicsSolver &solver, const Eigen::VectorXd &q,
                        const Eigen::Matrix4d &pose,
                        const PositionStepOptions &step_options) {
        return solver.solve_position_step_entry(q, pose, frame_task_name,
                                                step_options);
      });
}

PositionIKResult KinematicsSolver::solve_position_step(
    const Eigen::VectorXd &current_q, const std::vector<TaskTarget> &targets,
    const PositionStepOptions &options) {
  if (position_step_call_depth_ > 0) {
    return solve_position_step_entry(current_q, targets, options);
  }
  const FallbackFlagRestore fallback_restore(tasks_);
  PositionStepOptions effective = options;
  BendOptionRestore option_restore;
  for (const auto &target : targets) {
    effective = apply_certified_bend_options(get_task(target.task_name),
                                             options, option_restore);
  }
  if (effective.primary_solve_mode == TaskSolveMode::kCertifiedBend) {
    effective.primary_solve_mode = TaskSolveMode::kScale;
  }
  const CertifiedBendModeScope scope(tasks_);
  // One FrameTask target is bent per step; the others run plain SCALE. Keep
  // the current bend task while it is off its goal and still has budget (so its
  // stall window is not reset); otherwise bend the eligible target with the
  // largest remaining error among tasks that still have budget. A task whose
  // budget is spent, or whose searches keep failing, does not hold the slot.
  std::size_t bend_index = targets.size();
  double bend_error = -1.0;
  bool keep_current = false;
  std::size_t demoted = targets.size();
  for (int pass = 0; pass < 2 && bend_index == targets.size(); ++pass) {
    for (std::size_t i = 0; i < targets.size(); ++i) {
      const auto task = get_task(targets[i].task_name);
      if (!(task && scope.contains(task.get()) && task->hasBendBudget())) {
        continue;
      }
      const auto frame_task = std::dynamic_pointer_cast<FrameTask>(task);
      if (frame_task == nullptr) {
        continue;
      }
      const Eigen::Vector3d goal = targets[i].target_pose.block<3, 1>(0, 3);
      const double error =
          (certified_bend_frame_position(frame_task->getFrameName(), current_q) -
           goal)
              .norm();
      const auto budget_it = certified_bend_task_budgets_.find(targets[i].task_name);
      const double used =
          budget_it != certified_bend_task_budgets_.end() &&
                  (budget_it->second.goal - goal).norm() <= 1e-9
              ? budget_it->second.used
              : 0.0;
      if (!(task->getBendTotalBudget() - used > 0.0)) {
        continue; // budget for this goal is spent
      }
      const bool is_current = certified_bend_state_ &&
                              certified_bend_state_->task_name ==
                                  targets[i].task_name;
      if (is_current && pass == 0 && certified_bend_state_->failed_searches >= 2) {
        demoted = i; // two uncertified searches in a row: let another task try
        continue;
      }
      if (is_current && error > kGoalTolerance) {
        bend_index = i;
        keep_current = true;
        break;
      }
      if (!keep_current && error > bend_error) {
        bend_error = error;
        bend_index = i;
      }
    }
    if (bend_index == targets.size() && demoted != targets.size() && pass == 0) {
      demoted = targets.size(); // nothing else eligible: the demoted task retries
      continue;
    }
    break;
  }
  if (bend_index == targets.size()) {
    certified_bend_state_.reset();
    return solve_position_step_entry(current_q, targets, effective);
  }
  return solve_position_step_certified_bend(
      current_q, targets[bend_index].task_name,
      targets[bend_index].target_pose, effective,
      [targets, bend_index](KinematicsSolver &solver, const Eigen::VectorXd &q,
                            const Eigen::Matrix4d &pose,
                            const PositionStepOptions &step_options) {
        std::vector<TaskTarget> bent_targets = targets;
        bent_targets[bend_index].target_pose = pose;
        return solver.solve_position_step_entry(q, bent_targets, step_options);
      });
}

// ---------------------------------------------------------------------------
// Controller
// ---------------------------------------------------------------------------

struct KinematicsSolver::CertifiedBendSnapshot {
  PositionStepMutableStateSnapshot position_step;
  std::optional<PositionStepTargetSignature> target_signature;
  std::unordered_map<std::string, std::array<double, 2>> target_motion_blocks;
  bool target_geometry_moved = true;
  bool target_motion_observed = false;
#ifdef PINOCCHIO_WITH_HPP_FCL
  // Collision query results live in the robot's GeometryData, outside the
  // position-step state. Scans (including evaluate_min_collision_distance and
  // the rollouts) overwrite them and later steps read them back, so a restore
  // on the same solver puts them back too. Not applied across solvers.
  const KinematicsSolver *owner = nullptr;
  bool has_geometry = false;
  decltype(pinocchio::GeometryData::distanceRequests) distance_requests;
  decltype(pinocchio::GeometryData::distanceResults) distance_results;
  decltype(pinocchio::GeometryData::oMg) geometry_placements;
#endif
};

std::shared_ptr<KinematicsSolver::CertifiedBendSnapshot>
KinematicsSolver::capture_certified_bend_snapshot() const {
  auto snapshot = std::make_shared<CertifiedBendSnapshot>();
  snapshot->position_step = capture_position_step_mutable_state();
  snapshot->target_signature = last_position_step_target_signature_;
  snapshot->target_motion_blocks = position_step_target_motion_blocks_;
  snapshot->target_geometry_moved = position_step_target_geometry_moved_;
  snapshot->target_motion_observed = position_step_target_motion_observed_;
#ifdef PINOCCHIO_WITH_HPP_FCL
  snapshot->owner = this;
  if (const auto *geometry = robot_->collision_data()) {
    snapshot->has_geometry = true;
    snapshot->distance_requests = geometry->distanceRequests;
    snapshot->distance_results = geometry->distanceResults;
    snapshot->geometry_placements = geometry->oMg;
  }
#endif
  return snapshot;
}

void KinematicsSolver::restore_certified_bend_snapshot(
    const CertifiedBendSnapshot &snapshot) {
  restore_position_step_mutable_state(snapshot.position_step);
  last_position_step_target_signature_ = snapshot.target_signature;
  position_step_target_motion_blocks_ = snapshot.target_motion_blocks;
  position_step_target_geometry_moved_ = snapshot.target_geometry_moved;
  position_step_target_motion_observed_ = snapshot.target_motion_observed;
#ifdef PINOCCHIO_WITH_HPP_FCL
  if (snapshot.owner == this && snapshot.has_geometry) {
    if (auto *geometry = robot_->collision_data()) {
      if (geometry->distanceResults.size() == snapshot.distance_results.size()) {
        geometry->distanceRequests = snapshot.distance_requests;
        geometry->distanceResults = snapshot.distance_results;
        geometry->oMg = snapshot.geometry_placements;
      }
    }
  }
#endif
}

Eigen::Vector3d
KinematicsSolver::certified_bend_frame_position(const std::string &frame_name,
                                                const Eigen::VectorXd &q) {
  const auto &model = robot_->model();
  if (q.size() != model.nq) {
    return Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
  }
  if (!certified_bend_fk_data_) {
    certified_bend_fk_data_ = std::make_unique<pinocchio::Data>(model);
  }
  // Private Data so bend bookkeeping never touches the robot's state.
  pinocchio::forwardKinematics(model, *certified_bend_fk_data_, q);
  const auto frame_id = model.getFrameId(frame_name);
  pinocchio::updateFramePlacement(model, *certified_bend_fk_data_, frame_id);
  return certified_bend_fk_data_->oMf[frame_id].translation();
}

Eigen::Vector3d KinematicsSolver::certified_bend_waypoint(
    const CertifiedBendPlan &plan, CertifiedBendCursor &cursor,
    const Eigen::Vector3d &position, int max_phase_steps) const {
  while (cursor.phase + 1 < plan.waypoints.size() &&
         ((position - plan.waypoints[cursor.phase]).norm() <
              kWaypointTolerance ||
          cursor.phase_steps >= max_phase_steps)) {
    ++cursor.phase;
    cursor.phase_steps = 0;
  }
  ++cursor.phase_steps;
  return plan.waypoints[cursor.phase];
}

std::vector<KinematicsSolver::CertifiedBendPlan>
KinematicsSolver::certified_bend_candidates(const Eigen::Vector3d &position,
                                            const Eigen::Vector3d &goal,
                                            double anchor,
                                            double epsilon) const {
  std::vector<CertifiedBendPlan> plans;
  plans.push_back({{goal}, certified_bend::CandidateFamily::kDirect}); // direct continuation (no bend)

  std::vector<Eigen::Vector3d> directions;
  const Eigen::Vector3d away = position - goal;
  if (away.norm() > 1e-9) {
    directions.push_back(away.normalized());
  }
  for (int axis = 0; axis < 3; ++axis) {
    for (const double sign : {1.0, -1.0}) {
      Eigen::Vector3d d = Eigen::Vector3d::Zero();
      d[axis] = sign;
      const bool duplicate =
          std::any_of(directions.begin(), directions.end(),
                      [&](const Eigen::Vector3d &e) { return e.dot(d) > 0.99; });
      if (!duplicate) {
        directions.push_back(d);
      }
    }
  }

  // Waypoints stay inside the ball |p - goal| <= anchor + margin * epsilon,
  // so reaching them never needs a regression larger than epsilon.
  const double radius = anchor + kAmplitudeMargin * epsilon;
  const Eigen::Vector3d v = position - goal;
  for (const auto &d : directions) {
    // Largest a >= 0 with |position + a d - goal| <= radius.
    const double b = d.dot(v);
    const double disc = b * b - (v.squaredNorm() - radius * radius);
    if (disc < 0.0) {
      continue;
    }
    const double a = -b + std::sqrt(disc);
    if (a <= kWaypointTolerance) {
      continue;
    }
    const Eigen::Vector3d w1 = position + a * d;
    plans.push_back({{w1, goal}});
    plans.push_back({{w1, goal + kAmplitudeMargin * radius * d, goal}});
  }
  return plans;
}

std::pair<long, double>
KinematicsSolver::certified_bend_closest_pair(const Eigen::VectorXd &q) {
  const double inf = std::numeric_limits<double>::infinity();
#ifdef PINOCCHIO_WITH_HPP_FCL
  const auto &model = robot_->model();
  const RobotModel &robot = *robot_;
  const auto *geometry = robot.collision_model();
  const auto *shared = robot.collision_data();
  if (!robot_->has_collision_geometry() || geometry == nullptr ||
      shared == nullptr || q.size() != model.nq || !q.allFinite()) {
    return {-1, inf};
  }
  if (!certified_bend_fk_data_) {
    certified_bend_fk_data_ = std::make_unique<pinocchio::Data>(model);
  }
  if (!certified_bend_geometry_data_ ||
      certified_bend_geometry_data_->distanceResults.size() !=
          geometry->collisionPairs.size()) {
    certified_bend_geometry_data_ = std::make_unique<pinocchio::GeometryData>(*geometry);
    for (auto &request : certified_bend_geometry_data_->distanceRequests) {
      request.enable_nearest_points = true;
    }
  }
  auto &gdata = *certified_bend_geometry_data_;
  pinocchio::forwardKinematics(model, *certified_bend_fk_data_, q);
  pinocchio::updateGeometryPlacements(model, *certified_bend_fk_data_, *geometry, gdata);
  long best = -1;
  double best_distance = inf;
  for (std::size_t idx = 0; idx < geometry->collisionPairs.size(); ++idx) {
    if (!shared->activeCollisionPairs.empty() && !shared->activeCollisionPairs[idx]) {
      continue;
    }
    pinocchio::computeDistance(*geometry, gdata, idx);
    const double d = gdata.distanceResults[idx].min_distance;
    if (std::isfinite(d) && d < best_distance) {
      best_distance = d;
      best = static_cast<long>(idx);
    }
  }
  return {best, best_distance};
#else
  (void)q;
  return {-1, inf};
#endif
}

certified_bend::ContactAnalysis KinematicsSolver::certified_bend_contact_analysis(
    const Eigen::VectorXd &q, const std::string &frame, const Eigen::Vector3d &goal,
    double near) {
  constexpr std::size_t kMaxContactPairs = 10; // PoC cap on near-active pairs
  constexpr double kLimitTolerance = 0.03;     // rad (m) to a position limit
  certified_bend::ContactAnalysis out;
  const auto &model = robot_->model();
  if (q.size() != model.nq || !q.allFinite() || !model.existFrame(frame)) {
    return out;
  }
  if (!certified_bend_fk_data_) {
    certified_bend_fk_data_ = std::make_unique<pinocchio::Data>(model);
  }
  auto &data = *certified_bend_fk_data_;
  const auto frame_id = model.getFrameId(frame);
  pinocchio::computeJointJacobians(model, data, q); // includes forward kinematics
  pinocchio::updateFramePlacements(model, data);
  Eigen::Matrix<double, 6, Eigen::Dynamic> frame_jacobian(6, model.nv);
  frame_jacobian.setZero();
  pinocchio::getFrameJacobian(model, data, frame_id, pinocchio::LOCAL_WORLD_ALIGNED,
                              frame_jacobian);
  out.frame_jacobian = frame_jacobian.topRows<3>();
  const Eigen::Vector3d p = data.oMf[frame_id].translation();
  const Eigen::Vector3d ug = (goal - p) / std::max((goal - p).norm(), 1e-9);
  out.contact_normal = -ug;

  // Joints that move the bent frame (its kinematic chain).
  const auto parent = model.frames[frame_id].parentJoint;
  std::vector<char> on_chain(static_cast<std::size_t>(model.njoints), 0);
  std::vector<char> chain_column(static_cast<std::size_t>(model.nv), 0);
  for (const auto j : model.supports[parent]) {
    if (j == 0) {
      continue;
    }
    on_chain[j] = 1;
    for (int k = 0; k < model.joints[j].nv(); ++k) {
      chain_column[static_cast<std::size_t>(model.joints[j].idx_v() + k)] = 1;
    }
  }

  struct Row {
    Eigen::VectorXd row;
    double distance;
  };
  std::vector<Row> rows;
#ifdef PINOCCHIO_WITH_HPP_FCL
  const RobotModel &robot = *robot_;
  const auto *geometry = robot.collision_model();
  const auto *shared = robot.collision_data();
  const double min_distance = get_collision_min_distance();
  if (robot_->has_collision_geometry() && geometry != nullptr && shared != nullptr) {
    if (!certified_bend_geometry_data_ ||
        certified_bend_geometry_data_->distanceResults.size() !=
            geometry->collisionPairs.size()) {
      certified_bend_geometry_data_ = std::make_unique<pinocchio::GeometryData>(*geometry);
      for (auto &request : certified_bend_geometry_data_->distanceRequests) {
        request.enable_nearest_points = true;
      }
    }
    auto &gdata = *certified_bend_geometry_data_;
    pinocchio::updateGeometryPlacements(model, data, *geometry, gdata);
    const auto point_jacobian = [&](pinocchio::JointIndex joint,
                                    const Eigen::Vector3d &point) {
      Eigen::MatrixXd J = Eigen::MatrixXd::Zero(3, model.nv);
      if (joint == 0) {
        return J;
      }
      Eigen::Matrix<double, 6, Eigen::Dynamic> jj(6, model.nv);
      jj.setZero();
      pinocchio::getJointJacobian(model, data, joint, pinocchio::LOCAL_WORLD_ALIGNED, jj);
      const Eigen::Vector3d offset = point - data.oMi[joint].translation();
      J = jj.topRows<3>();
      for (Eigen::Index c = 0; c < model.nv; ++c) {
        J.col(c) += jj.bottomRows<3>().col(c).cross(offset);
      }
      return J;
    };
    double best_contact = std::numeric_limits<double>::infinity();
    for (std::size_t idx = 0; idx < geometry->collisionPairs.size(); ++idx) {
      if (!shared->activeCollisionPairs.empty() && !shared->activeCollisionPairs[idx]) {
        continue;
      }
      pinocchio::computeDistance(*geometry, gdata, idx);
      const auto &res = gdata.distanceResults[idx];
      const double d = res.min_distance;
      if (!std::isfinite(d)) {
        continue;
      }
      const auto &pair = geometry->collisionPairs[idx];
      const auto ja = geometry->geometryObjects[pair.first].parentJoint;
      const auto jb = geometry->geometryObjects[pair.second].parentJoint;
      const bool a_chain = on_chain[ja] != 0;
      const bool b_chain = on_chain[jb] != 0;
      if (!a_chain && !b_chain) {
        continue;
      }
      const Eigen::Vector3d pa = res.nearest_points[0].cast<double>();
      const Eigen::Vector3d pb = res.nearest_points[1].cast<double>();
      Eigen::Vector3d n_ab = pa - pb; // increases the distance when pa moves along it
      if (n_ab.norm() < 1e-9) {
        n_ab = -res.normal.cast<double>();
      }
      if (!n_ab.allFinite() || n_ab.norm() < 1e-9) {
        continue;
      }
      n_ab.normalize();
      if (a_chain != b_chain && d < best_contact) {
        best_contact = d;
        out.contact_normal = a_chain ? n_ab : Eigen::Vector3d(-n_ab);
        out.has_contact = true;
      }
      if (min_distance < 0.0 || !(d < min_distance + near)) {
        continue;
      }
      Eigen::VectorXd row =
          (n_ab.transpose() * (point_jacobian(ja, pa) - point_jacobian(jb, pb))).transpose();
      double chain_norm = 0.0;
      for (Eigen::Index c = 0; c < row.size(); ++c) {
        if (chain_column[static_cast<std::size_t>(c)]) {
          chain_norm += row[c] * row[c];
        }
      }
      if (std::sqrt(chain_norm) < 1e-6 || row.norm() < 1e-9) {
        continue;
      }
      rows.push_back({row / row.norm(), d});
    }
  }
#else
  (void)near;
#endif
  std::stable_sort(rows.begin(), rows.end(),
                   [](const Row &a, const Row &b) { return a.distance < b.distance; });
  if (rows.size() > kMaxContactPairs) {
    rows.resize(kMaxContactPairs);
  }
  int keys = static_cast<int>(rows.size());
  std::vector<Eigen::VectorXd> limit_rows;
  for (pinocchio::JointIndex j = 1; j < static_cast<pinocchio::JointIndex>(model.njoints); ++j) {
    if (!on_chain[j] || model.joints[j].nq() != 1 || model.joints[j].nv() != 1) {
      continue;
    }
    const int iq = model.joints[j].idx_q();
    const int iv = model.joints[j].idx_v();
    const double lo = model.lowerPositionLimit[iq];
    const double hi = model.upperPositionLimit[iq];
    bool limited = false;
    if (std::isfinite(lo) && q[iq] - lo < kLimitTolerance) {
      Eigen::VectorXd e = Eigen::VectorXd::Zero(model.nv);
      e[iv] = 1.0;
      limit_rows.push_back(e);
      limited = true;
    }
    if (std::isfinite(hi) && hi - q[iq] < kLimitTolerance) {
      Eigen::VectorXd e = Eigen::VectorXd::Zero(model.nv);
      e[iv] = -1.0;
      limit_rows.push_back(e);
      limited = true;
    }
    keys += limited ? 1 : 0;
  }
  out.rows.resize(static_cast<Eigen::Index>(rows.size() + limit_rows.size()), model.nv);
  Eigen::Index r = 0;
  for (const auto &row : rows) {
    out.rows.row(r++) = row.row.transpose();
  }
  for (const auto &row : limit_rows) {
    out.rows.row(r++) = row.transpose();
  }
  out.distinct_keys = keys;
  return out;
}

std::vector<KinematicsSolver::CertifiedBendPlan>
KinematicsSolver::certified_bend_portfolio_candidates(
    const Eigen::VectorXd &q, const std::string &frame,
    const Eigen::Vector3d &position, const Eigen::Vector3d &goal, double anchor,
    double epsilon, bool *cone_used) {
  const auto contacts = certified_bend_contact_analysis(
      q, frame, goal, certified_bend_config_.portfolio_near);
  certified_bend::PortfolioInfo info;
  const auto generated = certified_bend::portfolio_plans(position, goal, anchor,
                                                         epsilon, contacts, &info);
  std::vector<CertifiedBendPlan> plans;
  plans.reserve(generated.size());
  for (const auto &g : generated) {
    plans.push_back({g.waypoints, g.family});
  }
  if (cone_used != nullptr) {
    *cone_used = info.cone_used;
  }
  return plans;
}

bool KinematicsSolver::certified_bend_handback_rejected(
    Eigen::VectorXd q, const CertifiedBendRolloutSpec &spec,
    const CertifiedBendStepFn &step) {
  certified_bend::HandbackWindows windows(spec.alarm_rule);
  const int every = std::max(1, spec.alarm_rule.sample_every);
  const int tail = std::max(spec.alarm_rule.tail_ticks, spec.alarm_rule.horizon_ticks);
  for (int t = 0; t <= tail; ++t) {
    if (spec.cancel && spec.cancel->load(std::memory_order_relaxed)) {
      return false;
    }
    if (t > 0) {
      PositionIKResult r = step(*this, q, spec.goal_pose, spec.options);
      if (r.status == SolverStatus::kInvalidInput || r.q_solution.size() != q.size()) {
        break;
      }
      q = r.q_solution;
    }
    if (t % every == 0) {
      const auto [code, distance] = certified_bend_closest_pair(q);
      windows.observe(t, code >= 0 && code == spec.alarm_stall_row &&
                             distance < spec.alarm_engage_distance);
    }
    if ((certified_bend_frame_position(spec.frame, q) - spec.goal).norm() < kGoalTolerance) {
      windows.goal_reached();
      break;
    }
  }
  return windows.rejected();
}

// Everything the rollout threads read or write. Threads hold a shared_ptr to
// it (and to their worker solver), so an abandoned search can be dropped by the
// control thread without waiting: the threads see `cancel`, stop at their next
// step and release the memory themselves.
struct KinematicsSolver::CertifiedBendSearch {
  std::vector<CertifiedBendPlan> plans;
  std::vector<CertifiedBendRolloutOutcome> outcomes;
  CertifiedBendRolloutSpec spec;
  CertifiedBendStepFn step;
  Eigen::VectorXd q0;
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
  std::shared_ptr<CertifiedBendSnapshot> launch_state; // main solver at launch
  std::vector<std::size_t> order; // run order over plan indices
  std::atomic<int> unfinished{0}; // rollout threads still running
  std::mutex mutex;
  std::condition_variable cv;
  std::exception_ptr error;
};

// Owner-side handle held by the controller state. Dropping it cancels the
// search; it never waits for the threads.
struct KinematicsSolver::CertifiedBendPending {
  std::shared_ptr<CertifiedBendSearch> search;
  int waited = 0;
  bool joined = false;
  bool deferred = false; // run lazily at the join (non-threaded async)

  ~CertifiedBendPending() {
    if (search && search->spec.cancel) {
      search->spec.cancel->store(true, std::memory_order_relaxed);
    }
  }
};

KinematicsSolver::CertifiedBendRolloutOutcome
KinematicsSolver::run_certified_bend_rollout(
    const CertifiedBendPlan &plan, const Eigen::VectorXd &q0,
    const CertifiedBendRolloutSpec &spec, const CertifiedBendStepFn &step) {
  const CertifiedBendModeScope scope(tasks_);
  CertifiedBendRolloutOutcome outcome;
  Eigen::VectorXd q = q0;
  CertifiedBendCursor cursor;
  double elapsed = 0.0;
  double integral = 0.0;
  double error = spec.anchor;
  std::vector<double> errors;
  const auto pose_at = [&](const Eigen::Vector3d &waypoint) {
    Eigen::Matrix4d pose = spec.goal_pose;
    pose.block<3, 1>(0, 3) = waypoint;
    return pose;
  };
  int steps = 0;
  for (; steps < spec.horizon_steps; ++steps) {
    if (spec.cancel && spec.cancel->load(std::memory_order_relaxed)) {
      outcome.steps = steps;
      return outcome; // abandoned search
    }
    const Eigen::Vector3d waypoint = certified_bend_waypoint(
        plan, cursor, certified_bend_frame_position(spec.frame, q),
        spec.max_phase_steps);
    PositionIKResult r = step(*this, q, pose_at(waypoint), spec.options);
    if (plan.waypoints.size() > 1) {
      guard_bend_step_clearance(*this, q, r);
    }
    // A kCollisionViolated step holds q; it only costs rollout time.
    if (r.status == SolverStatus::kInvalidInput ||
        r.q_solution.size() != q.size()) {
      outcome.steps = steps + 1;
      return outcome;
    }
    q = r.q_solution;
    error = (certified_bend_frame_position(spec.frame, q) - spec.goal).norm();
    const double delta = std::max(0.0, error - spec.anchor);
    if (!(delta <= spec.epsilon) ||
        (elapsed + spec.tick > spec.duration && delta > 0.0) ||
        integral + delta * spec.tick > spec.remaining) {
      outcome.steps = steps + 1;
      return outcome;
    }
    elapsed += spec.tick;
    integral += delta * spec.tick;
    if (spec.stop_flag && spec.stop_flag->load(std::memory_order_relaxed)) {
      outcome.steps = steps + 1;
      return outcome; // another rollout already reached the goal band
    }
    if (spec.prune_bound &&
        integral > spec.prune_bound->load(std::memory_order_relaxed)) {
      outcome.steps = steps + 1;
      return outcome; // cannot beat a finished rollout in the best band
    }
    errors.push_back(error);
    const bool final_phase = cursor.phase + 1 >= plan.waypoints.size();

    if (final_phase && error <= kGoalTolerance) {
      ++steps;
      break;
    }
    if (spec.early_stop && final_phase && errors.size() > kStallWindow &&
        errors[errors.size() - 1 - kStallWindow] - error < kStallProgress) {
      ++steps;
      break; // on the last waypoint and no longer improving
    }
  }
  outcome.feasible = true;
  outcome.final_error = error;
  outcome.integral = integral;
  outcome.steps = steps;
  if (spec.stop_flag && error_band(error) < error_band(spec.anchor)) {
    spec.stop_flag->store(true, std::memory_order_relaxed); // certified
  }
  if (spec.prune_bound && error_band(error) == 0) {
    double seen = spec.prune_bound->load(std::memory_order_relaxed);
    while (integral < seen && !spec.prune_bound->compare_exchange_weak(
                                  seen, integral, std::memory_order_relaxed)) {
    }
  }
  // LOG-ONLY all-rejected alarm: the hand-back tail runs after the certified
  // part and never changes the outcome used for the selection.
  if (spec.alarm && plan.waypoints.size() > 1 &&
      error_band(error) < error_band(spec.anchor)) {
    outcome.alarm_evaluated = true;
    outcome.alarm_rejected = certified_bend_handback_rejected(q, spec, step);
  }
  return outcome;
}

std::shared_ptr<KinematicsSolver::CertifiedBendPending>
KinematicsSolver::start_certified_bend_search(
    std::vector<CertifiedBendPlan> plans, const Eigen::VectorXd &q0,
    const Eigen::Vector3d &position, CertifiedBendRolloutSpec spec,
    CertifiedBendStepFn step) {
  auto pending = std::make_shared<CertifiedBendPending>();
  pending->search = std::make_shared<CertifiedBendSearch>();
  CertifiedBendSearch &search = *pending->search;
  search.plans = std::move(plans);
  search.outcomes.resize(search.plans.size());
  search.spec = std::move(spec);
  search.spec.cancel = std::make_shared<std::atomic<bool>>(false);
  if (certified_bend_config_.prune) {
    search.spec.prune_bound = std::make_shared<std::atomic<double>>(
        std::numeric_limits<double>::infinity());
  }
  {
    // Index 0 (the direct continuation) first, then the priority plans, then
    // the rest in generation order. Outcomes stay indexed by plan, so the
    // selection (and its tie-breaking) does not depend on the run order.
    const std::size_t count = search.plans.size();
    std::vector<char> used(count, 0);
    search.order.reserve(count);
    const auto take = [&](std::size_t index) {
      if (index < count && !used[index]) {
        used[index] = 1;
        search.order.push_back(index);
      }
    };
    take(0);
    for (const int index : certified_bend_config_.plan_priority) {
      if (index > 0) {
        take(static_cast<std::size_t>(index));
      }
    }
    for (std::size_t index = 0; index < count; ++index) {
      take(index);
    }
  }
  if (certified_bend_config_.accept_first) {
    search.spec.stop_flag = std::make_shared<std::atomic<bool>>(false);
  }
  search.step = std::move(step);
  search.q0 = q0;
  search.position = position;

  if (certified_bend_workers_.empty()) {
    // Sequential on this solver; its state is restored after every rollout.
    const auto snapshot = capture_certified_bend_snapshot();
    for (const std::size_t i : search.order) {
      search.outcomes[i] = run_certified_bend_rollout(
          search.plans[i], search.q0, search.spec, search.step);
      restore_certified_bend_snapshot(*snapshot);
    }
    pending->joined = true;
    return pending;
  }

  // Workers start every rollout from this solver's state at the launch tick
  // (stall handler, merit windows, previous velocity, collision caches).
  search.launch_state = capture_certified_bend_snapshot();
  if (!certified_bend_config_.parallel &&
      certified_bend_config_.commit_delay_ticks > 0) {
    pending->deferred = true; // same results as threads, computed at the join
    return pending;
  }
  const std::size_t workers =
      std::min(certified_bend_workers_.size(), search.plans.size());
  if (!certified_bend_config_.parallel) {
    for (std::size_t w = 0; w < workers; ++w) {
      run_certified_bend_worker_share(certified_bend_workers_[w],
                                      pending->search, w, workers);
    }
    pending->joined = true;
    return pending;
  }
  search.unfinished.store(static_cast<int>(workers));
  const auto counter = certified_bend_thread_guard_.counter;
  counter->live.fetch_add(static_cast<int>(workers));
  for (std::size_t w = 0; w < workers; ++w) {
    try {
    std::thread([worker = certified_bend_workers_[w], shared = pending->search,
                 counter, w, workers] {
      try {
        run_certified_bend_worker_share(worker, shared, w, workers);
      } catch (...) {
        std::lock_guard<std::mutex> lock(shared->mutex);
        shared->error = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lock(shared->mutex);
        shared->unfinished.fetch_sub(1);
      }
      shared->cv.notify_all();
      {
        std::lock_guard<std::mutex> lock(counter->mutex);
        counter->live.fetch_sub(1);
      }
      counter->cv.notify_all();
    }).detach();
    } catch (const std::system_error &) {
      // Could not start a thread: run this share here (rare; still correct).
      search.unfinished.fetch_sub(1);
      counter->live.fetch_sub(1);
      run_certified_bend_worker_share(certified_bend_workers_[w],
                                      pending->search, w, workers);
    }
  }
  return pending;
}

void KinematicsSolver::run_certified_bend_worker_share(
    const std::shared_ptr<KinematicsSolver> &worker,
    const std::shared_ptr<CertifiedBendSearch> &search, std::size_t index,
    std::size_t stride) {
  // One share at a time per worker solver: a cancelled search may still be
  // finishing its current step when the next search starts.
  std::lock_guard<std::mutex> run_lock(worker->certified_bend_run_mutex_.mutex);
  // Re-point the snapshot's task entries at this worker's own tasks.
  CertifiedBendSnapshot local = *search->launch_state;
  for (auto &state : local.position_step.task_states) {
    state.task = state.task != nullptr
                     ? worker->get_task(state.task->getName()).get()
                     : nullptr;
  }
  for (std::size_t i = index; i < search->plans.size(); i += stride) {
    if (search->spec.cancel &&
        search->spec.cancel->load(std::memory_order_relaxed)) {
      return;
    }
    worker->restore_certified_bend_snapshot(local); // identical start state
    search->outcomes[i] = worker->run_certified_bend_rollout(
        search->plans[i], search->q0, search->spec, search->step);
  }
}

void KinematicsSolver::finish_certified_bend_search(
    CertifiedBendPending &pending) {
  CertifiedBendSearch &search = *pending.search;
  if (pending.deferred) {
    pending.deferred = false;
    const std::size_t workers =
        std::min(certified_bend_workers_.size(), search.plans.size());
    for (std::size_t w = 0; w < workers; ++w) {
      run_certified_bend_worker_share(certified_bend_workers_[w],
                                      pending.search, w, workers);
    }
  }
  {
    std::unique_lock<std::mutex> lock(search.mutex);
    search.cv.wait(lock, [&] { return search.unfinished.load() == 0; });
    if (search.error) {
      std::rethrow_exception(search.error); // a worker exception
    }
  }
  pending.joined = true;
}

PositionIKResult KinematicsSolver::solve_position_step_certified_bend(
    const Eigen::VectorXd &current_q, const std::string &task_name,
    const Eigen::Matrix4d &goal_pose, const PositionStepOptions &options,
    const CertifiedBendStepFn &step) {
  const auto task = std::dynamic_pointer_cast<FrameTask>(get_task(task_name));
  const CertifiedBendBudget budget{
      task->getBendEpsilon(), task->getBendDuration(),
      task->getBendTotalBudget(), task->getBendHorizon()};
  const std::string &frame = task->getFrameName();
  const Eigen::Vector3d goal = goal_pose.block<3, 1>(0, 3);
  const double tick = position_step_tick(options, dt_);
  const int horizon_steps = std::clamp(
      static_cast<int>(std::ceil(budget.horizon / tick)), 1, kMaxHorizonSteps);
  const int max_phase_steps = std::max(5, horizon_steps / 2);

  if (!certified_bend_state_ || certified_bend_state_->task_name != task_name ||
      (certified_bend_state_->goal_position - goal).norm() > 1e-9) {
    // Dropping the old state cancels its pending search without waiting.
    certified_bend_state_ = CertifiedBendState{};
    certified_bend_state_->task_name = task_name;
    certified_bend_state_->goal_position = goal;
    certified_bend_state_->has_goal = true;
    // Budget is per task and goal: re-selecting a task keeps what it spent.
    const auto spent = certified_bend_task_budgets_.find(task_name);
    if (spent != certified_bend_task_budgets_.end() &&
        (spent->second.goal - goal).norm() <= 1e-9) {
      certified_bend_state_->budget_used = spent->second.used;
    }
  }
  CertifiedBendState &st = *certified_bend_state_;
  const long tick_idx = st.ticks;
  std::vector<long> attempts_now; // bend attempts that ended on this step

  const auto pose_at = [&](const Eigen::Vector3d &waypoint) {
    Eigen::Matrix4d pose = goal_pose;
    pose.block<3, 1>(0, 3) = waypoint;
    return pose;
  };
  const auto error_at = [&](const Eigen::VectorXd &q) {
    return (certified_bend_frame_position(frame, q) - goal).norm();
  };
  const auto step_here = [&](const Eigen::VectorXd &q,
                             const Eigen::Matrix4d &pose) {
    return step(*this, q, pose, options);
  };

  PositionIKResult result;
  int candidates_evaluated = 0;
  int selected_plan = -1;
  long rollout_steps = 0;
  bool certificate_ok = false;
  std::string abort_reason;
  double search_ms = 0.0;
  std::string selected_family;
  bool cone_used_now = false;
  bool alarm_raised = false;
  int alarm_tested = 0;
  const auto elapsed_ms = [](std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - since)
        .count();
  };

  // Keeps the best certified plan (not the direct continuation, index 0) and
  // holds it until it completes or the monitor aborts it.
  const auto commit_best = [&](CertifiedBendPending &pending, double anchor,
                               const std::vector<CertifiedBendRolloutOutcome>
                                   &outcomes,
                               long launch_tick, bool cone_used) {
    const CertifiedBendSearch &search = *pending.search;
    struct Score {
      bool certified = false;
      long band = 0;
      double integral = 0.0;
      int steps = 0;
    };
    const auto better = [](const Score &a, const Score &b) {
      if (a.certified != b.certified) {
        return a.certified;
      }
      if (a.band != b.band) {
        return a.band < b.band;
      }
      if (a.integral != b.integral) {
        return a.integral < b.integral;
      }
      return a.steps < b.steps;
    };
    std::optional<Score> best;
    std::size_t best_index = 0;
    for (std::size_t i = 0; i < outcomes.size(); ++i) {
      if (!outcomes[i].feasible) {
        continue;
      }
      Score score;
      score.band = error_band(outcomes[i].final_error);
      score.certified = score.band < error_band(anchor);
      score.integral = outcomes[i].integral;
      score.steps = outcomes[i].steps;
      if (!best || better(score, *best)) {
        best = score;
        best_index = i;
      }
    }
    candidates_evaluated = static_cast<int>(outcomes.size());
    rollout_steps = 0;
    for (const auto &outcome : outcomes) {
      rollout_steps += outcome.steps;
    }
    selected_plan = best ? static_cast<int>(best_index) : -1;
    cone_used_now = cone_used;
    if (best && best->certified && best_index != 0) {
      certificate_ok = true;
      st.failed_searches = 0;
      st.active = true;
      st.anchor = anchor;
      st.elapsed = 0.0;
      st.integral = 0.0;
      st.last_delta = 0.0;
      st.plan = search.plans[best_index];
      st.certified_time =
          static_cast<double>(outcomes[best_index].steps) * search.spec.tick;
      st.phase = 0;
      st.phase_steps = 0;
      st.attempt_tick = launch_tick;
      selected_family =
          certified_bend::candidate_family_name(search.plans[best_index].family);
      if (certified_bend_config_.alarm) {
        // LOG-ONLY: hand-back test of the certified candidates in rank order
        // (the committed plan first); the alarm is raised when none passes.
        std::vector<std::size_t> eligible;
        std::vector<Score> scores(outcomes.size());
        for (std::size_t i = 1; i < outcomes.size(); ++i) {
          if (!outcomes[i].feasible || !outcomes[i].alarm_evaluated) {
            continue;
          }
          Score s;
          s.band = error_band(outcomes[i].final_error);
          s.certified = s.band < error_band(anchor);
          s.integral = outcomes[i].integral;
          s.steps = outcomes[i].steps;
          if (!s.certified) {
            continue;
          }
          scores[i] = s;
          eligible.push_back(i);
        }
        std::stable_sort(eligible.begin(), eligible.end(),
                         [&](std::size_t a, std::size_t b) {
                           return better(scores[a], scores[b]);
                         });
        bool admitted = false;
        const std::size_t limit = std::min<std::size_t>(
            eligible.size(),
            static_cast<std::size_t>(std::max(1, certified_bend_config_.alarm_max_tested)));
        for (std::size_t k = 0; k < limit; ++k) {
          ++alarm_tested;
          if (!outcomes[eligible[k]].alarm_rejected) {
            admitted = true;
            break;
          }
        }
        alarm_raised = alarm_tested > 0 && !admitted;
        if (alarm_raised) {
          ++st.alarm_count;
        }
      }
    } else {
      ++st.failed_searches;
      attempts_now.push_back(launch_tick);
    }
  };

  if (st.active) {
    // Runtime monitor: step toward the committed waypoint, keep it only if
    // every bound still holds, otherwise abort to a plain SCALE step.
    CertifiedBendCursor cursor{st.phase, st.phase_steps};
    const Eigen::Vector3d waypoint = certified_bend_waypoint(
        st.plan, cursor, certified_bend_frame_position(frame, current_q),
        max_phase_steps);
    const auto snapshot = capture_certified_bend_snapshot();
    PositionIKResult bent = step_here(current_q, pose_at(waypoint));
    guard_bend_step_clearance(*this, current_q, bent);
    const double delta = std::max(0.0, error_at(bent.q_solution) - st.anchor);
    if (!(delta <= budget.epsilon)) {
      abort_reason = "epsilon";
    } else if (st.elapsed + tick > budget.duration && delta > 0.0) {
      abort_reason = "duration";
    } else if (st.budget_used + delta * tick > budget.total_budget) {
      abort_reason = "budget";
    }
    if (abort_reason.empty()) {
      st.phase = cursor.phase;
      st.phase_steps = cursor.phase_steps;
      st.elapsed += tick;
      st.integral += delta * tick;
      st.budget_used += delta * tick;
      st.last_delta = delta;
      result = std::move(bent);
      result.certified_bend_active = true;
      result.certified_bend_delta = delta;
      if (st.phase + 1 >= st.plan.waypoints.size() && delta == 0.0) {
        st.active = false; // back on the goal and below the anchor
        st.recent_errors.clear();
        attempts_now.push_back(st.attempt_tick);
      } else if (st.elapsed + 1e-12 >= st.certified_time) {
        // The rollout that certified this plan ended here, below the anchor's
        // error band. Hand back to SCALE rather than run an uncertified tail.
        st.active = false;
        st.recent_errors.clear();
        attempts_now.push_back(st.attempt_tick);
      }
    } else {
      restore_certified_bend_snapshot(*snapshot);
      result = step_here(current_q, goal_pose);
      st.active = false;
      attempts_now.push_back(st.attempt_tick);
      st.last_delta = 0.0;
      st.recent_errors.clear();
      st.search_cooldown = static_cast<int>(kStallWindow);
    }
  } else {
    result = step_here(current_q, goal_pose);
    const double error = error_at(result.q_solution);
    st.recent_errors.push_back(error);
    if (st.recent_errors.size() > kStallWindow + 1) {
      st.recent_errors.erase(st.recent_errors.begin());
    }
    if (st.search_cooldown > 0) {
      --st.search_cooldown;
    }

    if (st.pending) {
      // Asynchronous certificate: SCALE keeps stepping until the commit tick.
      ++st.pending->waited;
      const auto rollouts_ready = [](const CertifiedBendPending &pd) {
        return pd.search->unfinished.load() == 0;
      };
      // nonblocking_commit never waits for unfinished rollouts: the commit
      // slips to the first later tick on which they are done.
      if (st.pending->waited >= certified_bend_config_.commit_delay_ticks &&
          (!certified_bend_config_.nonblocking_commit ||
           rollouts_ready(*st.pending))) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto pending = st.pending;
        st.pending.reset();
        finish_certified_bend_search(*pending);
        // A certificate is only valid from the state it was rolled out from.
        const bool stale =
            (certified_bend_frame_position(frame, current_q) -
             pending->search->position)
                    .norm() > kWaypointTolerance / 4.0 ||
            (current_q.size() == pending->search->q0.size() &&
             (current_q - pending->search->q0).cwiseAbs().maxCoeff() >
                 kStaleJointTolerance);
        if (stale) {
          ++st.failed_searches;
          attempts_now.push_back(st.pending_launch_tick);
        } else {
          commit_best(*pending, st.pending_anchor, pending->search->outcomes,
                      st.pending_launch_tick, st.pending_cone_used);
        }
        search_ms += elapsed_ms(t0);
      }
    } else {
      const double remaining = budget.total_budget - st.budget_used;
      const bool stalled = st.recent_errors.size() > kStallWindow &&
                           st.recent_errors.front() - error < kStallProgress &&
                           error > kGoalTolerance;
      // kCollisionViolated is a safe hold of the input q, i.e. a stall.
      if (stalled && st.search_cooldown == 0 && remaining > 0.0 &&
          std::isfinite(error) && result.status != SolverStatus::kInvalidInput) {
        const auto t0 = std::chrono::steady_clock::now();
        st.recent_errors.clear();
        // Back off exponentially after searches that certify nothing.
        st.search_cooldown = static_cast<int>(kStallWindow)
                             << std::min(st.failed_searches, kMaxSearchBackoff);
        const double anchor = error;
        const Eigen::VectorXd q0 = result.q_solution;
        const Eigen::Vector3d position = certified_bend_frame_position(frame, q0);
        bool cone_used = false;
        auto plans =
            certified_bend_config_.candidate_set == CertifiedBendCandidateSet::kPortfolio
                ? certified_bend_portfolio_candidates(q0, frame, position, goal,
                                                      anchor, budget.epsilon,
                                                      &cone_used)
                : certified_bend_candidates(position, goal, anchor, budget.epsilon);
        if (certified_bend_config_.max_candidates > 0 &&
            plans.size() >
                static_cast<std::size_t>(certified_bend_config_.max_candidates)) {
          plans.resize(certified_bend_config_.max_candidates);
        }

        const double scale = certified_bend_config_.rollout_dt_scale;
        CertifiedBendRolloutSpec spec;
        spec.frame = frame;
        spec.goal = goal;
        spec.goal_pose = goal_pose;
        spec.options = options;
        // Coarser rollouts run several inner iterations per call; an explicit
        // dt would change some step code paths.
        spec.options.max_steps =
            std::max(1, options.max_steps) * std::max(1, static_cast<int>(std::lround(scale)));
        spec.anchor = anchor;
        spec.remaining = remaining;
        spec.epsilon = budget.epsilon;
        spec.duration = budget.duration;
        spec.tick = position_step_tick(spec.options, dt_);
        spec.horizon_steps = std::clamp(
            static_cast<int>(std::ceil(budget.horizon / spec.tick)), 1,
            kMaxHorizonSteps);
        spec.max_phase_steps = std::max(5, spec.horizon_steps / 2);
        spec.early_stop = certified_bend_config_.early_stop;
        spec.options.stall_recovery =
            options.stall_recovery && certified_bend_config_.rollout_stall_recovery;

        if (certified_bend_config_.alarm) {
          const auto &c = certified_bend_config_;
          const auto ticks_of = [&](double seconds) {
            return std::max(1, static_cast<int>(std::lround(seconds / spec.tick)));
          };
          spec.alarm = true;
          spec.alarm_rule.horizon_ticks = ticks_of(c.alarm_horizon);
          spec.alarm_rule.window_ticks = ticks_of(c.alarm_window);
          spec.alarm_rule.min_windows = std::max(1, c.alarm_min_windows);
          spec.alarm_rule.sample_every = std::max(1, c.alarm_sample_every);
          spec.alarm_rule.tail_ticks =
              std::max(spec.alarm_rule.horizon_ticks, ticks_of(c.alarm_tail));
          spec.alarm_stall_row = certified_bend_closest_pair(q0).first;
          const double md = get_collision_min_distance();
          spec.alarm_engage_distance = (md >= 0.0 ? md : 0.0) + c.alarm_engage_margin;
        }
        auto pending = start_certified_bend_search(
            std::move(plans), q0, position, std::move(spec), step);
        const bool async = !certified_bend_workers_.empty() &&
                           certified_bend_config_.commit_delay_ticks > 0;
        if (async) {
          st.pending = pending;
          st.pending_anchor = anchor;
          st.pending_launch_tick = tick_idx;
          st.pending_cone_used = cone_used;
        } else {
          finish_certified_bend_search(*pending);
          commit_best(*pending, anchor, pending->search->outcomes, tick_idx,
                      cone_used);
        }
        search_ms += elapsed_ms(t0);
      }
    }
  }

  if (certified_bend_config_.recurrence) {
    // Observation only: sample the engaged row of the post-step state and
    // register the attempts that ended on this step (PoC v2e semantics).
    const auto &c = certified_bend_config_;
    if (!st.detector) {
      const int window_ticks =
          std::max(1, static_cast<int>(std::lround(c.recurrence_window / tick)));
      st.detector.emplace(window_ticks, c.recurrence_k);
      st.detector_offset = tick_idx;
    }
    const long idx = tick_idx - st.detector_offset;
    long code = -2;
    if (idx % std::max(1, c.recurrence_sample_every) == 0) {
      const auto [pair, distance] = certified_bend_closest_pair(result.q_solution);
      const double md = get_collision_min_distance();
      code = (pair >= 0 && md >= 0.0 && distance < md + c.recurrence_engage_margin)
                 ? pair
                 : -1;
    }
    st.detector->sample(idx, code);
    for (const long attempt : attempts_now) {
      if (attempt >= 0) {
        st.detector->register_attempt(std::max(0L, attempt - st.detector_offset), idx);
      }
    }
    result.certified_bend_recurrence_count = st.detector->count();
    result.certified_bend_recurrence_fired = st.detector->fired().has_value();
  } else {
    st.detector.reset();
  }
  ++st.ticks;
  result.certified_bend_selected_family = selected_family;
  result.certified_bend_cone_used = cone_used_now;
  result.certified_bend_all_rejected_alarm = alarm_raised;
  result.certified_bend_alarm_tested = alarm_tested;

  certified_bend_task_budgets_[task_name] = {goal, st.budget_used};
  result.certified_bend_enabled = true;
  result.certified_bend_certificate_ok = certificate_ok;
  result.certified_bend_aborted = !abort_reason.empty();
  result.certified_bend_abort_reason = abort_reason;
  result.certified_bend_candidates_evaluated = candidates_evaluated;
  result.certified_bend_selected_plan = selected_plan;
  result.certified_bend_rollout_steps = static_cast<int>(rollout_steps);
  result.certified_bend_budget_used = st.budget_used;
  result.certified_bend_search_pending = st.pending != nullptr;
  result.certified_bend_search_time_ms = search_ms;
  return result;
}

} // namespace embodik
