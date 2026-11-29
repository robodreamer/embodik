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
#include <cmath>
#include <limits>

#include <pinocchio/algorithm/frames.hpp>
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

/// Mirror apply_position_step_primary_task_options() for CERTIFIED_BEND:
/// the option is copied onto the task (with its budget) unless the task is
/// MIN_ERROR. Returns options with CERTIFIED_BEND mapped to SCALE.
PositionStepOptions
apply_certified_bend_options(const std::shared_ptr<Task> &task,
                             const PositionStepOptions &options) {
  if (options.primary_solve_mode != TaskSolveMode::kCertifiedBend) {
    return options;
  }
  if (task && task->getSolveMode() != TaskSolveMode::kMinError) {
    task->setSolveMode(TaskSolveMode::kCertifiedBend);
    copy_bend_budget(*task, options);
  }
  PositionStepOptions scale_options = options;
  scale_options.primary_solve_mode = TaskSolveMode::kScale;
  return scale_options;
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

void KinematicsSolver::reset_certified_bend() { certified_bend_state_.reset(); }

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
  const auto task = get_task(frame_task_name);
  const PositionStepOptions effective =
      apply_certified_bend_options(task, options);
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
      [&](const Eigen::VectorXd &q, const Eigen::Matrix4d &pose) {
        return solve_position_step_entry(q, pose, frame_task_name, effective);
      });
}

PositionIKResult KinematicsSolver::solve_position_step(
    const Eigen::VectorXd &current_q, const std::vector<TaskTarget> &targets,
    const PositionStepOptions &options) {
  if (position_step_call_depth_ > 0) {
    return solve_position_step_entry(current_q, targets, options);
  }
  PositionStepOptions effective = options;
  for (const auto &target : targets) {
    effective = apply_certified_bend_options(get_task(target.task_name),
                                             options);
  }
  if (effective.primary_solve_mode == TaskSolveMode::kCertifiedBend) {
    effective.primary_solve_mode = TaskSolveMode::kScale;
  }
  const CertifiedBendModeScope scope(tasks_);
  // v1 bends the first eligible FrameTask target; others are plain SCALE.
  std::size_t bend_index = targets.size();
  for (std::size_t i = 0; i < targets.size(); ++i) {
    const auto task = get_task(targets[i].task_name);
    if (task && scope.contains(task.get()) && task->hasBendBudget() &&
        std::dynamic_pointer_cast<FrameTask>(task) != nullptr) {
      bend_index = i;
      break;
    }
  }
  if (bend_index == targets.size()) {
    certified_bend_state_.reset();
    return solve_position_step_entry(current_q, targets, effective);
  }
  return solve_position_step_certified_bend(
      current_q, targets[bend_index].task_name,
      targets[bend_index].target_pose, effective,
      [&](const Eigen::VectorXd &q, const Eigen::Matrix4d &pose) {
        std::vector<TaskTarget> bent_targets = targets;
        bent_targets[bend_index].target_pose = pose;
        return solve_position_step_entry(q, bent_targets, effective);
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
};

std::shared_ptr<KinematicsSolver::CertifiedBendSnapshot>
KinematicsSolver::capture_certified_bend_snapshot() const {
  auto snapshot = std::make_shared<CertifiedBendSnapshot>();
  snapshot->position_step = capture_position_step_mutable_state();
  snapshot->target_signature = last_position_step_target_signature_;
  snapshot->target_motion_blocks = position_step_target_motion_blocks_;
  snapshot->target_geometry_moved = position_step_target_geometry_moved_;
  snapshot->target_motion_observed = position_step_target_motion_observed_;
  return snapshot;
}

void KinematicsSolver::restore_certified_bend_snapshot(
    const CertifiedBendSnapshot &snapshot) {
  restore_position_step_mutable_state(snapshot.position_step);
  last_position_step_target_signature_ = snapshot.target_signature;
  position_step_target_motion_blocks_ = snapshot.target_motion_blocks;
  position_step_target_geometry_moved_ = snapshot.target_geometry_moved;
  position_step_target_motion_observed_ = snapshot.target_motion_observed;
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
  plans.push_back({{goal}}); // direct continuation (no bend)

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

template <typename StepFn>
PositionIKResult KinematicsSolver::solve_position_step_certified_bend(
    const Eigen::VectorXd &current_q, const std::string &task_name,
    const Eigen::Matrix4d &goal_pose, const PositionStepOptions &options,
    StepFn &&step) {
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
    certified_bend_state_ = CertifiedBendState{};
    certified_bend_state_->task_name = task_name;
    certified_bend_state_->goal_position = goal;
    certified_bend_state_->has_goal = true;
  }
  CertifiedBendState &st = *certified_bend_state_;

  const auto pose_at = [&](const Eigen::Vector3d &waypoint) {
    Eigen::Matrix4d pose = goal_pose;
    pose.block<3, 1>(0, 3) = waypoint;
    return pose;
  };
  const auto error_at = [&](const Eigen::VectorXd &q) {
    return (certified_bend_frame_position(frame, q) - goal).norm();
  };

  PositionIKResult result;
  int candidates_evaluated = 0;
  bool certificate_ok = false;
  std::string abort_reason;

  if (st.active) {
    // Runtime monitor: step toward the committed waypoint, keep it only if
    // every bound still holds, otherwise abort to a plain SCALE step.
    CertifiedBendCursor cursor{st.phase, st.phase_steps};
    const Eigen::Vector3d waypoint = certified_bend_waypoint(
        st.plan, cursor, certified_bend_frame_position(frame, current_q),
        max_phase_steps);
    const auto snapshot = capture_certified_bend_snapshot();
    PositionIKResult bent = step(current_q, pose_at(waypoint));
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
      }
    } else {
      restore_certified_bend_snapshot(*snapshot);
      result = step(current_q, goal_pose);
      st.active = false;
      st.last_delta = 0.0;
      st.recent_errors.clear();
      st.search_cooldown = static_cast<int>(kStallWindow);
    }
  } else {
    result = step(current_q, goal_pose);
    const double error = error_at(result.q_solution);
    st.recent_errors.push_back(error);
    if (st.recent_errors.size() > kStallWindow + 1) {
      st.recent_errors.erase(st.recent_errors.begin());
    }
    if (st.search_cooldown > 0) {
      --st.search_cooldown;
    }
    const double remaining = budget.total_budget - st.budget_used;
    const bool stalled = st.recent_errors.size() > kStallWindow &&
                         st.recent_errors.front() - error < kStallProgress &&
                         error > kGoalTolerance;
    // kCollisionViolated is a safe hold of the input q, i.e. a stall.
    if (stalled && st.search_cooldown == 0 && remaining > 0.0 &&
        std::isfinite(error) && result.status != SolverStatus::kInvalidInput) {
      // Certificate: sequential short-horizon rollouts from the post-step
      // state, each restored afterwards.
      st.recent_errors.clear();
      // Back off exponentially after searches that certify nothing.
      st.search_cooldown = static_cast<int>(kStallWindow)
                           << std::min(st.failed_searches, kMaxSearchBackoff);
      const double anchor = error;
      const Eigen::VectorXd q0 = result.q_solution;
      const auto snapshot = capture_certified_bend_snapshot();
      const auto plans = certified_bend_candidates(
          certified_bend_frame_position(frame, q0), goal, anchor,
          budget.epsilon);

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
      for (std::size_t i = 0; i < plans.size(); ++i) {
        ++candidates_evaluated;
        Eigen::VectorXd q = q0;
        CertifiedBendCursor cursor;
        double elapsed = 0.0;
        double integral = 0.0;
        double rollout_error = anchor;
        bool feasible = true;
        int steps = 0;
        for (; steps < horizon_steps; ++steps) {
          const Eigen::Vector3d waypoint = certified_bend_waypoint(
              plans[i], cursor, certified_bend_frame_position(frame, q),
              max_phase_steps);
          PositionIKResult r = step(q, pose_at(waypoint));
          // A kCollisionViolated step holds q; it only costs rollout time.
          if (r.status == SolverStatus::kInvalidInput ||
              r.q_solution.size() != q.size()) {
            feasible = false;
            break;
          }
          q = r.q_solution;
          rollout_error = error_at(q);
          const double delta = std::max(0.0, rollout_error - anchor);
          if (!(delta <= budget.epsilon) ||
              (elapsed + tick > budget.duration && delta > 0.0) ||
              integral + delta * tick > remaining) {
            feasible = false;
            break;
          }
          elapsed += tick;
          integral += delta * tick;
          if (cursor.phase + 1 >= plans[i].waypoints.size() &&
              rollout_error <= kGoalTolerance) {
            ++steps;
            break;
          }
        }
        restore_certified_bend_snapshot(*snapshot);
        if (!feasible) {
          continue;
        }
        Score score;
        score.band = error_band(rollout_error);
        score.certified = score.band < error_band(anchor);
        score.integral = integral;
        score.steps = steps;
        if (!best || better(score, *best)) {
          best = score;
          best_index = i;
        }
      }
      // Commit only a certified detour that beats the direct continuation
      // (plan 0); held until it completes or the monitor aborts it.
      if (best && best->certified && best_index != 0) {
        certificate_ok = true;
        st.failed_searches = 0;
        st.active = true;
        st.anchor = anchor;
        st.elapsed = 0.0;
        st.integral = 0.0;
        st.last_delta = 0.0;
        st.plan = plans[best_index];
        st.phase = 0;
        st.phase_steps = 0;
      } else {
        ++st.failed_searches;
      }
    }
  }

  result.certified_bend_enabled = true;
  result.certified_bend_certificate_ok = certificate_ok;
  result.certified_bend_aborted = !abort_reason.empty();
  result.certified_bend_abort_reason = abort_reason;
  result.certified_bend_candidates_evaluated = candidates_evaluated;
  result.certified_bend_budget_used = st.budget_used;
  return result;
}

} // namespace embodik
