/**
 * @file kinematics_solver_position_step.cpp
 * @brief Position and position-step solve paths for KinematicsSolver
 */

#include "kinematics_solver_internal.hpp"
#include <Eigen/LU>
#include <functional>

namespace embodik {

namespace {
// Outer float64 realization must not spend a coarse task-solve tolerance on
// physical velocity/acceleration faces or coupled CoM rows.
constexpr double kOuterComProjectionEpsilon = 1e-10;

// Re-solving changes the candidate: a fraction found for the previous proposal
// need not remove the next proposal's nonlinear merit violation. Ensure every
// rejected retry makes substantial progress through the bounded search.
double priority_retry_contraction(double accepted_fraction) {
  return accepted_fraction > 0.0 ? std::min(0.5, accepted_fraction) : 0.5;
}

struct ScopedPositionStepInterval {
  double &slot;
  double previous;
  ScopedPositionStepInterval(double &target, double value)
      : slot(target), previous(target) { slot = value; }
  ~ScopedPositionStepInterval() { slot = previous; }
};

template <typename ConstraintRows>
bool position_step_velocity_rows_acceptable(
    const ConstraintRows &rows, const Eigen::VectorXd &velocity,
    double tolerance) {
  if (rows.jacobian.cols() != velocity.size() || !velocity.allFinite()) {
    return false;
  }
  const Eigen::VectorXd values = rows.jacobian * velocity;
  return values.allFinite() &&
         (values.array() >= rows.lower_bounds.array() - tolerance).all() &&
         (values.array() <= rows.upper_bounds.array() + tolerance).all();
}

template <typename ComputeRows>
bool position_step_final_com_acceptable(
    RobotModel &robot, double &solver_dt, double outer_dt,
    const Eigen::VectorXd &current_q, const Eigen::VectorXd &candidate_q,
    double tolerance, ComputeRows compute_rows) {
  ScopedPositionStepInterval interval(solver_dt, outer_dt);
  robot.update_configuration(current_q);
  const auto rows = compute_rows();
  robot.update_configuration(candidate_q);
  const Eigen::VectorXd applied_velocity = pinocchio::difference(
      robot.model(), current_q, candidate_q) / outer_dt;
  return !rows.has_value() || position_step_velocity_rows_acceptable(
      *rows, applied_velocity, tolerance);
}

template <typename T> struct ScopedPositionStepCapture {
  T *&slot;
  T *previous;
  ScopedPositionStepCapture(T *&target, T *value)
      : slot(target), previous(target) { slot = value; }
  ~ScopedPositionStepCapture() { slot = previous; }
};

template <typename T> struct ScopedPositionStepValueRestore {
  T &slot;
  T original;
  explicit ScopedPositionStepValueRestore(T &value) : slot(value), original(value) {}
  ~ScopedPositionStepValueRestore() { slot = std::move(original); }
};

bool failed_strict_primary_scale(const VelocitySolverResult &result) {
  return result.status == SolverStatus::kInfeasible &&
         !result.task_scales.empty() && result.task_scales.front() <= 0.0 &&
         std::abs(result.task_scales.front()) <= kSoftInfeasibleScaleHoldThreshold &&
         !result.task_modes_effective.empty() &&
         result.task_modes_effective.front() == TaskSolveMode::kScale &&
         (result.task_used_fallback.empty() || !result.task_used_fallback.front()) &&
         !result.weighted_fallback_used;
}

void retain_failed_primary_metadata(const VelocitySolverResult &failed,
                                    PositionIKResult &result) {
  if (result.status != SolverStatus::kSuccess &&
      result.status != SolverStatus::kNoProgress) return;
  result.status = failed.status;
  result.status_message = failed.status_message;
  result.task_scales = failed.task_scales;
  result.task_errors = failed.task_errors;
  result.task_modes_effective = failed.task_modes_effective;
  result.task_used_fallback = failed.task_used_fallback;
  result.weighted_fallback_used = failed.weighted_fallback_used;
}
} // namespace

KinematicsSolver::PositionStepSeedCorridor
KinematicsSolver::make_position_step_seed_corridor(
    const Eigen::VectorXd &reference_q, double outer_dt) const {
  PositionStepSeedCorridor corridor{reference_q, robot_->get_velocity_limits(),
                                    outer_dt};
  corridor.scalar_velocity_to_config.assign(robot_->nv(), -1);
  const auto &model = robot_->model();
  for (pinocchio::JointIndex joint = 1; joint < model.njoints; ++joint) {
    if (model.nqs[joint] == 1 && model.nvs[joint] == 1) {
      corridor.scalar_velocity_to_config[model.idx_vs[joint]] = model.idx_qs[joint];
    }
  }
  for (const auto &[index, limit] : joint_velocity_limit_overrides_) {
    if (index >= 0 && index < corridor.velocity_limits.size()) {
      corridor.velocity_limits[index] = limit;
    }
  }
  return corridor;
}

bool KinematicsSolver::position_step_seed_corridor_acceptable(
    const Eigen::VectorXd &q) {
  if (position_step_seed_corridor_ == nullptr) return true;
  const auto &corridor = *position_step_seed_corridor_;
  if (!q.allFinite() || q.size() != corridor.reference_q.size() ||
      !corridor.reference_q.allFinite() ||
      corridor.velocity_limits.size() != robot_->nv() ||
      !std::isfinite(corridor.outer_dt) || corridor.outer_dt <= 0.0) return false;
  const auto &mapping = corridor.scalar_velocity_to_config;
  if (mapping.size() < static_cast<std::size_t>(robot_->nv())) return false;
  for (int vi = 0; vi < robot_->nv(); ++vi) {
    const double cap = corridor.velocity_limits[vi];
    if (std::isnan(cap) || cap < 0.0) return false;
    const int qi = mapping[vi];
    if (qi < 0 || qi >= q.size() ||
        !std::isfinite(cap)) continue;
    if (std::abs(q[qi] - corridor.reference_q[qi]) >
        cap * corridor.outer_dt + 1e-10) return false;
  }
  return true;
}

bool KinematicsSolver::refine_position_step_collision_candidate(
    const Eigen::VectorXd &seed, double horizon, Eigen::VectorXd &candidate,
    VelocitySolverResult &velocity,
    const std::function<VelocitySolverResult()> &solve_trial,
    const std::function<Eigen::VectorXd(VelocitySolverResult &)> &integrate_trial) {
  // Explicit original-floor execution only. These local models propose
  // candidates; unchanged nonlinear endpoint checks remain authoritative.
  if (!has_collision_trajectory_floor_anchor() || acceleration_limits_enabled_ ||
      robot_->is_floating_base() || robot_->nq() != robot_->nv() ||
      has_contact_frames() || has_active_velocity_centroidal_hard_constraints() ||
      !std::isfinite(horizon) || horizon <= 0.0 ||
      !std::all_of(robot_->model().joints.begin() + 1, robot_->model().joints.end(),
                   [](const auto &joint) { return joint.nq() == 1 && joint.nv() == 1; }) ||
      candidate.size() != seed.size() || !candidate.allFinite() ||
      (candidate - seed).squaredNorm() <= kCollisionEscapeNormEps) return false;
  const auto before = evaluate_post_step_collision_recovery_margins(seed);
  const auto after = evaluate_post_step_collision_recovery_margins(candidate);
  if (collision_recovery_margins_acceptable(before, after, 0.0)) return false;
  const auto entry = capture_position_step_mutable_state();
  const auto entry_hard = position_step_hard_constraints_
      ? std::optional<PositionStepHardConstraints>(*position_step_hard_constraints_)
      : std::nullopt;
  const auto entry_linear_rows = linear_velocity_constraints_;
  ScopedPositionStepValueRestore restore_rows(linear_velocity_constraints_);
  ScopedPositionStepValueRestore restore_refinement(runtime_config_.refine_partial_scale);
  runtime_config_.refine_partial_scale = true;
  Eigen::VectorXd proposed = candidate;
  for (int retry = 0; retry < 4; ++retry) {
    // Each proposal is linearized at its own pose. Earlier rows are a floor
    // model for a rejected configuration.
    linear_velocity_constraints_ = entry_linear_rows;
    robot_->update_configuration(proposed);
    const auto rows = compute_collision_constraint(horizon);
    if (!rows || rows->jacobian.rows() == 0 || !rows->jacobian.allFinite()) break;
    // Recenter the signed-distance recovery model at the original command
    // state. This changes the redundant realization instead of repeatedly
    // shortening a tangent command that curves through the floor.
    const Eigen::VectorXd offset = rows->jacobian * ((proposed - seed) / horizon);
    const Eigen::VectorXd lower = rows->lower_bounds + offset;
    const Eigen::VectorXd upper = rows->upper_bounds + offset;
    if (!lower.allFinite() || !upper.allFinite()) break;
    append_linear_velocity_constraints(rows->jacobian, lower, upper);
    // Rejected proposals do not accumulate motion history or elasticity.
    restore_position_step_mutable_state(entry);
    robot_->update_configuration(seed);
    auto trial = solve_trial();
    if (trial.status != SolverStatus::kSuccess ||
        trial.joint_velocities.size() != robot_->nv() ||
        !trial.joint_velocities.allFinite()) break;
    proposed = integrate_trial(trial);
    if (!proposed.allFinite() ||
        (proposed - seed).squaredNorm() <= kCollisionEscapeNormEps) break;
    const auto trial_margins = evaluate_post_step_collision_recovery_margins(proposed);
    if (collision_recovery_margins_acceptable(before, trial_margins, 0.0) &&
        linear_position_step_acceptable(seed, proposed)) {
      candidate = proposed;
      velocity = std::move(trial);
      velocity.status_message = "bounded collision-curvature correction accepted";
      robot_->update_configuration(candidate);
      return true;
    }
  }
  restore_position_step_mutable_state(entry);
  if (entry_hard && position_step_hard_constraints_)
    *position_step_hard_constraints_ = *entry_hard;
  robot_->update_configuration(candidate);
  return false;
}

bool KinematicsSolver::make_position_step_escape_candidate(
    const Eigen::VectorXd &step_origin,
    const Eigen::VectorXd &escape_origin,
    const Eigen::VectorXd &proposed_delta, double integration_dt,
    const Eigen::VectorXd &command_origin,
    const PositionStepOptions &options, Eigen::VectorXd &candidate) {
  std::optional<EscapeCandidateTrace> trace;
  if (problem_tracing_enabled_) {
    trace.emplace();
    trace->step_origin = step_origin;
    trace->escape_origin = escape_origin;
    trace->command_origin = command_origin;
    trace->proposed_delta = proposed_delta;
    trace->integration_dt = integration_dt;
    trace->nominal_problem_count = last_problem_trace_.velocity_problems.size();
  }
  const auto finish = [&](bool accepted, const char *rejection_family) {
    if (trace) {
      trace->accepted = accepted;
      trace->first_rejection_family = rejection_family;
      // This shared request trace is not part of speculative state rollback.
      last_problem_trace_.escape_candidates.push_back(std::move(*trace));
    }
    return accepted;
  };
  const auto *hard = position_step_hard_constraints_;
  if (hard == nullptr || !hard->valid)
    return finish(false, "invalid_context");
  if (!std::isfinite(integration_dt)) return finish(false, "nonfinite");
  if (integration_dt <= 0.0 || hard->dt != integration_dt ||
      hard->q.size() != step_origin.size() ||
      (hard->q.array() != step_origin.array()).any() ||
      proposed_delta.size() != robot_->nv())
    return finish(false, "invalid_context");
  if (!proposed_delta.allFinite()) return finish(false, "nonfinite");
  const auto &mapping = velocity_to_config_index_cache();
  std::vector<int> frozen = build_step_locked_indices(options);
  append_unique_indices(frozen, options.integration_zero_velocity_indices);
  for (int vi = 0; vi < robot_->nv(); ++vi) {
    bool any_task = false;
    bool excluded_by_all = true;
    for (const auto &task : tasks_) {
      if (!task || !task->isActive()) continue;
      any_task = true;
      const auto &excluded = task->get_excluded_joint_indices();
      if (std::find(excluded.begin(), excluded.end(), vi) == excluded.end()) {
        excluded_by_all = false;
        break;
      }
    }
    if (any_task && excluded_by_all) frozen.push_back(vi);
  }
  Eigen::VectorXd delta = proposed_delta;
  for (int vi : frozen) {
    if (vi >= 0 && vi < delta.size()) delta[vi] = 0.0;
  }
  if (use_velocity_limits_) {
    const auto limits = robot_->get_velocity_limits();
    double fraction = 1.0;
    for (int vi = 0; vi < delta.size(); ++vi) {
      if (std::abs(delta[vi]) > 0.0 && std::isfinite(limits[vi])) {
        fraction = std::min(fraction,
            integration_dt * std::max(0.0, limits[vi]) / std::abs(delta[vi]));
      }
    }
    delta *= fraction;
  }
  candidate = pinocchio::integrate(robot_->model(), escape_origin, delta);
  auto [lower, upper] = robot_->get_joint_limits();
  if (use_position_limits_) {
    project_scalar_configuration_to_true_joint_limits(
        candidate, lower, upper, mapping, robot_->nv());
  }
  if (trace) {
    trace->candidate_constructed = true;
    trace->candidate_q = candidate;
  }
  if (!candidate.allFinite()) return finish(false, "nonfinite");
  if (!linear_position_step_acceptable(step_origin, candidate))
    return finish(false, "coupled_position");
  const Eigen::VectorXd displacement =
      pinocchio::difference(robot_->model(), step_origin, candidate);
  const Eigen::VectorXd velocity = displacement / integration_dt;
  if (!velocity.allFinite()) return finish(false, "nonfinite");
  constexpr double tolerance = 1e-8;
  for (int vi : frozen) {
    if (vi >= 0 && vi < displacement.size() &&
        std::abs(displacement[vi]) > 1e-12) return finish(false, "locks");
  }
  if (hard->matrix.cols() != velocity.size() ||
      hard->matrix.rows() != hard->lower.size() ||
      hard->matrix.rows() != hard->upper.size())
    return finish(false, "invalid_context");
  const Eigen::VectorXd image = hard->matrix * velocity;
  if (!image.allFinite()) return finish(false, "nonfinite");
  if ((image.array() < hard->lower.array() - tolerance).any() ||
      (image.array() > hard->upper.array() + tolerance).any())
    return finish(false, "hard_rows");
  if (!position_step_seed_corridor_acceptable(candidate))
    return finish(false, "corridor");
  // Direct escapes already enforced all tangent coordinates, including joints
  // without a scalar nq mapping. Preserve that stronger check.
  if (position_step_seed_corridor_ != nullptr) {
    const auto &corridor = *position_step_seed_corridor_;
    const Eigen::VectorXd command_delta = pinocchio::difference(
        robot_->model(), corridor.reference_q, candidate);
    if (!command_delta.allFinite()) return finish(false, "nonfinite");
    if ((command_delta.cwiseAbs().array() >
         corridor.velocity_limits.array() * corridor.outer_dt + tolerance).any())
      return finish(false, "outer_rate_corridor");
  }
  if (options.max_configuration_step_norm > 0.0 &&
      pinocchio::difference(robot_->model(), command_origin, candidate).norm() >
          options.max_configuration_step_norm + tolerance)
    return finish(false, "max_configuration_step_norm");
  const auto before = evaluate_post_step_collision_recovery_margins(step_origin);
  const auto after = evaluate_post_step_collision_recovery_margins(candidate);
  const bool collision_acceptable =
      collision_recovery_margins_acceptable(before, after, 0.0);
  const bool acceptable = collision_acceptable &&
      position_step_com_recovery_acceptable(step_origin, candidate);
  robot_->update_configuration(escape_origin);
  return finish(acceptable,
                acceptable ? "" : (collision_acceptable ? "com" : "collision"));
}

bool KinematicsSolver::position_step_com_recovery_acceptable(
    const Eigen::VectorXd &reference_q,
    const Eigen::VectorXd &candidate_q) {
  if (!com_constraint_.has_value() || !com_constraint_->enabled) {
    return true;
  }
  const auto &cfg = *com_constraint_;
  const auto slacks_at = [&](const Eigen::VectorXd &configuration) {
    robot_->update_configuration(configuration);
    const Eigen::Vector3d com_world = robot_->get_com_position();
    Eigen::MatrixXd A_world = cfg.A;
    Eigen::VectorXd b_world = cfg.b;
    if (cfg.frame_name != "world") {
      const auto frame_pose = robot_->get_frame_pose(cfg.frame_name);
      A_world = cfg.A * frame_pose.rotation().topLeftCorner<2, 2>().transpose();
      b_world.noalias() += A_world * frame_pose.translation().head<2>();
    }
    return Eigen::VectorXd(b_world - A_world * com_world.head<2>());
  };
  const Eigen::VectorXd before = slacks_at(reference_q);
  const Eigen::VectorXd after = slacks_at(candidate_q);
  if (!before.allFinite() || !after.allFinite() || before.size() != after.size()) {
    return false;
  }
  constexpr double kRecoverySlackTolerance = 1e-8;
  for (int row = 0; row < before.size(); ++row) {
    if (after[row] < std::min(0.0, before[row]) - kRecoverySlackTolerance) {
      return false;
    }
  }
  return true;
}

void KinematicsSolver::apply_position_step_primary_task_options(
    const PositionStepOptions &options, Task *task) {
  if (task == nullptr) {
    return;
  }
  if (options.primary_solve_mode != TaskSolveMode::kScale &&
      task->getSolveMode() != TaskSolveMode::kMinError) {
    task->setSolveMode(options.primary_solve_mode);
  }
  if (options.primary_allow_min_error_fallback) {
    task->setAllowMinErrorFallback(true);
  }
}

std::optional<VelocitySolverResult>
KinematicsSolver::apply_position_step_task_metric_projection(
    const Eigen::VectorXd &current_q, double outer_dt,
    const Eigen::VectorXd &first_tick_velocity,
    const std::vector<int> &velocity_lock_indices,
    const std::optional<TorsoPoseConstraintOptions> &torso_constraint,
    const std::vector<PositionStepPriorityConstraintSpec>
        &priority_constraints,
    const Eigen::VectorXd &current_dq,
    Eigen::VectorXd &q_candidate) {
  const auto projection_started = std::chrono::steady_clock::now();
  if (!acceleration_limits_enabled_ || current_q.size() != robot_->nq() ||
      q_candidate.size() != robot_->nq()) {
    return std::nullopt;
  }

  const Eigen::VectorXd predictive_delta =
      pinocchio::difference(robot_->model(), current_q, q_candidate);
  const bool have_terminal_prediction =
      predictive_delta.allFinite() &&
      predictive_delta.squaredNorm() > kCollisionEscapeNormEps;
  const bool have_first_tick_prediction =
      first_tick_velocity.size() == robot_->nv() &&
      first_tick_velocity.allFinite() &&
      first_tick_velocity.squaredNorm() > kCollisionEscapeNormEps;
  if (!have_terminal_prediction && !have_first_tick_prediction) {
    return std::nullopt;
  }

  const double dt_safe = std::max(outer_dt, 1e-9);
  std::optional<Eigen::VectorXd> previous_position_step_current_dq =
      position_step_explicit_current_dq_;
  position_step_explicit_current_dq_ =
      current_dq.size() == robot_->nv()
          ? std::optional<Eigen::VectorXd>(current_dq)
          : std::nullopt;
  struct RestoreProjectionCurrentVelocity {
    std::optional<Eigen::VectorXd> *slot;
    std::optional<Eigen::VectorXd> previous;
    ~RestoreProjectionCurrentVelocity() {
      if (slot != nullptr) {
        *slot = std::move(previous);
      }
    }
  } restore_projection_current_velocity{
      &position_step_explicit_current_dq_,
      std::move(previous_position_step_current_dq)};
  (void)restore_projection_current_velocity;
  const Eigen::VectorXd terminal_predictive_velocity =
      have_terminal_prediction ? predictive_delta / dt_safe
                               : first_tick_velocity;
  const Eigen::VectorXd first_tick_predictive_velocity =
      have_first_tick_prediction ? first_tick_velocity
                                 : terminal_predictive_velocity;
  robot_->update_configuration(current_q);
  // Retain original task-space goals and every velocity override.
  struct ProjectionGoal {
    std::shared_ptr<Task> task;
    Eigen::MatrixXd jacobian;
    Eigen::VectorXd goal;
    Eigen::VectorXd initial_pose_error;
    Eigen::Vector3d desired_position = Eigen::Vector3d::Zero();
    Eigen::Matrix3d desired_rotation = Eigen::Matrix3d::Identity();
    Eigen::Matrix<double, 6, 6> chart = Eigen::Matrix<double, 6, 6>::Identity();
    std::array<bool, 6> correct{};
    bool pose_guide = false;
  };
  std::vector<ProjectionGoal> original_goals;
  const auto current_pose = [](const std::shared_ptr<Task> &task,
                               Eigen::Vector3d *position,
                               Eigen::Matrix3d *rotation) {
    if (const auto *frame = dynamic_cast<const FrameTask *>(task.get())) {
      if (frame->getType() != TaskType::FRAME_POSE) return false;
      *position = frame->getCurrentPosition();
      *rotation = frame->getCurrentOrientation();
    } else if (const auto *relative = dynamic_cast<const RelativeFrameTask *>(task.get())) {
      *position = relative->getCurrentPosition();
      *rotation = relative->getCurrentOrientation();
    } else if (const auto *absolute = dynamic_cast<const AbsoluteFrameTask *>(task.get())) {
      *position = absolute->getCurrentPosition();
      *rotation = absolute->getCurrentOrientation();
    } else return false;
    return position->allFinite() && rotation->allFinite();
  };
  int primary_priority = std::numeric_limits<int>::max();
  for (const auto &task : tasks_)
    if (task && task->isActive()) primary_priority = std::min(primary_priority, task->getPriority());

  bool have_task_objective = false;
  for (auto &task : tasks_) {
    if (!task || !task->isActive()) {
      continue;
    }

    task->update(*robot_);
    const Eigen::MatrixXd jacobian = task->getJacobian();
    const Eigen::VectorXd commanded_velocity = task->getVelocity();
    if (jacobian.cols() != robot_->nv() || jacobian.rows() <= 0 ||
        commanded_velocity.size() != jacobian.rows()) {
      continue;
    }

    const Eigen::VectorXd terminal_task_velocity =
        jacobian * terminal_predictive_velocity;
    const Eigen::VectorXd first_tick_task_velocity =
        jacobian * first_tick_predictive_velocity;
    if (!terminal_task_velocity.allFinite() ||
        !first_tick_task_velocity.allFinite()) {
      continue;
    }
    Eigen::VectorXd projected_velocity =
        Eigen::VectorXd::Zero(commanded_velocity.size());
    const double terminal_prediction_weight =
        position_step_task_terminal_prediction_weight(*task, task->getError());
    const Eigen::VectorXd selected_task_velocity =
        first_tick_task_velocity +
        terminal_prediction_weight *
            (terminal_task_velocity - first_tick_task_velocity);
    const auto protected_spec = std::find_if(
        priority_constraints.begin(), priority_constraints.end(),
        [&](const PositionStepPriorityConstraintSpec &spec) {
          return spec.task.get() == task.get();
        });

    if (task->getType() == TaskType::FRAME_POSE &&
        commanded_velocity.size() == 6) {
      const bool has_linear_command =
          commanded_velocity.head<3>().squaredNorm() >
          kCollisionEscapeNormEps;
      const bool has_angular_command =
          commanded_velocity.tail<3>().squaredNorm() >
          kCollisionEscapeNormEps;
      if (has_linear_command) {
        projected_velocity.head<3>() = selected_task_velocity.head<3>();
      }
      if (has_linear_command || has_angular_command) {
        projected_velocity.tail<3>() = selected_task_velocity.tail<3>();
      }
    } else {
      if (commanded_velocity.squaredNorm() > kCollisionEscapeNormEps) {
        projected_velocity = selected_task_velocity;
      }
    }
    if (protected_spec != priority_constraints.end()) {
      if (commanded_velocity.size() >= 6) {
        if (protected_spec->position_tolerance > 0.0) {
          projected_velocity.head<3>() = commanded_velocity.head<3>();
        }
        if (protected_spec->orientation_tolerance > 0.0) {
          projected_velocity.segment<3>(3) =
              commanded_velocity.segment<3>(3);
        }
      } else if (commanded_velocity.size() >= 3) {
        const bool orientation_only =
            task->getType() == TaskType::FRAME_ORIENTATION;
        const double protected_tolerance =
            orientation_only ? protected_spec->orientation_tolerance
                             : protected_spec->position_tolerance;
        if (protected_tolerance > 0.0) {
          projected_velocity.head<3>() = commanded_velocity.head<3>();
        }
      }
    }
    task->setPositionStepTargetVelocity(projected_velocity);
    ProjectionGoal saved;
    saved.task = task;
    saved.jacobian = jacobian;
    saved.goal = projected_velocity;
    saved.initial_pose_error = task->getError();
    Eigen::Vector3d position;
    Eigen::Matrix3d rotation;
    if (task->getPriority() == primary_priority &&
        task->getSolveMode() == TaskSolveMode::kMinError &&
        jacobian.rows() == 6 && projected_velocity.size() == 6 &&
        current_pose(task, &position, &rotation)) {
      saved.pose_guide = true;
      // Match the projection's existing commanded-block activation. A zero
      // command or a removed physical row must not acquire a new objective.
      const bool linear_command = commanded_velocity.head<3>().squaredNorm() > kCollisionEscapeNormEps;
      const bool angular_command = commanded_velocity.tail<3>().squaredNorm() > kCollisionEscapeNormEps;
      for (int axis = 0; axis < 3; ++axis)
        saved.correct[axis] = linear_command && jacobian.row(axis).squaredNorm() > 0.0;
      const bool complete_orientation =
          jacobian.row(3).squaredNorm() > 0.0 && jacobian.row(4).squaredNorm() > 0.0 &&
          jacobian.row(5).squaredNorm() > 0.0;
      for (int axis = 3; axis < 6; ++axis)
        saved.correct[axis] = (linear_command || angular_command) && complete_orientation;
      saved.desired_position = position + dt_safe * projected_velocity.head<3>();
      saved.desired_rotation = pinocchio::exp3(dt_safe * projected_velocity.tail<3>()) * rotation;
      const Eigen::Vector3d angle = pinocchio::log3(saved.desired_rotation * rotation.transpose());
      const double theta = angle.norm();
      if (!angle.allFinite() || theta >= std::acos(-1.0) - 1e-6) saved.correct.fill(false);
      else {
        Eigen::Matrix3d cross;
        cross << 0.0, -angle.z(), angle.y(), angle.z(), 0.0, -angle.x(), -angle.y(), angle.x(), 0.0;
        const double coefficient = theta < 1e-4
            ? 1.0 / 12.0 + theta * theta / 720.0
            : 1.0 / (theta * theta) - (1.0 + std::cos(theta)) / (2.0 * theta * std::sin(theta));
        saved.chart.bottomRightCorner<3, 3>() += 0.5 * cross + coefficient * cross * cross;
      }
    }
    original_goals.push_back(std::move(saved));

    have_task_objective = true;
  }
  if (!have_task_objective) {
    return std::nullopt;
  }

  const auto projection_frozen_locks = position_step_locked_indices_;
  std::vector<std::pair<Task *, std::optional<Eigen::VectorXd>>> projection_overrides;
  for (const auto &task : tasks_) if (task)
    projection_overrides.emplace_back(task.get(), task->target_velocity_);
  std::optional<PositionStepMutableStateSnapshot> projection_entry_state;
  if (std::any_of(original_goals.begin(), original_goals.end(), [](const auto &goal) {
        return goal.pose_guide && std::any_of(goal.correct.begin(), goal.correct.end(),
            [](bool value) { return value; }); }))
    projection_entry_state = capture_position_step_mutable_state();

  pending_velocity_lock_indices_ = velocity_lock_indices;
  pending_step_torso_constraint_ = torso_constraint;
  pending_step_validation_dt_ = dt_safe;
  pending_position_step_priority_constraints_ = priority_constraints;
  pending_reuse_current_kinematics_ = true;
  pending_position_step_acceleration_limits_ = true;
  VelocitySolverResult projected = solve_velocity(current_q, true);
  projected = retry_auto_task_layout_as_split_if_needed(
      current_q, std::move(projected), velocity_lock_indices,
      torso_constraint, dt_safe, priority_constraints, true);
  if (projected.joint_velocities.size() != robot_->nv() ||
      !projected.joint_velocities.allFinite()) {
    robot_->update_configuration(q_candidate);
    projected.computation_time_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - projection_started).count();
    return projected;
  }

  q_candidate = pinocchio::integrate(
      robot_->model(), current_q, dt_safe * projected.joint_velocities);
  if (use_position_limits_) {
    auto [q_min, q_max] = robot_->get_joint_limits();
    project_scalar_configuration_to_true_joint_limits(
        q_candidate, q_min, q_max, velocity_to_config_index_cache(),
        robot_->nv());
  }
  robot_->update_configuration(q_candidate);
  // Geometric endpoint intent is fixed above. Speculations only change the
  // primary MIN_ERROR velocity override, never target poses, SCALE goals, or
  // lower-task goals. The caller's existing final nonlinear guards still run.
  const bool have_guide = std::any_of(original_goals.begin(), original_goals.end(),
      [](const auto &goal) { return goal.pose_guide &&
          std::any_of(goal.correct.begin(), goal.correct.end(), [](bool value) { return value; }); });
  if (projection_entry_state && have_guide && projected.status == SolverStatus::kSuccess &&
      acceleration_limits_.size() == robot_->nv() && !projected.weighted_fallback_used &&
      (current_dq.size() == robot_->nv() ? current_dq.allFinite() :
       (projection_entry_state->previous_dq.size() == robot_->nv() &&
        projection_entry_state->previous_dq.allFinite()))) {
    auto best_state = capture_position_step_mutable_state();
    const Eigen::VectorXd frozen_history = current_dq.size() == robot_->nv()
        ? current_dq : projection_entry_state->previous_dq;
    const auto original_matrices = scratch_jacobians_;
    const auto original_objectives = scratch_goals_;
    const auto original_configs = scratch_objective_configs_;
    const auto original_layout = projected.active_task_layout;
    unsigned int attempted_iterations = projected.iterations;
    double solver_time = projected.solver_computation_time_ms;
    double kinematics_time = projected.pinocchio_kinematics_time_ms;
    double task_time = projected.task_update_time_ms;
    double setup_time = projected.constraint_setup_time_ms;
    double collision_time = projected.collision_constraint_time_ms;
    const auto restore_goals = [&]() {
      for (const auto &saved : projection_overrides) saved.first->target_velocity_ = saved.second;
    };
    const auto endpoint_residuals = [&](const Eigen::VectorXd &candidate,
                                       std::vector<Eigen::VectorXd> *errors) {
      robot_->update_configuration(candidate);
      errors->clear();
      double squared = 0.0;
      for (const auto &goal : original_goals) {
        goal.task->update(*robot_);
        Eigen::VectorXd error = Eigen::VectorXd::Zero(goal.goal.size());
        if (goal.pose_guide) {
          Eigen::Vector3d position;
          Eigen::Matrix3d rotation;
          if (!current_pose(goal.task, &position, &rotation)) return std::numeric_limits<double>::infinity();
          error.head<3>() = goal.desired_position - position;
          error.tail<3>() = pinocchio::log3(goal.desired_rotation * rotation.transpose());
          if (!error.allFinite()) return std::numeric_limits<double>::infinity();
          for (int row = 0; row < 6; ++row) if (!goal.correct[row]) error[row] = 0.0;
          squared += error.squaredNorm();
        }
        errors->push_back(std::move(error));
      }
      return std::sqrt(squared);
    };
    const auto physical_candidate = [&](const Eigen::VectorXd &candidate,
                                        const Eigen::VectorXd &velocity) {
      if (!candidate.allFinite() || !velocity.allFinite()) return false;
      const Eigen::VectorXd limits = robot_->get_velocity_limits();
      for (int index = 0; index < robot_->nv(); ++index) {
        const double step = acceleration_velocity_step(acceleration_limits_[index], dt_safe);
        if (!std::isfinite(step) || step < 0.0 ||
            std::abs(velocity[index] - frozen_history[index]) > step +
                acceleration_velocity_comparison_tolerance(frozen_history[index], velocity[index], step)) return false;
        if (use_velocity_limits_ && index < limits.size() && std::isfinite(limits[index]) &&
            std::abs(velocity[index]) > limits[index] + kOuterComProjectionEpsilon) return false;
      }
      for (int index : velocity_lock_indices)
        if (index >= 0 && index < velocity.size() && std::abs(velocity[index]) > kOuterComProjectionEpsilon) return false;
      if (use_position_limits_) {
        const auto [lower, upper] = robot_->get_joint_limits();
        const auto &mapping = velocity_to_config_index_cache();
        for (int vi = 0; vi < robot_->nv(); ++vi) {
          const int qi = vi < static_cast<int>(mapping.size()) ? mapping[vi] : -1;
          if (qi >= 0 && qi < candidate.size() && qi < lower.size() &&
              (candidate[qi] < lower[qi] - kOuterComProjectionEpsilon ||
               candidate[qi] > upper[qi] + kOuterComProjectionEpsilon)) return false;
        }
      }
      if (!position_step_seed_corridor_acceptable(candidate)) return false;
      const auto before = evaluate_post_step_collision_recovery_margins(current_q);
      const auto after = evaluate_post_step_collision_recovery_margins(candidate);
      if (!collision_recovery_margins_acceptable(before, after, 0.0) ||
          !position_step_com_recovery_acceptable(current_q, candidate)) return false;
      robot_->update_configuration(candidate);
      for (const auto &goal : original_goals) if (goal.pose_guide) {
        goal.task->update(*robot_);
        const Eigen::VectorXd error = goal.task->getError();
        const auto spec = std::find_if(priority_constraints.begin(), priority_constraints.end(),
            [&](const auto &row) { return row.task.get() == goal.task.get(); });
        for (int block = 0; block < 2; ++block) {
          bool commanded = false;
          for (int row = 3 * block; row < 3 * block + 3; ++row) commanded = commanded || goal.correct[row];
          if (!commanded) continue;
          const double explicit_tolerance = spec == priority_constraints.end() ? -1.0
              : (block == 0 ? spec->position_tolerance : spec->orientation_tolerance);
          const double budget = std::max(goal.initial_pose_error.segment<3>(3 * block).norm(),
              explicit_tolerance > 0.0 ? explicit_tolerance : kPositionStepSatisfiedMeritTolerance);
          if (!error.allFinite() || error.segment<3>(3 * block).norm() > budget) return false;
        }
      }
      return true;
    };
    std::vector<Eigen::VectorXd> best_residuals;
    bool improved = false;
    // A scoped rollback also covers exceptions in diagnostics or FK.
    struct RollbackProjection {
      std::function<void()> restore;
      ~RollbackProjection() { restore(); }
    } rollback{[&]() {
      restore_position_step_mutable_state(best_state);
      position_step_locked_indices_ = projection_frozen_locks;
      restore_goals();
      robot_->update_configuration(q_candidate);
      for (const auto &goal : original_goals) goal.task->update(*robot_);
    }};
    double best_error = endpoint_residuals(q_candidate, &best_residuals);
    const double residual_roundoff = 64.0 * std::numeric_limits<double>::epsilon();
    for (int refinement = 0; refinement < 3 && std::isfinite(best_error) &&
         best_error > residual_roundoff; ++refinement) {
      const Eigen::VectorXd velocity = pinocchio::difference(robot_->model(), current_q, q_candidate) / dt_safe;
      restore_position_step_mutable_state(*projection_entry_state);
      position_step_locked_indices_ = projection_frozen_locks;
      position_step_explicit_current_dq_ = current_dq.size() == robot_->nv()
          ? std::optional<Eigen::VectorXd>(current_dq) : std::nullopt;
      restore_goals();
      for (size_t index = 0; index < original_goals.size(); ++index) {
        const auto &goal = original_goals[index];
        if (!goal.pose_guide) continue;
        Eigen::VectorXd corrected = goal.jacobian * velocity +
            goal.chart.fullPivLu().solve(best_residuals[index] / dt_safe);
        for (int row = 0; row < 6; ++row) if (!goal.correct[row]) corrected[row] = goal.goal[row];
        if (!corrected.allFinite()) continue;
        goal.task->setPositionStepTargetVelocity(corrected);
      }
      pending_velocity_lock_indices_ = velocity_lock_indices;
      pending_step_torso_constraint_ = torso_constraint;
      pending_step_validation_dt_ = dt_safe;
      pending_position_step_priority_constraints_ = priority_constraints;
      pending_reuse_current_kinematics_ = true;
      pending_position_step_acceleration_limits_ = true;
      VelocitySolverResult trial = solve_velocity(current_q, true);
      trial = retry_auto_task_layout_as_split_if_needed(current_q, std::move(trial),
          velocity_lock_indices, torso_constraint, dt_safe, priority_constraints, true);
      attempted_iterations += trial.iterations;
      solver_time += trial.solver_computation_time_ms;
      kinematics_time += trial.pinocchio_kinematics_time_ms;
      task_time += trial.task_update_time_ms;
      setup_time += trial.constraint_setup_time_ms;
      collision_time += trial.collision_constraint_time_ms;
      if (trial.status != SolverStatus::kSuccess || trial.joint_velocities.size() != robot_->nv() ||
          !trial.joint_velocities.allFinite() || trial.weighted_fallback_used ||
          trial.active_task_layout != original_layout ||
          scratch_jacobians_.size() != original_matrices.size() ||
          scratch_goals_.size() != original_objectives.size() ||
          scratch_objective_configs_.size() != original_configs.size()) break;
      bool same_objective_map = true;
      for (size_t index = 0; index < original_matrices.size(); ++index) {
        const auto &before = original_configs[index];
        const auto &after = scratch_objective_configs_[index];
        same_objective_map = same_objective_map && before.priority == after.priority &&
            before.solve_mode == after.solve_mode &&
            before.allow_min_error_fallback == after.allow_min_error_fallback &&
            before.use_goal_directed_limit_clamp == after.use_goal_directed_limit_clamp &&
            scratch_jacobians_[index].rows() == original_matrices[index].rows() &&
            scratch_jacobians_[index].cols() == original_matrices[index].cols() &&
            scratch_jacobians_[index].isApprox(original_matrices[index], 0.0);
        if (before.priority != primary_priority)
          same_objective_map = same_objective_map &&
              scratch_goals_[index].isApprox(original_objectives[index], 0.0);
      }
      if (!same_objective_map) break;
      const auto trial_state = capture_position_step_mutable_state();
      const Eigen::VectorXd candidate = pinocchio::integrate(robot_->model(), current_q,
          dt_safe * trial.joint_velocities);
      std::vector<Eigen::VectorXd> residuals;
      const double error = endpoint_residuals(candidate, &residuals);
      if (!std::isfinite(error) || !(error + residual_roundoff < best_error) ||
          !physical_candidate(candidate, trial.joint_velocities)) break;
      // Frozen effective scratch rows preserve the actual original objective
      // grouping, weights, exclusions, tangent edits and physical metric map.
      std::vector<double> errors;
      for (size_t index = 0; index < original_matrices.size(); ++index)
        errors.push_back((original_matrices[index] * trial.joint_velocities -
                          original_objectives[index]).norm());
      if (errors.size() != trial.task_errors.size()) break;
      trial.task_errors = std::move(errors);
      if (!trial.task_errors.empty()) trial.final_error = trial.task_errors.front();
      projected = std::move(trial);
      q_candidate = candidate;
      best_state = trial_state;
      best_error = error;
      best_residuals = std::move(residuals);
      improved = true;
    }
    if (improved) projected.status_message = "finite-endpoint primary task-metric projection";
    projected.iterations = attempted_iterations;
    projected.solver_computation_time_ms = solver_time;
    projected.pinocchio_kinematics_time_ms = kinematics_time;
    projected.task_update_time_ms = task_time;
    projected.constraint_setup_time_ms = setup_time;
    projected.collision_constraint_time_ms = collision_time;
  }

  // Include setup, every speculative solve, rollback and final task FK.
  projected.computation_time_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - projection_started).count();
  return projected;
}

std::optional<Eigen::VectorXd>
KinematicsSolver::estimate_position_step_componentwise_outer_candidate(
    const Eigen::VectorXd &current_q,
    const Eigen::VectorXd &previous_applied_velocity,
    const PositionStepOptions &options, double outer_dt,
    const Eigen::VectorXd &terminal_q) {
  if (!acceleration_limits_enabled_ || terminal_q.size() != robot_->nq()) {
    return std::nullopt;
  }

  const bool collision_was_enabled =
      collision_constraint_.has_value() && collision_constraint_->enabled;
  if (collision_was_enabled) {
    collision_constraint_->enabled = false;
  }
  Eigen::VectorXd candidate = terminal_q;
  bool outer_com_constraints_satisfied = false;
  const bool applied = apply_position_step_outer_acceleration_limit(
      current_q, previous_applied_velocity, options, outer_dt, candidate,
      nullptr, &outer_com_constraints_satisfied);
  if (collision_was_enabled) {
    collision_constraint_->enabled = true;
  }
  robot_->update_configuration(terminal_q);
  if (!applied || !outer_com_constraints_satisfied ||
      candidate.size() != robot_->nq() ||
      !candidate.allFinite()) {
    return std::nullopt;
  }
  return candidate;
}

bool KinematicsSolver::apply_position_step_outer_acceleration_limit(
    const Eigen::VectorXd &current_q,
    const Eigen::VectorXd &previous_applied_velocity,
    const PositionStepOptions &options, double outer_dt,
    Eigen::VectorXd &q_candidate, Eigen::VectorXd *intended_velocity_out,
    bool *outer_com_constraints_satisfied_out) {
  if (outer_com_constraints_satisfied_out != nullptr) {
    *outer_com_constraints_satisfied_out = false;
  }
  if (intended_velocity_out != nullptr) {
    intended_velocity_out->resize(0);
  }
  if (!acceleration_limits_enabled_ || q_candidate.size() != robot_->nq() ||
      previous_applied_velocity.size() != robot_->nv() ||
      acceleration_limits_.size() != robot_->nv()) {
    return false;
  }

  const double dt_safe = std::max(outer_dt, 1e-9);
  const int nv = robot_->nv();
  Eigen::VectorXd desired_velocity =
      pinocchio::difference(robot_->model(), current_q, q_candidate) / dt_safe;
  Eigen::VectorXd velocity_lower = Eigen::VectorXd::Constant(
      nv, -kUnboundedConstraintLimit);
  Eigen::VectorXd velocity_upper = Eigen::VectorXd::Constant(
      nv, kUnboundedConstraintLimit);
  const Eigen::VectorXd velocity_limits = robot_->get_velocity_limits();
  Eigen::VectorXd position_lower;
  Eigen::VectorXd position_upper;
  std::vector<int> velocity_to_config_index;
  if (use_position_limits_) {
    auto limits = robot_->get_joint_limits();
    position_lower = std::move(limits.first);
    position_upper = std::move(limits.second);
    velocity_to_config_index = velocity_to_config_index_cache();
  }
  for (int i = 0; i < nv; ++i) {
    const double acceleration_step =
        acceleration_velocity_step(acceleration_limits_[i], dt_safe);
    velocity_lower[i] =
        previous_applied_velocity[i] - acceleration_step;
    velocity_upper[i] =
        previous_applied_velocity[i] + acceleration_step;
    if (i < velocity_limits.size() && std::isfinite(velocity_limits[i]) &&
        velocity_limits[i] > 0.0) {
      velocity_lower[i] =
          std::max(velocity_lower[i], -velocity_limits[i]);
      velocity_upper[i] =
          std::min(velocity_upper[i], velocity_limits[i]);
    }
    if (use_position_limits_ &&
        i < static_cast<int>(velocity_to_config_index.size())) {
      const int q_index = velocity_to_config_index[i];
      if (q_index >= 0 && q_index < current_q.size() &&
          q_index < position_lower.size() && q_index < position_upper.size() &&
          std::isfinite(position_lower[q_index]) &&
          std::isfinite(position_upper[q_index])) {
        constexpr double kOuterPositionMargin = 1e-4;
        const double lower_margin =
            current_q[q_index] - position_lower[q_index] - kOuterPositionMargin;
        const double upper_margin =
            position_upper[q_index] - current_q[q_index] - kOuterPositionMargin;
        const double velocity_limit =
            i < velocity_limits.size() && std::isfinite(velocity_limits[i]) &&
                    velocity_limits[i] > 0.0
                ? velocity_limits[i]
                : kUnboundedConstraintLimit;
        const auto [position_velocity_lower, position_velocity_upper] =
            calculate_velocity_box_constraint(
                lower_margin, upper_margin, velocity_limit,
                acceleration_limits_[i], dt_safe, 0.0, 0.0);
        const double combined_lower =
            std::max(velocity_lower[i], position_velocity_lower);
        const double combined_upper =
            std::min(velocity_upper[i], position_velocity_upper);
        if (combined_lower <= combined_upper + constraint_tolerance_) {
          velocity_lower[i] = combined_lower;
          velocity_upper[i] = combined_upper;
        } else {
          // The caller can enter outside the controlled invariant set. In that
          // case the hard position limit takes precedence over continuity.
          velocity_lower[i] = position_velocity_lower;
          velocity_upper[i] = position_velocity_upper;
        }
      }
    }
  }

  const auto lock_velocity = [&](const std::vector<int> &indices) {
    for (const int index : indices) {
      if (index >= 0 && index < nv) {
        velocity_lower[index] = 0.0;
        velocity_upper[index] = 0.0;
      }
    }
  };
  lock_velocity(options.excluded_joint_indices);
  lock_velocity(options.locked_joint_indices);
  lock_velocity(options.integration_zero_velocity_indices);

  Eigen::VectorXd limited_velocity = desired_velocity;
  Eigen::VectorXd minimum_norm_feasible_velocity(nv);
  for (int i = 0; i < nv; ++i) {
    limited_velocity[i] = std::clamp(
        limited_velocity[i], velocity_lower[i], velocity_upper[i]);
    minimum_norm_feasible_velocity[i] =
        std::clamp(0.0, velocity_lower[i], velocity_upper[i]);
  }
  bool minimum_norm_velocity_satisfies_collision_rows = true;

  std::optional<CollisionConstraintResult> outer_collision_rows;
  std::optional<ComConstraintResult> outer_com_rows;
  if ((collision_constraint_.has_value() && collision_constraint_->enabled) ||
      (com_constraint_.has_value() && com_constraint_->enabled)) {
    robot_->update_configuration(current_q);
    if (collision_constraint_.has_value() && collision_constraint_->enabled) {
      outer_collision_rows = compute_collision_constraint();
    }
    if (com_constraint_.has_value() && com_constraint_->enabled) {
      ScopedPositionStepInterval interval(dt_, dt_safe);
      outer_com_rows = compute_com_constraint();
    }
  }
  Eigen::MatrixXd outer_constraints;
  Eigen::VectorXd outer_lower;
  Eigen::VectorXd outer_upper;
  const double outer_projection_epsilon = outer_com_rows.has_value()
      ? std::min(constraint_tolerance_, kOuterComProjectionEpsilon)
      : constraint_tolerance_;
  const double outer_row_tolerance = 10.0 * outer_projection_epsilon;
  const auto outer_velocity_acceptable = [&](const Eigen::VectorXd &velocity) {
    if (velocity.size() != nv || !velocity.allFinite()) {
      return false;
    }
    if (outer_constraints.rows() == 0) {
      return true;
    }
    const Eigen::VectorXd values = outer_constraints * velocity;
    return values.allFinite() &&
           (values.array() >= outer_lower.array() - outer_row_tolerance).all() &&
           (values.array() <= outer_upper.array() + outer_row_tolerance).all();
  };
  if (outer_collision_rows.has_value() || outer_com_rows.has_value()) {
    {
      const int collision_row_count =
          outer_collision_rows.has_value()
              ? static_cast<int>(outer_collision_rows->jacobian.rows())
              : 0;
      const int com_row_count =
          outer_com_rows.has_value()
              ? static_cast<int>(outer_com_rows->jacobian.rows())
              : 0;
      Eigen::MatrixXd constraints = Eigen::MatrixXd::Zero(
          nv + collision_row_count + com_row_count, nv);
      constraints.topRows(nv).setIdentity();
      Eigen::VectorXd lower(constraints.rows());
      Eigen::VectorXd upper(constraints.rows());
      lower.head(nv) = velocity_lower;
      upper.head(nv) = velocity_upper;
      if (outer_collision_rows.has_value()) {
        constraints.middleRows(nv, collision_row_count) =
            outer_collision_rows->jacobian;
        lower.segment(nv, collision_row_count) =
            outer_collision_rows->lower_bounds;
        upper.segment(nv, collision_row_count) =
            outer_collision_rows->upper_bounds;
      }
      if (outer_com_rows.has_value()) {
        constraints.bottomRows(com_row_count) = outer_com_rows->jacobian;
        lower.tail(com_row_count) = outer_com_rows->lower_bounds;
        upper.tail(com_row_count) = outer_com_rows->upper_bounds;
      }
      // Preserve the original outer-origin rows through later realization;
      // evaluating only endpoint support does not enforce this velocity envelope.
      outer_constraints = constraints;
      outer_lower = lower;
      outer_upper = upper;

      VelocitySolverConfig projection_config;
      projection_config.epsilon = outer_projection_epsilon;
      projection_config.precision_threshold = tight_tolerance_;
      projection_config.iteration_limit = max_iterations_;
      projection_config.magnitude_limit = norm_threshold_;
      projection_config.stall_detection_count = max_zero_scale_iterations_;
      projection_config.regularization_config.epsilon = solver_tolerance_;
      projection_config.regularization_config.regularization_factor = damping_;
      ObjectiveSolveConfig objective_config;
      objective_config.solve_mode = TaskSolveMode::kMinError;
      objective_config.allow_min_error_fallback = false;
      const auto projection = computeMultiObjectiveVelocitySolutionEigen(
          {desired_velocity}, {Eigen::MatrixXd::Identity(nv, nv)},
          constraints, lower, upper, projection_config, {objective_config});
      if (static_cast<int>(projection.solution.size()) == nv) {
        Eigen::VectorXd projected_velocity = Eigen::Map<const Eigen::VectorXd>(
            projection.solution.data(), nv);
        if (outer_com_rows.has_value()) {
          // Snap scalar faces before auditing the coupled rows: accepting a
          // near-feasible QP vector is not exact acceleration realization.
          clamp_joint_velocity_solution_in_place(
              projected_velocity, velocity_lower, velocity_upper, false, nv);
        }
        const Eigen::VectorXd constraint_values =
            constraints * projected_velocity;
        const bool projection_feasible = projected_velocity.allFinite() &&
            (constraint_values.array() >=
             (lower.array() - outer_row_tolerance)).all() &&
            (constraint_values.array() <=
             (upper.array() + outer_row_tolerance)).all();
        if (projection_feasible) {
          limited_velocity = projected_velocity;
        }
      }
      if (outer_com_rows.has_value() &&
          (desired_velocity.array() >= velocity_lower.array()).all() &&
          (desired_velocity.array() <= velocity_upper.array()).all() &&
          outer_velocity_acceptable(desired_velocity)) {
        // Preserve a known witness even if the projection returned no vector.
        limited_velocity = desired_velocity;
      }
      const double max_outer_velocity_norm =
          options.max_configuration_step_norm > 0.0
              ? options.max_configuration_step_norm / dt_safe
              : std::numeric_limits<double>::infinity();
      if (limited_velocity.norm() >
          max_outer_velocity_norm + 10.0 * constraint_tolerance_) {
        const auto minimum_norm_projection =
            computeMultiObjectiveVelocitySolutionEigen(
                {Eigen::VectorXd::Zero(nv)},
                {Eigen::MatrixXd::Identity(nv, nv)}, constraints, lower,
                upper, projection_config, {objective_config});
        minimum_norm_velocity_satisfies_collision_rows = false;
        if (static_cast<int>(minimum_norm_projection.solution.size()) == nv) {
          Eigen::VectorXd minimum_norm_velocity =
              Eigen::Map<const Eigen::VectorXd>(
                  minimum_norm_projection.solution.data(), nv);
          if (outer_com_rows.has_value()) {
            clamp_joint_velocity_solution_in_place(
                minimum_norm_velocity, velocity_lower, velocity_upper, false, nv);
          }
          const Eigen::VectorXd minimum_norm_constraint_values =
              constraints * minimum_norm_velocity;
          const bool minimum_norm_projection_feasible =
              minimum_norm_velocity.allFinite() &&
              (minimum_norm_constraint_values.array() >=
               (lower.array() - outer_row_tolerance))
                  .all() &&
              (minimum_norm_constraint_values.array() <=
               (upper.array() + outer_row_tolerance))
                  .all();
          if (minimum_norm_projection_feasible) {
            minimum_norm_feasible_velocity = minimum_norm_velocity;
            minimum_norm_velocity_satisfies_collision_rows = true;
          }
        }
      }
    }
  }

  const double max_outer_velocity_norm =
      options.max_configuration_step_norm > 0.0
          ? options.max_configuration_step_norm / dt_safe
          : std::numeric_limits<double>::infinity();
  if (limited_velocity.norm() >
      max_outer_velocity_norm + 10.0 * constraint_tolerance_) {
    if (minimum_norm_velocity_satisfies_collision_rows &&
        minimum_norm_feasible_velocity.norm() <=
            max_outer_velocity_norm + 10.0 * constraint_tolerance_) {
      double feasible_fraction = 0.0;
      double infeasible_fraction = 1.0;
      for (int iteration = 0; iteration < 40; ++iteration) {
        const double fraction =
            0.5 * (feasible_fraction + infeasible_fraction);
        const Eigen::VectorXd trial_velocity =
            minimum_norm_feasible_velocity +
            fraction *
                (limited_velocity - minimum_norm_feasible_velocity);
        if (trial_velocity.norm() <= max_outer_velocity_norm) {
          feasible_fraction = fraction;
        } else {
          infeasible_fraction = fraction;
        }
      }
      limited_velocity =
          minimum_norm_feasible_velocity +
          feasible_fraction *
              (limited_velocity - minimum_norm_feasible_velocity);
    } else if (minimum_norm_velocity_satisfies_collision_rows) {
      // The norm cap is infeasible with the acceleration/collision rows. Keep
      // the minimum-norm hard-constraint solution instead of radially scaling
      // outside the acceleration box.
      limited_velocity = minimum_norm_feasible_velocity;
    }
  }

  const auto configuration_for_velocity =
      [&](const Eigen::VectorXd &reference_q,
          const Eigen::VectorXd &velocity) {
        Eigen::VectorXd candidate_q = pinocchio::integrate(
            robot_->model(), reference_q, dt_safe * velocity);
        if (use_position_limits_) {
          auto [q_min, q_max] = robot_->get_joint_limits();
          project_scalar_configuration_to_true_joint_limits(
              candidate_q, q_min, q_max, velocity_to_config_index_cache(),
              robot_->nv());
        }
        return candidate_q;
      };

  Eigen::VectorXd limited_q =
      configuration_for_velocity(current_q, limited_velocity);
  Eigen::VectorXd limited_intended_velocity;
  if (intended_velocity_out != nullptr) {
    limited_intended_velocity = limited_velocity;
  }

  if (collision_constraint_.has_value() && collision_constraint_->enabled) {
    robot_->update_configuration(current_q);
    const auto current_recovery_margins =
        evaluate_post_step_collision_recovery_margins(current_q);
    const auto current_distance =
        evaluate_post_step_collision_distance_from_current_results();
    const double nominal_floor = collision_constraint_->min_distance;

    const auto collision_acceptable =
        [&](const Eigen::VectorXd &candidate,
            double recovery_margin_threshold) {
      robot_->update_configuration(candidate);
      const auto candidate_recovery_margins =
          evaluate_post_step_collision_recovery_margins(candidate);
      const auto candidate_distance =
          evaluate_post_step_collision_distance_from_current_results();
      if (!collision_recovery_margins_acceptable(
              current_recovery_margins, candidate_recovery_margins,
              recovery_margin_threshold)) {
        return false;
      }
      if (!current_distance.has_value() ||
          !std::isfinite(*current_distance) ||
          !candidate_distance.has_value() ||
          !std::isfinite(*candidate_distance)) {
        return true;
      }
      const double global_threshold = position_step_collision_global_threshold(
          current_recovery_margins, candidate_recovery_margins,
          nominal_floor - kCollisionTolerance);
      return collision_recovery_candidate_acceptable(
          current_distance, candidate_distance, global_threshold);
    };

    const auto braking_velocity_from = [&](const Eigen::VectorXd &velocity) {
      Eigen::VectorXd braking_velocity = velocity;
      for (int i = 0; i < nv; ++i) {
        const double step =
            acceleration_velocity_step(acceleration_limits_[i], dt_safe);
        if (braking_velocity[i] > step) {
          braking_velocity[i] -= step;
        } else if (braking_velocity[i] < -step) {
          braking_velocity[i] += step;
        } else {
          braking_velocity[i] = 0.0;
        }
      }
      return braking_velocity;
    };

    const auto componentwise_braking_rollout_acceptable =
        [&](const Eigen::VectorXd &candidate_q,
            const Eigen::VectorXd &candidate_velocity,
            double minimum_recovery_margin,
            Eigen::VectorXd *first_q_out,
            Eigen::VectorXd *first_velocity_out,
            Eigen::VectorXd *first_intended_velocity_out) {
          if (!acceleration_limits_enabled_) {
            return true;
          }

          int braking_steps = 0;
          for (int i = 0; i < nv; ++i) {
            const double step =
                acceleration_velocity_step(acceleration_limits_[i], dt_safe);
            if (step <= constraint_tolerance_) {
              if (std::abs(candidate_velocity[i]) > constraint_tolerance_) {
                return false;
              }
              continue;
            }
            braking_steps = std::max(
                braking_steps,
                static_cast<int>(std::ceil(
                    std::abs(candidate_velocity[i]) / step - 1e-12)));
          }

          Eigen::VectorXd rollout_q = candidate_q;
          Eigen::VectorXd rollout_velocity = candidate_velocity;
          Eigen::VectorXd first_q;
          Eigen::VectorXd first_velocity;
          for (int step_index = 0; step_index < braking_steps; ++step_index) {
            rollout_velocity = braking_velocity_from(rollout_velocity);
            rollout_q =
                configuration_for_velocity(rollout_q, rollout_velocity);
            if (step_index == 0) {
              first_q = rollout_q;
              first_velocity = rollout_velocity;
            }
            if (!collision_acceptable(rollout_q, minimum_recovery_margin)) {
              return false;
            }
          }
          if (braking_steps == 0) {
            first_q = candidate_q;
            first_velocity = candidate_velocity;
          }
          if (first_q_out != nullptr) {
            *first_q_out = std::move(first_q);
          }
          if (first_intended_velocity_out != nullptr) {
            *first_intended_velocity_out = first_velocity;
          }
          if (first_velocity_out != nullptr) {
            *first_velocity_out = std::move(first_velocity);
          }
          return true;
        };

    const auto collision_aware_braking_rollout_acceptable =
        [&](const Eigen::VectorXd &candidate_q,
            const Eigen::VectorXd &candidate_velocity,
            double minimum_recovery_margin,
            Eigen::VectorXd *first_q_out,
            Eigen::VectorXd *first_velocity_out,
            Eigen::VectorXd *first_intended_velocity_out) {
          int braking_step_budget = 0;
          for (int i = 0; i < nv; ++i) {
            const double step =
                acceleration_velocity_step(acceleration_limits_[i], dt_safe);
            if (step <= constraint_tolerance_) {
              if (std::abs(candidate_velocity[i]) > constraint_tolerance_) {
                return false;
              }
              continue;
            }
            braking_step_budget += static_cast<int>(std::ceil(
                std::abs(candidate_velocity[i]) / step - 1e-12));
          }
          if (braking_step_budget == 0) {
            if (first_q_out != nullptr) {
              *first_q_out = candidate_q;
            }
            if (first_velocity_out != nullptr) {
              *first_velocity_out = candidate_velocity;
            }
            if (first_intended_velocity_out != nullptr) {
              *first_intended_velocity_out = candidate_velocity;
            }
            return true;
          }

          VelocitySolverConfig rollout_solver_config;
          rollout_solver_config.epsilon = constraint_tolerance_;
          rollout_solver_config.precision_threshold = tight_tolerance_;
          rollout_solver_config.iteration_limit = max_iterations_;
          rollout_solver_config.magnitude_limit = norm_threshold_;
          rollout_solver_config.stall_detection_count =
              max_zero_scale_iterations_;
          rollout_solver_config.regularization_config.epsilon =
              solver_tolerance_;
          rollout_solver_config.regularization_config.regularization_factor =
              damping_;
          ObjectiveSolveConfig rollout_objective_config;
          rollout_objective_config.solve_mode = TaskSolveMode::kMinError;
          rollout_objective_config.allow_min_error_fallback = false;

          Eigen::VectorXd rollout_q = candidate_q;
          Eigen::VectorXd rollout_velocity = candidate_velocity;
          Eigen::VectorXd first_q;
          Eigen::VectorXd first_velocity;
          Eigen::VectorXd first_intended_velocity;
          bool have_first_step = false;
          const auto publish_first_step = [&]() {
            if (!have_first_step) {
              return;
            }
            if (first_q_out != nullptr) {
              *first_q_out = first_q;
            }
            if (first_velocity_out != nullptr) {
              *first_velocity_out = first_velocity;
            }
            if (first_intended_velocity_out != nullptr) {
              *first_intended_velocity_out = first_intended_velocity;
            }
          };
          const auto fail_with_first_step = [&]() {
            publish_first_step();
            return false;
          };
          for (int step_index = 0; step_index < braking_step_budget;
               ++step_index) {
            Eigen::VectorXd successor_lower(nv);
            Eigen::VectorXd successor_upper(nv);
            for (int i = 0; i < nv; ++i) {
              const double acceleration_step =
                  acceleration_velocity_step(acceleration_limits_[i], dt_safe);
              successor_lower[i] =
                  rollout_velocity[i] - acceleration_step;
              successor_upper[i] =
                  rollout_velocity[i] + acceleration_step;
              if (i < velocity_limits.size() &&
                  std::isfinite(velocity_limits[i]) &&
                  velocity_limits[i] > 0.0) {
                successor_lower[i] =
                    std::max(successor_lower[i], -velocity_limits[i]);
                successor_upper[i] =
                    std::min(successor_upper[i], velocity_limits[i]);
              }
              if (use_position_limits_ &&
                  i < static_cast<int>(velocity_to_config_index.size())) {
                const int q_index = velocity_to_config_index[i];
                if (q_index >= 0 && q_index < rollout_q.size() &&
                    q_index < position_lower.size() &&
                    q_index < position_upper.size() &&
                    std::isfinite(position_lower[q_index]) &&
                    std::isfinite(position_upper[q_index])) {
                  constexpr double kOuterPositionMargin = 1e-4;
                  const double lower_margin =
                      rollout_q[q_index] - position_lower[q_index] -
                      kOuterPositionMargin;
                  const double upper_margin =
                      position_upper[q_index] - rollout_q[q_index] -
                      kOuterPositionMargin;
                  const double velocity_limit =
                      i < velocity_limits.size() &&
                              std::isfinite(velocity_limits[i]) &&
                              velocity_limits[i] > 0.0
                          ? velocity_limits[i]
                          : kUnboundedConstraintLimit;
                  const auto [position_velocity_lower,
                              position_velocity_upper] =
                      calculate_velocity_box_constraint(
                          lower_margin, upper_margin, velocity_limit,
                          acceleration_limits_[i], dt_safe, 0.0, 0.0);
                  const double combined_lower =
                      std::max(successor_lower[i], position_velocity_lower);
                  const double combined_upper =
                      std::min(successor_upper[i], position_velocity_upper);
                  if (combined_lower <=
                      combined_upper + constraint_tolerance_) {
                    successor_lower[i] = combined_lower;
                    successor_upper[i] = combined_upper;
                  } else {
                    successor_lower[i] = position_velocity_lower;
                    successor_upper[i] = position_velocity_upper;
                  }
                }
              }
            }
            const auto lock_successor_velocity =
                [&](const std::vector<int> &indices) {
                  for (const int index : indices) {
                    if (index >= 0 && index < nv) {
                      successor_lower[index] = 0.0;
                      successor_upper[index] = 0.0;
                    }
                  }
                };
            lock_successor_velocity(options.excluded_joint_indices);
            lock_successor_velocity(options.locked_joint_indices);
            lock_successor_velocity(
                options.integration_zero_velocity_indices);

            robot_->update_configuration(rollout_q);
            const auto rollout_collision_rows =
                compute_collision_constraint();
            if (!rollout_collision_rows.has_value() ||
                rollout_collision_rows->jacobian.rows() == 0) {
              return fail_with_first_step();
            }

            const int collision_row_count = static_cast<int>(
                rollout_collision_rows->jacobian.rows());
            Eigen::MatrixXd constraints = Eigen::MatrixXd::Zero(
                nv + collision_row_count, nv);
            constraints.topRows(nv).setIdentity();
            constraints.bottomRows(collision_row_count) =
                rollout_collision_rows->jacobian;
            Eigen::VectorXd lower(nv + collision_row_count);
            Eigen::VectorXd upper(nv + collision_row_count);
            lower.head(nv) = successor_lower;
            upper.head(nv) = successor_upper;
            lower.tail(collision_row_count) =
                rollout_collision_rows->lower_bounds;
            upper.tail(collision_row_count) =
                rollout_collision_rows->upper_bounds;

            Eigen::VectorXd terminal_lower = lower;
            terminal_lower.tail(collision_row_count) =
                terminal_lower.tail(collision_row_count)
                    .cwiseMax(Eigen::VectorXd::Zero(collision_row_count));
            const auto terminal_solution =
                computeMultiObjectiveVelocitySolutionEigen(
                    {braking_velocity_from(rollout_velocity)},
                    {Eigen::MatrixXd::Identity(nv, nv)}, constraints,
                    terminal_lower, upper, rollout_solver_config,
                    {rollout_objective_config});
            if (static_cast<int>(terminal_solution.solution.size()) == nv) {
              const Eigen::Map<const Eigen::VectorXd> terminal_velocity_map(
                  terminal_solution.solution.data(), nv);
              const Eigen::VectorXd terminal_velocity = terminal_velocity_map;
              const Eigen::VectorXd terminal_constraint_values =
                  constraints * terminal_velocity;
              const bool terminal_feasible = terminal_velocity.allFinite() &&
                  (terminal_constraint_values.array() >=
                   (terminal_lower.array() -
                    10.0 * constraint_tolerance_))
                      .all() &&
                  (terminal_constraint_values.array() <=
                   (upper.array() + 10.0 * constraint_tolerance_))
                      .all();
              if (terminal_feasible) {
                Eigen::VectorXd terminal_q = configuration_for_velocity(
                    rollout_q, terminal_velocity);
                const Eigen::VectorXd applied_terminal_velocity =
                    pinocchio::difference(robot_->model(), rollout_q,
                                          terminal_q) /
                    dt_safe;
                bool terminal_acceleration_feasible = true;
                for (int i = 0; i < nv; ++i) {
                  if (applied_terminal_velocity[i] <
                          successor_lower[i] -
                              10.0 * constraint_tolerance_ ||
                      applied_terminal_velocity[i] >
                          successor_upper[i] +
                              10.0 * constraint_tolerance_) {
                    terminal_acceleration_feasible = false;
                    break;
                  }
                }
                if (terminal_acceleration_feasible &&
                    collision_acceptable(terminal_q,
                                         minimum_recovery_margin)) {
                  robot_->update_configuration(terminal_q);
                  const auto terminal_collision_rows =
                      compute_collision_constraint();
                  if (!terminal_collision_rows.has_value() ||
                      terminal_collision_rows->jacobian.rows() == 0 ||
                      ((terminal_collision_rows->jacobian *
                        applied_terminal_velocity)
                               .array() >=
                           -10.0 * constraint_tolerance_)
                          .all()) {
                    rollout_q = std::move(terminal_q);
                    rollout_velocity = applied_terminal_velocity;
                    if (!have_first_step) {
                      first_q = rollout_q;
                      first_velocity = rollout_velocity;
                      if (first_intended_velocity_out != nullptr) {
                        first_intended_velocity = terminal_velocity;
                      }
                      have_first_step = true;
                    }
                    if (rollout_velocity.norm() <=
                        10.0 * constraint_tolerance_) {
                      if (first_q_out != nullptr) {
                        *first_q_out = std::move(first_q);
                      }
                      if (first_velocity_out != nullptr) {
                        *first_velocity_out = std::move(first_velocity);
                      }
                      if (first_intended_velocity_out != nullptr) {
                        *first_intended_velocity_out =
                            std::move(first_intended_velocity);
                      }
                      return true;
                    }
                    continue;
                  }
                }
              }
            }

            const auto rollout_solution =
                computeMultiObjectiveVelocitySolutionEigen(
                    {Eigen::VectorXd::Zero(nv)},
                    {Eigen::MatrixXd::Identity(nv, nv)}, constraints, lower,
                    upper, rollout_solver_config,
                    {rollout_objective_config});
            if (static_cast<int>(rollout_solution.solution.size()) != nv) {
              return fail_with_first_step();
            }
            const Eigen::Map<const Eigen::VectorXd> next_velocity_map(
                rollout_solution.solution.data(), nv);
            const Eigen::VectorXd next_velocity = next_velocity_map;
            const Eigen::VectorXd constraint_values =
                constraints * next_velocity;
            const bool feasible = next_velocity.allFinite() &&
                (constraint_values.array() >=
                 (lower.array() - 10.0 * constraint_tolerance_))
                    .all() &&
                (constraint_values.array() <=
                 (upper.array() + 10.0 * constraint_tolerance_))
                    .all();
            if (!feasible) {
              return fail_with_first_step();
            }

            Eigen::VectorXd next_q =
                configuration_for_velocity(rollout_q, next_velocity);
            const Eigen::VectorXd applied_next_velocity =
                pinocchio::difference(robot_->model(), rollout_q, next_q) /
                dt_safe;
            for (int i = 0; i < nv; ++i) {
              if (applied_next_velocity[i] <
                      successor_lower[i] - 10.0 * constraint_tolerance_ ||
                  applied_next_velocity[i] >
                      successor_upper[i] + 10.0 * constraint_tolerance_) {
                return fail_with_first_step();
              }
            }
            if (!collision_acceptable(next_q, minimum_recovery_margin)) {
              return fail_with_first_step();
            }
            rollout_q = std::move(next_q);
            rollout_velocity = applied_next_velocity;
            if (!have_first_step) {
              first_q = rollout_q;
              first_velocity = rollout_velocity;
              if (first_intended_velocity_out != nullptr) {
                first_intended_velocity = next_velocity;
              }
              have_first_step = true;
            }
          }
          publish_first_step();
          return false;
        };

    const auto braking_rollout_acceptable =
        [&](const Eigen::VectorXd &candidate_q,
            const Eigen::VectorXd &candidate_velocity,
            double minimum_recovery_margin,
            Eigen::VectorXd *first_q_out,
            Eigen::VectorXd *first_velocity_out,
            Eigen::VectorXd *first_intended_velocity_out) {
          return componentwise_braking_rollout_acceptable(
                     candidate_q, candidate_velocity, minimum_recovery_margin,
                     first_q_out, first_velocity_out,
                     first_intended_velocity_out) ||
                 collision_aware_braking_rollout_acceptable(
                     candidate_q, candidate_velocity, minimum_recovery_margin,
                     first_q_out, first_velocity_out,
                     first_intended_velocity_out);
        };

    const auto candidate_and_braking_rollout_acceptable =
        [&](const Eigen::VectorXd &candidate_q,
            const Eigen::VectorXd &candidate_velocity) {
          return (!outer_com_rows.has_value() ||
                  outer_velocity_acceptable(candidate_velocity)) &&
                 collision_acceptable(candidate_q, 0.0) &&
                 braking_rollout_acceptable(candidate_q, candidate_velocity,
                                             kCollisionTolerance, nullptr, nullptr,
                                             nullptr);
        };

    if (!candidate_and_braking_rollout_acceptable(limited_q,
                                                   limited_velocity)) {
      bool accepted_backoff = false;
      if (acceleration_limits_enabled_) {
        Eigen::VectorXd braking_q;
        Eigen::VectorXd braking_velocity;
        Eigen::VectorXd braking_intended_velocity;
        const bool full_braking_rollout_acceptable =
            braking_rollout_acceptable(
                current_q, previous_applied_velocity, 0.0, &braking_q,
                &braking_velocity, intended_velocity_out != nullptr
                                       ? &braking_intended_velocity : nullptr);
        const bool have_safe_braking_step =
            braking_q.size() == robot_->nq() &&
            braking_velocity.size() == robot_->nv() &&
            braking_q.allFinite() && braking_velocity.allFinite();
        if ((full_braking_rollout_acceptable || have_safe_braking_step) &&
            (!outer_com_rows.has_value() ||
             outer_velocity_acceptable(braking_velocity)) &&
            collision_acceptable(braking_q, 0.0)) {
          Eigen::VectorXd best_velocity = braking_velocity;
          Eigen::VectorXd best_q = std::move(braking_q);
          Eigen::VectorXd best_intended_velocity =
              std::move(braking_intended_velocity);
          double safe_fraction = 0.0;
          double unsafe_fraction = 1.0;
          // Three probes retain useful task motion to 12.5% resolution while
          // bounding the repeated braking-rollout work inside a WBC tick.
          for (int iteration = 0; iteration < 3; ++iteration) {
            const double fraction =
                0.5 * (safe_fraction + unsafe_fraction);
            const Eigen::VectorXd trial_velocity =
                braking_velocity +
                fraction * (limited_velocity - braking_velocity);
            Eigen::VectorXd trial_q =
                configuration_for_velocity(current_q, trial_velocity);
            if (candidate_and_braking_rollout_acceptable(trial_q,
                                                          trial_velocity)) {
              safe_fraction = fraction;
              best_velocity = trial_velocity;
              best_q = std::move(trial_q);
              if (intended_velocity_out != nullptr) {
                best_intended_velocity = trial_velocity;
              }
            } else {
              unsafe_fraction = fraction;
            }
          }
          limited_velocity = std::move(best_velocity);
          limited_q = std::move(best_q);
          limited_intended_velocity = std::move(best_intended_velocity);
          accepted_backoff = true;
        }
      }
      if (!accepted_backoff && !acceleration_limits_enabled_) {
        for (const double fraction : kCollisionRejectionBackoffFractions) {
          const Eigen::VectorXd backoff_velocity =
              fraction * limited_velocity;
          Eigen::VectorXd backoff_q =
              configuration_for_velocity(current_q, backoff_velocity);
          if (collision_acceptable(backoff_q, 0.0)) {
            limited_velocity = backoff_velocity;
            limited_q = std::move(backoff_q);
            if (intended_velocity_out != nullptr) {
              limited_intended_velocity = backoff_velocity;
            }
            accepted_backoff = true;
            break;
          }
        }
      }
      if (!accepted_backoff) {
        limited_velocity.setZero();
        limited_q = current_q;
        if (intended_velocity_out != nullptr) {
          limited_intended_velocity = Eigen::VectorXd::Zero(nv);
        }
      }
    }
  }

  if (outer_com_rows.has_value()) {
    const Eigen::VectorXd applied_velocity =
        pinocchio::difference(robot_->model(), current_q, limited_q) / dt_safe;
    if (!outer_velocity_acceptable(applied_velocity)) {
      // A failed projection/backoff is not permission to emit the clipped
      // command. The estimator discards this candidate; the final caller
      // separately reports a hard-row failure when no feasible witness exists.
      q_candidate = current_q;
      robot_->update_configuration(current_q);
      return false;
    }
  }
  q_candidate = std::move(limited_q);
  if (intended_velocity_out != nullptr &&
      limited_intended_velocity.size() == nv &&
      limited_intended_velocity.allFinite()) {
    const Eigen::VectorXd intended_q = pinocchio::integrate(
        robot_->model(), current_q, dt_safe * limited_intended_velocity);
    // A true-limit projection is a physical change, not representation error.
    if ((intended_q.array() == q_candidate.array()).all()) {
      *intended_velocity_out = std::move(limited_intended_velocity);
    }
  }
  if (outer_com_constraints_satisfied_out != nullptr) {
    *outer_com_constraints_satisfied_out = true;
  }
  robot_->update_configuration(q_candidate);
  return true;
}

bool KinematicsSolver::compute_position_step_continuity_brake(
    const Eigen::VectorXd &current_q,
    const Eigen::VectorXd &previous_applied_velocity,
    const PositionStepOptions &options, double outer_dt,
    Eigen::VectorXd &q_candidate) {
  if (!acceleration_limits_enabled_ ||
      previous_applied_velocity.size() != robot_->nv() ||
      acceleration_limits_.size() != robot_->nv()) {
    return false;
  }

  const double dt_safe = std::max(outer_dt, 1e-9);
  Eigen::VectorXd braking_velocity = previous_applied_velocity;
  for (int i = 0; i < robot_->nv(); ++i) {
    const double step =
        acceleration_velocity_step(acceleration_limits_[i], dt_safe);
    if (braking_velocity[i] > step) {
      braking_velocity[i] -= step;
    } else if (braking_velocity[i] < -step) {
      braking_velocity[i] += step;
    } else {
      braking_velocity[i] = 0.0;
    }
  }

  q_candidate = pinocchio::integrate(robot_->model(), current_q,
                                     dt_safe * braking_velocity);
  Eigen::VectorXd intended_velocity;
  const bool limited = apply_position_step_outer_acceleration_limit(
      current_q, previous_applied_velocity, options, dt_safe, q_candidate,
      &intended_velocity);

  const Eigen::VectorXd applied_velocity =
      pinocchio::difference(robot_->model(), current_q, q_candidate) / dt_safe;
  if (!limited || intended_velocity.size() != robot_->nv() ||
      !intended_velocity.allFinite() ||
      applied_velocity.size() != robot_->nv() || !applied_velocity.allFinite()) {
    q_candidate = current_q;
    robot_->update_configuration(q_candidate);
    return false;
  }
  for (int i = 0; i < robot_->nv(); ++i) {
    const double exact_step =
        acceleration_velocity_step(acceleration_limits_[i], dt_safe);
    const double comparison_tolerance =
        acceleration_velocity_comparison_tolerance(
            previous_applied_velocity[i], intended_velocity[i], exact_step);
    // Use only the genuine final integration velocity as provenance. The
    // safety projection itself must satisfy the exact acceleration corridor.
    const double intended_change =
        std::abs(intended_velocity[i] - previous_applied_velocity[i]);
    const double roundtrip_error =
        std::abs(applied_velocity[i] - intended_velocity[i]);
    const double resolved_velocity_scale =
        std::max({std::abs(previous_applied_velocity[i]),
                  std::abs(intended_velocity[i]), std::abs(exact_step)});
    const double maximum_roundtrip_error =
        std::sqrt(std::numeric_limits<double>::epsilon()) *
        resolved_velocity_scale;
    if (!std::isfinite(exact_step) || !std::isfinite(intended_change) ||
        !std::isfinite(roundtrip_error) ||
        intended_change > exact_step + comparison_tolerance ||
        roundtrip_error > maximum_roundtrip_error ||
        std::abs(applied_velocity[i] - previous_applied_velocity[i]) >
            exact_step + roundtrip_error + comparison_tolerance) {
      q_candidate = current_q;
      robot_->update_configuration(q_candidate);
      return false;
    }
  }
  return applied_velocity.norm() > 10.0 * constraint_tolerance_;
}

std::optional<PositionIKResult>
KinematicsSolver::attempt_best_effort_posture_position_step_retry(
    const Eigen::VectorXd &entry_q, const PositionStepOptions &options,
    double step_dt, int maximum_target_priority, const PositionIKResult &failed,
    const std::function<PositionIKResult(const PositionStepOptions &)> &rerun_step) {
  const bool collapsed_success = failed.status == SolverStatus::kSuccess &&
      std::any_of(failed.task_scales.begin(), failed.task_scales.end(), [](double scale) {
        return std::isfinite(scale) && scale >= 0.0 && scale <= 1e-4;
      });
  const bool rejected_candidate =
      failed.status == SolverStatus::kCollisionViolated ||
      failed.status == SolverStatus::kInfeasible ||
      failed.status == SolverStatus::kNumericalError;
  if (!options.allow_best_effort_posture_retry || suppress_best_effort_posture_retry_ ||
      maximum_target_priority == std::numeric_limits<int>::min() ||
      acceleration_limits_enabled_ || has_contact_frames() ||
      has_active_velocity_centroidal_hard_constraints() ||
      failed.q_solution.size() != entry_q.size() || !failed.q_solution.allFinite() ||
      // A rejected result may retain a nonzero diagnostic/partial candidate.
      // It has not executed motion and must not suppress recovery from entry_q.
      (!rejected_candidate && (failed.q_solution - entry_q).norm() >
          stall_config_.dq_stall_eps * std::max(step_dt, 1e-9)) ||
      (!collapsed_success && failed.status != SolverStatus::kNoProgress &&
       !rejected_candidate)) return std::nullopt;

  // A mixed band may carry another commanded task. Only posture-only bands
  // strictly below every active step target are eligible for this permission.
  std::set<int> blocked_priorities;
  for (const auto &task : tasks_) {
    if (task && task->isActive() && task->getWeight() > 0.0 &&
        task->getType() != TaskType::POSTURE)
      blocked_priorities.insert(task->getPriority());
  }
  const auto snapshot = capture_position_step_mutable_state();
  std::vector<std::pair<Task *, TaskSolveMode>> saved;
  std::set<int> changed_priorities;
  for (const auto &task : tasks_) {
    if (!task || !task->isActive() || task->getWeight() <= 0.0 ||
        task->getType() != TaskType::POSTURE ||
        task->getPriority() <= maximum_target_priority ||
        blocked_priorities.count(task->getPriority()) != 0 ||
        task->getSolveMode() == TaskSolveMode::kMinError) continue;
    saved.emplace_back(task.get(), task->getSolveMode());
    changed_priorities.insert(task->getPriority());
    task->setSolveMode(TaskSolveMode::kMinError);
  }
  if (saved.empty()) return std::nullopt;
  std::vector<std::pair<Task *, bool>> saved_primary_permissions;
  for (const auto &task : tasks_) {
    if (task && task->isActive() && task->getPriority() <= maximum_target_priority &&
        task->getType() != TaskType::POSTURE) {
      saved_primary_permissions.emplace_back(task.get(), task->getAllowMinErrorFallback());
      task->setAllowMinErrorFallback(false);
    }
  }
  const auto restore_permissions = [&]() {
    for (const auto &item : saved_primary_permissions)
      item.first->setAllowMinErrorFallback(item.second);
  };
  ScopedPositionStepValueRestore restore_guard(suppress_best_effort_posture_retry_);
  suppress_best_effort_posture_retry_ = true;
  auto retry_options = options;
  retry_options.allow_best_effort_posture_retry = false;
  retry_options.primary_allow_min_error_fallback = false;
  PositionIKResult retry;
  try {
    retry = rerun_step(retry_options);
  } catch (...) {
    restore_task_solve_modes(saved);
    restore_permissions();
    restore_position_step_mutable_state(snapshot);
    throw;
  }
  restore_task_solve_modes(saved);
  restore_permissions();
  const bool accepted =
      retry.q_solution.size() == entry_q.size() && retry.q_solution.allFinite() &&
      (retry.status == SolverStatus::kSuccess || retry.status == SolverStatus::kNoProgress) &&
      (retry.q_solution - entry_q).norm() >
          stall_config_.dq_stall_eps * std::max(step_dt, 1e-9);
  if (!accepted) {
    restore_position_step_mutable_state(snapshot);
    return std::nullopt;
  }
  retry.task_used_fallback.resize(retry.task_modes_effective.size(), false);
  if (scratch_objective_configs_.size() == retry.task_modes_effective.size()) {
    for (std::size_t index = 0; index < retry.task_modes_effective.size(); ++index) {
      if (changed_priorities.count(scratch_objective_configs_[index].priority) &&
          retry.task_modes_effective[index] == TaskSolveMode::kMinError)
        retry.task_used_fallback[index] = true;
    }
  }
  for (const auto &item : saved) {
    item.first->setLastEffectiveMode(TaskSolveMode::kMinError);
    item.first->setUsedMinErrorFallback(true);
  }
  retry.status_message = "validated best-effort posture recovery after position-step rejection";
  return retry;
}

std::optional<PositionIKResult>
KinematicsSolver::attempt_min_error_position_step_retry(
    const Eigen::VectorXd &entry_q, const PositionStepOptions &options,
    double step_dt, bool have_vel_result,
    const VelocitySolverResult &last_vel_result,
    const Eigen::VectorXd &q_after_primary,
    const std::function<bool(std::vector<std::pair<Task *, TaskSolveMode>> *)>
        &flip_primary_tasks,
    const std::function<PositionIKResult()> &rerun_step,
    bool rejected_execution) {
  if (position_ik_debug_) {
    std::cout << "[embodik][IKDebug] MIN_ERROR retry admission: permission="
              << options.primary_allow_min_error_fallback << " suppressed="
              << suppress_min_error_step_retry_ << " have_velocity=" << have_vel_result
              << " rejected_execution=" << rejected_execution << std::endl;
  }
  if (!options.primary_allow_min_error_fallback || suppress_min_error_step_retry_ ||
      !have_vel_result) {
    return std::nullopt;
  }

  const double applied_step_eps =
      stall_config_.dq_stall_eps * std::max(step_dt, 1e-9);
  const double applied_step_norm = (q_after_primary - entry_q).norm();
  const bool constraints_active =
      (collision_constraint_.has_value() && collision_constraint_->enabled) ||
      (com_constraint_.has_value() && com_constraint_->enabled);
  const bool scale_collapsed =
      last_vel_result.status == SolverStatus::kInfeasible &&
      is_primary_scale_collapsed_message(last_vel_result.status_message);
  const bool numerical_stall =
      last_vel_result.status == SolverStatus::kNumericalError && constraints_active;
  constexpr double kPrimaryScaleEps = 1e-4;
  const bool primary_scale_saturated =
      constraints_active && !last_vel_result.task_scales.empty() &&
      std::abs(last_vel_result.task_scales.front()) <= kPrimaryScaleEps;
  const bool soft_saturated =
      primary_scale_saturated &&
      (last_vel_result.status == SolverStatus::kSuccess ||
       last_vel_result.status == SolverStatus::kNoProgress ||
       last_vel_result.status == SolverStatus::kInfeasible);
  const bool primary_saturation_retry = scale_collapsed || soft_saturated;
  const bool zero_motion_numerical_retry =
      numerical_stall && applied_step_norm <= applied_step_eps;
  const bool rejected_execution_retry =
      rejected_execution && !acceleration_limits_enabled_ &&
      (constraints_active || options.per_target_priority_budgets) &&
      applied_step_norm <= applied_step_eps;
  if (!primary_saturation_retry && !zero_motion_numerical_retry && !rejected_execution_retry) {
    return std::nullopt;
  }

  const PositionStepMutableStateSnapshot retry_snapshot =
      capture_position_step_mutable_state();
  std::vector<std::pair<Task *, TaskSolveMode>> saved_modes;
  if (!flip_primary_tasks(&saved_modes)) {
    if (position_ik_debug_) std::cout << "[embodik][IKDebug] no requested SCALE primary for retry" << std::endl;
    return std::nullopt;
  }

  const TaskLayout saved_layout = current_auto_task_layout_;
  if (runtime_config_.enable_auto_task_layout) {
    current_auto_task_layout_ = TaskLayout::kSplit;
    auto_layout_below_low_count_ = 0;
    for (auto &kv : pose_task_groups_) {
      if (kv.second && kv.second->auto_switch()) {
        kv.second->set_layout(TaskLayout::kSplit);
      }
    }
  }

  suppress_min_error_step_retry_ = true;
  PositionIKResult retry_result = rerun_step();
  suppress_min_error_step_retry_ = false;

  restore_task_solve_modes(saved_modes);
  if (runtime_config_.enable_auto_task_layout) {
    current_auto_task_layout_ = saved_layout;
    for (auto &kv : pose_task_groups_) {
      if (kv.second && kv.second->auto_switch()) {
        kv.second->set_layout(saved_layout);
      }
    }
  }

  const double retry_norm = (retry_result.q_solution - entry_q).norm();
  const bool accept_retry = rejected_execution
      ? retry_norm > applied_step_eps &&
            (retry_result.status == SolverStatus::kSuccess || retry_result.status == SolverStatus::kNoProgress)
      : retry_norm > applied_step_eps || retry_result.status == SolverStatus::kSuccess;
  if (!accept_retry) {
    restore_position_step_mutable_state(retry_snapshot);
    return std::nullopt;
  }
  if (rejected_execution) {
    int primary_priority = std::numeric_limits<int>::max();
    for (const auto &saved : saved_modes)
      primary_priority = std::min(primary_priority, saved.first->getPriority());
    retry_result.task_used_fallback.resize(retry_result.task_modes_effective.size(), false);
    bool primary_min_error_used = false;
    for (std::size_t index = 0; index < retry_result.task_modes_effective.size(); ++index) {
      const bool primary = scratch_objective_configs_.size() == retry_result.task_modes_effective.size()
          ? scratch_objective_configs_[index].priority == primary_priority : index == 0;
      if (primary && retry_result.task_modes_effective[index] == TaskSolveMode::kMinError) {
        retry_result.task_used_fallback[index] = true;
        primary_min_error_used = true;
      }
    }
    retry_result.status_message = primary_min_error_used
        ? "authorized MIN_ERROR after final position-step rejection"
        : "validated requested-mode recovery after final position-step rejection";
  }
  return retry_result;
}

KinematicsSolver::PositionStepMutableStateSnapshot
KinematicsSolver::capture_position_step_mutable_state() const {
  PositionStepMutableStateSnapshot snapshot;
  snapshot.robot_q = robot_->get_current_configuration();
  snapshot.task_states.reserve(tasks_.size());
  for (const auto &task : tasks_) {
    if (!task) {
      continue;
    }
    snapshot.task_states.push_back(
        {task.get(), task->getSolveMode(), task->getAllowMinErrorFallback(),
         task->getLastEffectiveMode(), task->getUsedMinErrorFallback()});
  }
  snapshot.current_auto_task_layout = current_auto_task_layout_;
  snapshot.auto_layout_below_low_count = auto_layout_below_low_count_;
  snapshot.auto_layout_has_feedback = auto_layout_has_feedback_;
  snapshot.auto_layout_binding_score = auto_layout_binding_score_;
  snapshot.advisor_scale_current = advisor_scale_current_;
  snapshot.advisor_scale_ratio_sum = advisor_scale_ratio_sum_;
  snapshot.advisor_scale_epoch_time_s = advisor_scale_epoch_time_s_;
  snapshot.advisor_scale_sample_count = advisor_scale_sample_count_;
  snapshot.previous_dq = previous_dq_;
  snapshot.position_step_merit_window_anchor =
      position_step_merit_window_anchor_;
  snapshot.position_step_merit_priority = position_step_merit_priority_;
  snapshot.position_step_stationary_anchor_blocks =
      position_step_stationary_anchor_blocks_;
  snapshot.position_step_collision_best_merit = position_step_collision_best_merit_;
  snapshot.position_step_merit_window_motion =
      position_step_merit_window_motion_;
  snapshot.position_step_merit_window_samples =
      position_step_merit_window_samples_;
  snapshot.position_step_merit_window_last_delta =
      position_step_merit_window_last_delta_;
  snapshot.position_step_merit_window_direction_reversals =
      position_step_merit_window_direction_reversals_;
  snapshot.position_step_merit_window_last_merits =
      position_step_merit_window_last_merits_;
  snapshot.position_step_merit_window_error_increases =
      position_step_merit_window_error_increases_;
  snapshot.position_step_continuity_state = position_step_continuity_state_;
  snapshot.position_step_physical_recovery_active =
      position_step_physical_recovery_active_;
  snapshot.position_step_physical_recovery_anchor_blocks =
      position_step_physical_recovery_anchor_blocks_;
  snapshot.stall_config = stall_config_;
  snapshot.stall_state = stall_state_;
  snapshot.stall_user_configured = stall_user_configured_;
  snapshot.elastic_band_config = elastic_band_config_;
  snapshot.elastic_band_state = elastic_band_state_;
  snapshot.collision_constraint = collision_constraint_;
  snapshot.per_pair_min_distance_overrides = per_pair_min_distance_overrides_;
  snapshot.per_pair_deferred_overrides = per_pair_deferred_overrides_;
  snapshot.collision_pair_distance_floor = collision_pair_distance_floor_;
  snapshot.position_step_collision_command_floor_distances =
      position_step_collision_command_floor_distances_;
  snapshot.collision_cache_frozen_indices = collision_cache_frozen_indices_;
  snapshot.last_collision_debug = last_collision_debug_;
  snapshot.last_collision_debug_list = last_collision_debug_list_;
  snapshot.last_collision_constraint_pair_indices =
      last_collision_constraint_pair_indices_;
  snapshot.collision_cached_candidate_pair_indices =
      collision_cached_candidate_pair_indices_;
  snapshot.collision_pair_bound_valid = collision_pair_bound_valid_;
  snapshot.collision_pair_last_signed_distance =
      collision_pair_last_signed_distance_;
  snapshot.collision_pair_last_rel_translation_norm =
      collision_pair_last_rel_translation_norm_;
  snapshot.collision_pair_last_rel_rotation =
      collision_pair_last_rel_rotation_;
  snapshot.collision_pair_cache_has_full_scan =
      collision_pair_cache_has_full_scan_;
  snapshot.collision_pair_cache_steps_since_refresh =
      collision_pair_cache_steps_since_refresh_;
  snapshot.last_collision_pairs_considered = last_collision_pairs_considered_;
  snapshot.last_collision_exact_distance_queries =
      last_collision_exact_distance_queries_;
  snapshot.last_collision_bound_culled_pairs =
      last_collision_bound_culled_pairs_;
  snapshot.last_collision_budget_exhausted = last_collision_budget_exhausted_;
  snapshot.last_constraint_min_distance = last_constraint_min_distance_;
  snapshot.last_constraint_min_recovery_margin =
      last_constraint_min_recovery_margin_;
  snapshot.last_constraint_was_full_scan = last_constraint_was_full_scan_;
  snapshot.last_collision_constraint_result =
      last_collision_constraint_result_;
  snapshot.last_collision_constraint_row_dt =
      last_collision_constraint_row_dt_;
  snapshot.last_collision_constraint_q = last_collision_constraint_q_;
  snapshot.post_step_collision_distance_cache =
      post_step_collision_distance_cache_;
  snapshot.last_post_step_collision_exact_distance_queries =
      last_post_step_collision_exact_distance_queries_;
  snapshot.last_post_step_collision_motion_bound_culled_pairs =
      last_post_step_collision_motion_bound_culled_pairs_;
  snapshot.last_collision_sphere_culled_pairs =
      last_collision_sphere_culled_pairs_;
  snapshot.last_solution_dq_norm = last_solution_dq_norm_;
  snapshot.collision_stuck_counters = collision_stuck_counters_;
  snapshot.collision_stuck_last_distances = collision_stuck_last_distances_;
  return snapshot;
}

void KinematicsSolver::restore_position_step_mutable_state(
    const PositionStepMutableStateSnapshot &snapshot) {
  if (snapshot.robot_q.size() == robot_->nq()) {
    robot_->update_configuration(snapshot.robot_q);
  }
  for (const auto &state : snapshot.task_states) {
    if (state.task == nullptr) {
      continue;
    }
    state.task->setSolveMode(state.solve_mode);
    state.task->setAllowMinErrorFallback(state.allow_min_error_fallback);
    state.task->setLastEffectiveMode(state.last_effective_mode);
    state.task->setUsedMinErrorFallback(state.used_min_error_fallback);
  }
  current_auto_task_layout_ = snapshot.current_auto_task_layout;
  auto_layout_below_low_count_ = snapshot.auto_layout_below_low_count;
  auto_layout_has_feedback_ = snapshot.auto_layout_has_feedback;
  auto_layout_binding_score_ = snapshot.auto_layout_binding_score;
  advisor_scale_current_ = snapshot.advisor_scale_current;
  advisor_scale_ratio_sum_ = snapshot.advisor_scale_ratio_sum;
  advisor_scale_epoch_time_s_ = snapshot.advisor_scale_epoch_time_s;
  advisor_scale_sample_count_ = snapshot.advisor_scale_sample_count;
  previous_dq_ = snapshot.previous_dq;
  position_step_merit_window_anchor_ =
      snapshot.position_step_merit_window_anchor;
  position_step_merit_priority_ = snapshot.position_step_merit_priority;
  position_step_stationary_anchor_blocks_ =
      snapshot.position_step_stationary_anchor_blocks;
  position_step_collision_best_merit_ = snapshot.position_step_collision_best_merit;
  position_step_merit_window_motion_ =
      snapshot.position_step_merit_window_motion;
  position_step_merit_window_samples_ =
      snapshot.position_step_merit_window_samples;
  position_step_merit_window_last_delta_ =
      snapshot.position_step_merit_window_last_delta;
  position_step_merit_window_direction_reversals_ =
      snapshot.position_step_merit_window_direction_reversals;
  position_step_merit_window_last_merits_ =
      snapshot.position_step_merit_window_last_merits;
  position_step_merit_window_error_increases_ =
      snapshot.position_step_merit_window_error_increases;
  position_step_continuity_state_ = snapshot.position_step_continuity_state;
  position_step_physical_recovery_active_ =
      snapshot.position_step_physical_recovery_active;
  position_step_physical_recovery_anchor_blocks_ =
      snapshot.position_step_physical_recovery_anchor_blocks;
  for (auto &kv : pose_task_groups_) {
    if (kv.second && kv.second->auto_switch()) {
      kv.second->set_layout(current_auto_task_layout_);
    }
  }
  stall_config_ = snapshot.stall_config;
  stall_state_ = snapshot.stall_state;
  stall_user_configured_ = snapshot.stall_user_configured;
  elastic_band_config_ = snapshot.elastic_band_config;
  elastic_band_state_ = snapshot.elastic_band_state;
  collision_constraint_ = snapshot.collision_constraint;
  per_pair_min_distance_overrides_ =
      snapshot.per_pair_min_distance_overrides;
  per_pair_deferred_overrides_ = snapshot.per_pair_deferred_overrides;
  collision_pair_distance_floor_ = snapshot.collision_pair_distance_floor;
  position_step_collision_command_floor_distances_ =
      snapshot.position_step_collision_command_floor_distances;
  collision_cache_frozen_indices_ = snapshot.collision_cache_frozen_indices;
  last_collision_debug_ = snapshot.last_collision_debug;
  last_collision_debug_list_ = snapshot.last_collision_debug_list;
  last_collision_constraint_pair_indices_ =
      snapshot.last_collision_constraint_pair_indices;
  collision_cached_candidate_pair_indices_ =
      snapshot.collision_cached_candidate_pair_indices;
  collision_pair_bound_valid_ = snapshot.collision_pair_bound_valid;
  collision_pair_last_signed_distance_ =
      snapshot.collision_pair_last_signed_distance;
  collision_pair_last_rel_translation_norm_ =
      snapshot.collision_pair_last_rel_translation_norm;
  collision_pair_last_rel_rotation_ =
      snapshot.collision_pair_last_rel_rotation;
  collision_pair_cache_has_full_scan_ =
      snapshot.collision_pair_cache_has_full_scan;
  collision_pair_cache_steps_since_refresh_ =
      snapshot.collision_pair_cache_steps_since_refresh;
  last_collision_pairs_considered_ = snapshot.last_collision_pairs_considered;
  last_collision_exact_distance_queries_ =
      snapshot.last_collision_exact_distance_queries;
  last_collision_bound_culled_pairs_ =
      snapshot.last_collision_bound_culled_pairs;
  last_collision_budget_exhausted_ = snapshot.last_collision_budget_exhausted;
  last_constraint_min_distance_ = snapshot.last_constraint_min_distance;
  last_constraint_min_recovery_margin_ =
      snapshot.last_constraint_min_recovery_margin;
  last_constraint_was_full_scan_ = snapshot.last_constraint_was_full_scan;
  last_collision_constraint_result_ =
      snapshot.last_collision_constraint_result;
  last_collision_constraint_row_dt_ =
      snapshot.last_collision_constraint_row_dt;
  last_collision_constraint_q_ = snapshot.last_collision_constraint_q;
  post_step_collision_distance_cache_ =
      snapshot.post_step_collision_distance_cache;
  last_post_step_collision_exact_distance_queries_ =
      snapshot.last_post_step_collision_exact_distance_queries;
  last_post_step_collision_motion_bound_culled_pairs_ =
      snapshot.last_post_step_collision_motion_bound_culled_pairs;
  last_collision_sphere_culled_pairs_ =
      snapshot.last_collision_sphere_culled_pairs;
  last_solution_dq_norm_ = snapshot.last_solution_dq_norm;
  collision_stuck_counters_ = snapshot.collision_stuck_counters;
  collision_stuck_last_distances_ = snapshot.collision_stuck_last_distances;
  pending_velocity_lock_indices_.clear();
  position_step_locked_indices_.clear();
  pending_step_torso_constraint_.reset();
  pending_reuse_current_kinematics_ = false;
  pending_step_validation_dt_.reset();
  pending_position_step_priority_constraints_.clear();
}

PositionIKResult KinematicsSolver::solve_position_step_with_preferred_lock(
    const Eigen::VectorXd &current_q, const Eigen::Matrix4d &target_pose,
    const std::string &frame_task_name, const PositionStepOptions &options) {
  PositionStepOptions continuity_options =
      make_preferred_lock_continuity_options(options);
  PositionStepOptions locked_options =
      make_preferred_lock_candidate_options(continuity_options);
  const PositionStepMutableStateSnapshot snapshot =
      capture_position_step_mutable_state();

  struct ScopedPreferredLockSuppression {
    KinematicsSolver *solver;
    bool saved = false;
    explicit ScopedPreferredLockSuppression(KinematicsSolver *solver_in)
        : solver(solver_in),
          saved(solver_in != nullptr
                    ? solver_in->suppress_preferred_lock_step_retry_
                    : false) {
      if (solver != nullptr) {
        solver->suppress_preferred_lock_step_retry_ = true;
      }
    }
    ~ScopedPreferredLockSuppression() {
      if (solver != nullptr) {
        solver->suppress_preferred_lock_step_retry_ = saved;
      }
    }
  } suppress(this);
  (void)suppress;

  auto now = []() { return std::chrono::high_resolution_clock::now(); };
  auto elapsed_ms = [](auto start) {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::high_resolution_clock::now() - start)
               .count() /
           1000.0;
  };

  const auto candidate_start = now();
  PositionIKResult candidate = solve_position_step(
      current_q, target_pose, frame_task_name, locked_options);
  const double candidate_time_ms = elapsed_ms(candidate_start);

  auto compute_errors_at = [&](const Eigen::VectorXd &q) {
    PositionStepTargetErrorSummary out;
    if (q.size() != robot_->nq() || !q.allFinite()) {
      return out;
    }
    const Eigen::VectorXd saved_q = robot_->get_current_configuration();
    robot_->update_configuration(q);
    auto it = task_map_.find(frame_task_name);
    auto frame_task =
        (it != task_map_.end()) ? std::dynamic_pointer_cast<FrameTask>(it->second)
                                : nullptr;
    if (frame_task) {
      frame_task->setTargetPose(target_pose.block<3, 1>(0, 3),
                                target_pose.block<3, 3>(0, 0));
      frame_task->update(*robot_);
      const Eigen::VectorXd &error = frame_task->getError();
      if (error.size() == 3) {
        if (frame_task->getType() == TaskType::FRAME_ORIENTATION) {
          out.max_position_error = 0.0;
          out.max_orientation_error = error.head<3>().norm();
        } else {
          out.max_position_error = error.head<3>().norm();
          out.max_orientation_error = 0.0;
        }
      } else if (error.size() >= 6) {
        out.max_position_error = error.head<3>().norm();
        out.max_orientation_error = error.tail<3>().norm();
      }
    }
    robot_->update_configuration(saved_q);
    return out;
  };

  const PositionStepTargetErrorSummary entry_errors =
      compute_errors_at(current_q);
  const PositionStepTargetErrorSummary errors =
      compute_errors_at(candidate.q_solution);

  const double step_norm =
      (candidate.q_solution.size() == current_q.size())
          ? (candidate.q_solution - current_q).norm()
          : std::numeric_limits<double>::quiet_NaN();
  const bool accept = preferred_lock_candidate_acceptable(
      candidate, entry_errors, errors, step_norm, options);
  if (accept) {
    annotate_preferred_lock_result(candidate, candidate, errors, step_norm,
                                   candidate_time_ms, true);
    return candidate;
  }

  restore_position_step_mutable_state(snapshot);
  PositionIKResult fallback =
      solve_position_step(current_q, target_pose, frame_task_name,
                          continuity_options);
  annotate_preferred_lock_result(fallback, candidate, errors, step_norm,
                                 candidate_time_ms, false);
  return fallback;
}

PositionIKResult KinematicsSolver::solve_position_step_with_preferred_lock(
    const Eigen::VectorXd &current_q, const std::vector<TaskTarget> &targets,
    const PositionStepOptions &options) {
  PositionStepOptions continuity_options =
      make_preferred_lock_continuity_options(options);
  PositionStepOptions locked_options =
      make_preferred_lock_candidate_options(continuity_options);
  const PositionStepMutableStateSnapshot snapshot =
      capture_position_step_mutable_state();

  struct ScopedPreferredLockSuppression {
    KinematicsSolver *solver;
    bool saved = false;
    explicit ScopedPreferredLockSuppression(KinematicsSolver *solver_in)
        : solver(solver_in),
          saved(solver_in != nullptr
                    ? solver_in->suppress_preferred_lock_step_retry_
                    : false) {
      if (solver != nullptr) {
        solver->suppress_preferred_lock_step_retry_ = true;
      }
    }
    ~ScopedPreferredLockSuppression() {
      if (solver != nullptr) {
        solver->suppress_preferred_lock_step_retry_ = saved;
      }
    }
  } suppress(this);
  (void)suppress;

  auto now = []() { return std::chrono::high_resolution_clock::now(); };
  auto elapsed_ms = [](auto start) {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::high_resolution_clock::now() - start)
               .count() /
           1000.0;
  };

  const auto candidate_start = now();
  PositionIKResult candidate =
      solve_position_step(current_q, targets, locked_options);
  const double candidate_time_ms = elapsed_ms(candidate_start);

  auto compute_errors_at = [&](const Eigen::VectorXd &q) {
    PositionStepTargetErrorSummary out;
    if (q.size() != robot_->nq() || !q.allFinite()) {
      return out;
    }
    const Eigen::VectorXd saved_q = robot_->get_current_configuration();
    robot_->update_configuration(q);
    double max_position = 0.0;
    double max_orientation = 0.0;
    bool saw_target = false;
    for (const auto &target : targets) {
      auto it = task_map_.find(target.task_name);
      if (it == task_map_.end() || !it->second) {
        continue;
      }
      const auto &task = it->second;
      if (auto frame_task = std::dynamic_pointer_cast<FrameTask>(task)) {
        frame_task->setTargetPose(target.target_pose.block<3, 1>(0, 3),
                                  target.target_pose.block<3, 3>(0, 0));
      } else if (auto absolute_task =
                     std::dynamic_pointer_cast<AbsoluteFrameTask>(task)) {
        if (target.has_secondary_target_pose) {
          absolute_task->set_target_from_arm_targets(
              target.target_pose, target.secondary_target_pose);
        } else {
          absolute_task->setTargetPose(target.target_pose.block<3, 1>(0, 3),
                                       target.target_pose.block<3, 3>(0, 0));
        }
      } else if (auto relative_task =
                     std::dynamic_pointer_cast<RelativeFrameTask>(task)) {
        relative_task->setTargetPose(target.target_pose.block<3, 1>(0, 3),
                                     target.target_pose.block<3, 3>(0, 0));
      } else {
        continue;
      }

      task->update(*robot_);
      const Eigen::VectorXd &error = task->getError();
      if (error.size() == 3) {
        bool is_orientation_only = false;
        if (auto frame_task = std::dynamic_pointer_cast<FrameTask>(task)) {
          is_orientation_only =
              frame_task->getType() == TaskType::FRAME_ORIENTATION;
        }
        if (is_orientation_only) {
          max_orientation = std::max(max_orientation, error.head<3>().norm());
        } else {
          max_position = std::max(max_position, error.head<3>().norm());
        }
        saw_target = true;
      } else if (error.size() >= 6) {
        max_position = std::max(max_position, error.head<3>().norm());
        max_orientation = std::max(max_orientation, error.tail<3>().norm());
        saw_target = true;
      }
    }
    if (saw_target) {
      out.max_position_error = max_position;
      out.max_orientation_error = max_orientation;
    }
    robot_->update_configuration(saved_q);
    return out;
  };

  const PositionStepTargetErrorSummary entry_errors =
      compute_errors_at(current_q);
  const PositionStepTargetErrorSummary errors =
      compute_errors_at(candidate.q_solution);

  const double step_norm =
      (candidate.q_solution.size() == current_q.size())
          ? (candidate.q_solution - current_q).norm()
          : std::numeric_limits<double>::quiet_NaN();
  const bool accept = preferred_lock_candidate_acceptable(
      candidate, entry_errors, errors, step_norm, options);
  if (accept) {
    annotate_preferred_lock_result(candidate, candidate, errors, step_norm,
                                   candidate_time_ms, true);
    return candidate;
  }

  restore_position_step_mutable_state(snapshot);
  PositionIKResult fallback =
      solve_position_step(current_q, targets, continuity_options);
  annotate_preferred_lock_result(fallback, candidate, errors, step_norm,
                                 candidate_time_ms, false);
  return fallback;
}



PositionIKResult KinematicsSolver::solve_position(
    const Eigen::VectorXd &seed_q, const Eigen::Matrix4d &target_pose,
    const std::string &frame_name, const PositionIKOptions &options) {
  if (options.primary_solve_mode == TaskSolveMode::kCertifiedBend) {
    // Certified bending is a solve_position_step() feature; iterative
    // solve_position() treats CERTIFIED_BEND exactly as SCALE.
    PositionIKOptions scale_options = options;
    scale_options.primary_solve_mode = TaskSolveMode::kScale;
    return solve_position(seed_q, target_pose, frame_name, scale_options);
  }
  const CertifiedBendModeScope certified_bend_scope(tasks_);

  PositionIKResult result;
  result.status = SolverStatus::kSuccess;
  std::vector<double> position_trace;
  std::vector<double> orientation_trace;
  position_trace.reserve(options.max_iterations);
  orientation_trace.reserve(options.max_iterations);
  double prev_combined_error = std::numeric_limits<double>::infinity();
  int stagnation_iters = 0;

  if (seed_q.size() != robot_->nq()) {
    result.status = SolverStatus::kInvalidInput;
    result.status_message =
        "seed_q size does not match robot nq in solve_position";
    return result;
  }
  if (options.nullspace_bias.has_value() &&
      options.nullspace_bias->size() != robot_->nq()) {
    result.status = SolverStatus::kInvalidInput;
    result.status_message =
        "nullspace_bias size does not match robot nq in solve_position";
    return result;
  }
  {
    std::unordered_set<int> seen;
    for (int idx : options.nullspace_active_joints) {
      if (idx < 0 || idx >= robot_->nv()) {
        result.status = SolverStatus::kInvalidInput;
        result.status_message =
            "nullspace_active_joints contains out-of-range index";
        return result;
      }
      if (!seen.insert(idx).second) {
        result.status = SolverStatus::kInvalidInput;
        result.status_message =
            "nullspace_active_joints contains duplicate index";
        return result;
      }
    }
  }
  if (options.nullspace_joint_weights.has_value()) {
    const int expected_size =
        options.nullspace_active_joints.empty()
            ? static_cast<int>(robot_->nv())
            : static_cast<int>(options.nullspace_active_joints.size());
    if (options.nullspace_joint_weights->size() != expected_size) {
      result.status = SolverStatus::kInvalidInput;
      result.status_message =
          "nullspace_joint_weights size mismatch for selected nullspace joints";
      return result;
    }
  }

  const auto &torso_opts = options.torso_constraint;
  const bool torso_enabled = torso_opts.enabled;
  const bool torso_has_pose_bounds = torso_opts.pose_lower_bounds.has_value() ||
                                     torso_opts.pose_upper_bounds.has_value();
  if (torso_enabled) {
    if (torso_opts.frame_name.empty()) {
      result.status = SolverStatus::kInvalidInput;
      result.status_message =
          "torso_constraint.frame_name must be set when torso constraint is enabled";
      return result;
    }
    if (!robot_->has_frame(torso_opts.frame_name)) {
      result.status = SolverStatus::kInvalidInput;
      result.status_message =
          "torso_constraint.frame_name not found in robot model";
      return result;
    }
    if (torso_has_pose_bounds !=
        (torso_opts.pose_lower_bounds.has_value() &&
         torso_opts.pose_upper_bounds.has_value())) {
      result.status = SolverStatus::kInvalidInput;
      result.status_message =
          "torso_constraint pose bounds require both lower and upper vectors";
      return result;
    }
    if (torso_has_pose_bounds) {
      if (torso_opts.pose_bounds_reference_pose.has_value()) {
        const Eigen::Matrix4d &M = torso_opts.pose_bounds_reference_pose.value();
        if (M.rows() != 4 || M.cols() != 4) {
          result.status = SolverStatus::kInvalidInput;
          result.status_message =
              "torso_constraint.pose_bounds_reference_pose must be 4x4";
          return result;
        }
        for (int r = 0; r < 4; ++r) {
          for (int c = 0; c < 4; ++c) {
            if (!std::isfinite(M(r, c))) {
              result.status = SolverStatus::kInvalidInput;
              result.status_message =
                  "torso_constraint.pose_bounds_reference_pose contains non-finite values";
              return result;
            }
          }
        }
      }
      if (torso_opts.pose_lower_bounds->size() != 6 ||
          torso_opts.pose_upper_bounds->size() != 6 ||
          torso_opts.pose_axis_mask.size() != 6 ||
          torso_opts.velocity_limits.size() != 6 ||
          torso_opts.acceleration_limits.size() != 6) {
        result.status = SolverStatus::kInvalidInput;
        result.status_message =
            "torso_constraint bounds, mask, velocity_limits, and acceleration_limits must all be size 6";
        return result;
      }
      for (int i = 0; i < 6; ++i) {
        if (torso_opts.pose_lower_bounds->coeff(i) >
            torso_opts.pose_upper_bounds->coeff(i)) {
          result.status = SolverStatus::kInvalidInput;
          result.status_message =
              "torso_constraint lower bound exceeds upper bound";
          return result;
        }
        if (torso_opts.pose_axis_mask.coeff(i) > 0.5 &&
            (torso_opts.velocity_limits.coeff(i) <= 0.0 ||
             torso_opts.acceleration_limits.coeff(i) <= 0.0)) {
          result.status = SolverStatus::kInvalidInput;
          result.status_message =
              "torso_constraint velocity/acceleration limits must be positive on constrained axes";
          return result;
        }
      }
      if (!std::isfinite(torso_opts.pose_bound_softening_fraction) ||
          torso_opts.pose_bound_softening_fraction < 0.0 ||
          torso_opts.pose_bound_softening_fraction > 1.0) {
        result.status = SolverStatus::kInvalidInput;
        result.status_message =
            "torso_constraint.pose_bound_softening_fraction must be in [0, 1]";
        return result;
      }
      if (!std::isfinite(torso_opts.velocity_box_headroom.fraction) ||
          torso_opts.velocity_box_headroom.fraction < 0.0 ||
          torso_opts.velocity_box_headroom.fraction > 1.0) {
        result.status = SolverStatus::kInvalidInput;
        result.status_message =
            "torso_constraint.velocity_box_headroom.fraction must be in [0, 1]";
        return result;
      }
      if (!std::isfinite(torso_opts.velocity_box_headroom.activation_margin) ||
          torso_opts.velocity_box_headroom.activation_margin < 0.0) {
        result.status = SolverStatus::kInvalidInput;
        result.status_message = "torso_constraint.velocity_box_headroom.activation_margin must be >= 0";
        return result;
      }
    }
  }

  auto frame_task = std::make_shared<FrameTask>(
      "position_ik_task", robot_, frame_name, TaskType::FRAME_POSE);
  if (!options.excluded_joint_indices.empty()) {
    frame_task->set_excluded_joint_indices(options.excluded_joint_indices);
  }

  std::shared_ptr<FrameTask> torso_task = nullptr;
  if (torso_enabled) {
    torso_task = std::make_shared<FrameTask>(
        "torso_orientation_task", robot_, torso_opts.frame_name,
        TaskType::FRAME_ORIENTATION);
    torso_task->setOrientationMask(torso_opts.orientation_mask);
    torso_task->setWeight(torso_opts.orientation_gain);
    torso_task->setPriority(1);
    torso_task->setSolveMode(TaskSolveMode::kMinError);
    torso_task->setAllowMinErrorFallback(false);
    if (!options.excluded_joint_indices.empty()) {
      torso_task->set_excluded_joint_indices(options.excluded_joint_indices);
    }
  }

  std::shared_ptr<PostureTask> posture_task = nullptr;
  if (options.nullspace_bias.has_value()) {
    if (!options.nullspace_active_joints.empty()) {
      posture_task = std::make_shared<PostureTask>(
          "nullspace_task", robot_, options.nullspace_active_joints);
    } else {
      posture_task = std::make_shared<PostureTask>("nullspace_task", robot_);
    }
    posture_task->setTargetConfiguration(options.nullspace_bias.value());
    posture_task->setWeight(options.nullspace_gain);
    if (options.nullspace_joint_weights.has_value()) {
      if (options.nullspace_active_joints.empty()) {
        posture_task->setJointWeights(options.nullspace_joint_weights.value());
      } else {
        posture_task->setControlledJointWeights(
            options.nullspace_joint_weights.value());
      }
    }
    posture_task->setPriority(torso_task ? 2 : 1);
    posture_task->setSolveMode(TaskSolveMode::kMinError);
    posture_task->setAllowMinErrorFallback(false);
    if (!options.excluded_joint_indices.empty()) {
      posture_task->set_excluded_joint_indices(options.excluded_joint_indices);
    }
  }

  const bool auto_stall = options.stall_recovery && !stall_config_.enabled;
  if (auto_stall) {
    const double nominal =
        get_collision_min_distance() > 0.0 ? get_collision_min_distance() : 0.0;
    enable_stall_handler(nominal);
  }

  if (options.elastic_band && !elastic_band_config_.enabled) {
    robot_->update_configuration(seed_q);
    enable_elastic_band(0.05);
    configure_elastic_band(/*delta_max=*/0.05, /*expand_rate=*/0.01,
                           /*decay_rate=*/0.2, /*stall_threshold=*/3,
                           /*expand_only_saturated=*/true);
  }

  Eigen::VectorXd q_current = seed_q;
  const Eigen::VectorXd q_reference = seed_q;
  const auto &velocity_to_config_index = velocity_to_config_index_cache();
  robot_->update_configuration(q_current);

  pinocchio::SE3 torso_reference_pose = pinocchio::SE3::Identity();
  if (torso_task) {
    torso_reference_pose = robot_->get_frame_pose(torso_opts.frame_name);
    const Eigen::Matrix3d torso_target_orientation =
        torso_opts.target_orientation.has_value()
            ? torso_opts.target_orientation.value()
            : torso_reference_pose.rotation();
    torso_task->setTargetOrientation(torso_target_orientation);
  }

  pinocchio::SE3 torso_pose_bounds_reference = pinocchio::SE3::Identity();
  if (torso_has_pose_bounds) {
    if (torso_opts.pose_bounds_reference_pose.has_value()) {
      const Eigen::Matrix4d &M = torso_opts.pose_bounds_reference_pose.value();
      torso_pose_bounds_reference =
          pinocchio::SE3(M.block<3, 3>(0, 0), M.block<3, 1>(0, 3));
    } else {
      torso_pose_bounds_reference =
          robot_->get_frame_pose(torso_opts.frame_name);
    }
  }

  Eigen::Vector3d target_position = target_pose.block<3, 1>(0, 3);
  Eigen::Matrix3d target_rotation = target_pose.block<3, 3>(0, 0);

  frame_task->setTargetPosition(target_position);
  frame_task->setTargetOrientation(target_rotation);
  frame_task->setWeight(10.0);
  frame_task->setPriority(0);
  frame_task->setSolveMode(options.primary_solve_mode);
  frame_task->setAllowMinErrorFallback(
      options.primary_allow_min_error_fallback);

  int iter = 0;
  bool converged = false;
  bool stagnation_abort = false;
  bool collision_violated_flag_mt = false;
  std::vector<Eigen::VectorXd> goals;
  std::vector<Eigen::MatrixXd> jacobians;
  std::vector<ObjectiveSolveConfig> objective_configs;
  goals.reserve(3);
  jacobians.reserve(3);
  objective_configs.reserve(3);
  Eigen::MatrixXd C;
  Eigen::VectorXd c_lower;
  Eigen::VectorXd c_upper;

  while (iter < options.max_iterations && !converged) {
    frame_task->update(*robot_);

    Eigen::VectorXd error = frame_task->getError();
    double pos_error = error.head(3).norm();
    double ori_error = error.tail(3).norm();
    position_trace.push_back(pos_error);
    orientation_trace.push_back(ori_error);

    if (position_ik_debug_) {
      std::cout << "[embodiK][IKDebug] iter " << iter
                << " pos_err=" << pos_error << " ori_err=" << ori_error
                << std::endl;
    }

    if (pos_error < options.position_tolerance &&
        ori_error < options.orientation_tolerance) {
      converged = true;
      break;
    }

    double combined_error = pos_error + ori_error;
    if (combined_error < prev_combined_error - options.stagnation_tolerance) {
      prev_combined_error = combined_error;
      stagnation_iters = 0;
    } else {
      stagnation_iters++;
      if (stagnation_iters >= options.stagnation_iterations) {
        if (position_ik_debug_) {
          std::cout << "[embodiK][IKDebug] Stagnation detected after "
                    << stagnation_iters << " iterations; aborting."
                    << std::endl;
        }
        stagnation_abort = true;
        break;
      }
    }

    goals.clear();
    jacobians.clear();
    objective_configs.clear();

    Eigen::VectorXd v_desired = frame_task->getVelocity();
    if (v_desired.size() >= 6) {
      v_desired.head(3) *= options.position_gain;
      v_desired.tail(3) *= options.orientation_gain;
    }

    if (options.max_linear_step > 0 || options.max_angular_step > 0) {
      double linear_vel = v_desired.head(3).norm();
      double angular_vel = v_desired.tail(3).norm();

      double scale = 1.0;
      if (linear_vel > options.max_linear_step / options.dt) {
        scale = std::min(scale,
                         (options.max_linear_step / options.dt) / linear_vel);
      }
      if (angular_vel > options.max_angular_step / options.dt) {
        scale = std::min(scale,
                         (options.max_angular_step / options.dt) / angular_vel);
      }
      v_desired *= scale;
    }

    goals.push_back(v_desired);
    jacobians.push_back(frame_task->getJacobian());
    // With all feedback disabled, solve_position is a joint/nullspace-only
    // problem. Keep the existing mixed-component feedback semantics.
    const bool feedback_disabled =
        (frame_task->getType() == TaskType::FRAME_POSE &&
         options.position_gain == 0.0 && options.orientation_gain == 0.0) ||
        (frame_task->getType() == TaskType::FRAME_POSITION &&
         options.position_gain == 0.0) ||
        (frame_task->getType() == TaskType::FRAME_ORIENTATION &&
         options.orientation_gain == 0.0);
    if (feedback_disabled) {
      jacobians.back().setZero();
    }
    // SCALE_ELASTIC is treated as SCALE in the SNS solver.
    const auto effective_primary_mode =
        (options.primary_solve_mode == TaskSolveMode::kScaleElastic)
            ? TaskSolveMode::kScale
            : options.primary_solve_mode;
    objective_configs.push_back(
        ObjectiveSolveConfig{0, effective_primary_mode,
                             options.primary_allow_min_error_fallback});

    if (torso_task) {
      torso_task->update(*robot_);
      goals.push_back(torso_task->getVelocity());
      jacobians.push_back(torso_task->getJacobian());
      objective_configs.push_back(
          ObjectiveSolveConfig{1, TaskSolveMode::kMinError, false});
    }

    if (posture_task) {
      posture_task->update(*robot_);
      goals.push_back(posture_task->getVelocity());
      jacobians.push_back(posture_task->getJacobian());
      objective_configs.push_back(
          ObjectiveSolveConfig{torso_task ? 2 : 1, TaskSolveMode::kMinError,
                               false});
    }

    Eigen::MatrixXd contact_P_c;
    const bool use_contact_projection = !contact_frames_.empty();
    if (use_contact_projection) {
      contact_P_c = compute_contact_projector();
      for (auto &J : jacobians) {
        J = J * contact_P_c;
      }
    }

    std::optional<CollisionConstraintResult> collision_constraint_result =
        std::nullopt;
    if (collision_constraint_.has_value() && collision_constraint_->enabled) {
      collision_constraint_result = compute_collision_constraint();
    }
    if (collision_constraint_result.has_value() &&
        !options.excluded_joint_indices.empty()) {
      zero_excluded_columns(collision_constraint_result->jacobian,
                            options.excluded_joint_indices);
    }
    std::optional<ComConstraintResult> com_constraint_result = std::nullopt;
    if (com_constraint_.has_value() && com_constraint_->enabled) {
      com_constraint_result = compute_com_constraint();
    }
    if (com_constraint_result.has_value() &&
        !options.excluded_joint_indices.empty()) {
      zero_excluded_columns(com_constraint_result->jacobian,
                            options.excluded_joint_indices);
    }
    if (use_contact_projection && collision_constraint_result.has_value()) {
      collision_constraint_result->jacobian =
          collision_constraint_result->jacobian * contact_P_c;
    }

    std::optional<LinearVelocityConstraintResult> linear_constraint_result =
        compute_linear_velocity_constraints();
    if (linear_constraint_result.has_value() &&
        !options.excluded_joint_indices.empty()) {
      for (int idx : options.excluded_joint_indices) {
        if (idx >= 0 && idx < linear_constraint_result->jacobian.cols()) {
          linear_constraint_result->jacobian.col(idx).setZero();
        }
      }
    }
    if (use_contact_projection && linear_constraint_result.has_value()) {
      linear_constraint_result->jacobian =
          linear_constraint_result->jacobian * contact_P_c;
    }

    std::optional<LinearVelocityConstraintResult> tight_pose_constraint_result =
        compute_tight_frame_pose_constraints();
    if (tight_pose_constraint_result.has_value() &&
        !options.excluded_joint_indices.empty()) {
      for (int idx : options.excluded_joint_indices) {
        if (idx >= 0 && idx < tight_pose_constraint_result->jacobian.cols()) {
          tight_pose_constraint_result->jacobian.col(idx).setZero();
        }
      }
    }
    if (use_contact_projection && tight_pose_constraint_result.has_value()) {
      tight_pose_constraint_result->jacobian =
          tight_pose_constraint_result->jacobian * contact_P_c;
    }

    std::optional<LinearVelocityConstraintResult> tight_point_constraint_result =
        compute_tight_point_constraints();
    if (tight_point_constraint_result.has_value() &&
        !options.excluded_joint_indices.empty()) {
      for (int idx : options.excluded_joint_indices) {
        if (idx >= 0 && idx < tight_point_constraint_result->jacobian.cols()) {
          tight_point_constraint_result->jacobian.col(idx).setZero();
        }
      }
    }
    if (use_contact_projection && tight_point_constraint_result.has_value()) {
      tight_point_constraint_result->jacobian =
          tight_point_constraint_result->jacobian * contact_P_c;
    }

    std::optional<ConstraintBlock> torso_constraint_result = std::nullopt;
    if (torso_task && torso_has_pose_bounds) {
      torso_constraint_result = build_torso_pose_bound_rows(
          *this, *robot_, torso_opts, torso_pose_bounds_reference, options.dt,
          options.excluded_joint_indices);
      if (use_contact_projection && torso_constraint_result.has_value()) {
        torso_constraint_result->jacobian =
            torso_constraint_result->jacobian * contact_P_c;
      }
    }

    int num_constraints = robot_->nv();
    if (collision_constraint_result.has_value()) {
      num_constraints +=
          static_cast<int>(collision_constraint_result->jacobian.rows());
    }
    if (com_constraint_result.has_value()) {
      num_constraints +=
          static_cast<int>(com_constraint_result->jacobian.rows());
    }
    if (torso_constraint_result.has_value()) {
      num_constraints +=
          static_cast<int>(torso_constraint_result->jacobian.rows());
    }
    if (linear_constraint_result.has_value()) {
      num_constraints +=
          static_cast<int>(linear_constraint_result->jacobian.rows());
    }
    if (tight_pose_constraint_result.has_value()) {
      num_constraints +=
          static_cast<int>(tight_pose_constraint_result->jacobian.rows());
    }
    if (tight_point_constraint_result.has_value()) {
      num_constraints +=
          static_cast<int>(tight_point_constraint_result->jacobian.rows());
    }

    Eigen::MatrixXd C = Eigen::MatrixXd::Zero(num_constraints, robot_->nv());
    Eigen::VectorXd c_lower =
        Eigen::VectorXd::Constant(num_constraints, -1e10);
    Eigen::VectorXd c_upper =
        Eigen::VectorXd::Constant(num_constraints, 1e10);
    Eigen::VectorXd max_softening_factors =
        Eigen::VectorXd::Ones(num_constraints);

    C.block(0, 0, robot_->nv(), robot_->nv()) =
        Eigen::MatrixXd::Identity(robot_->nv(), robot_->nv());
    int constraint_idx = robot_->nv();

    if (use_position_limits_ || use_velocity_limits_) {
      auto vel_limits = robot_->get_velocity_limits();
      auto accel_limits = robot_->get_acceleration_limits();
      auto [q_min, q_max] = robot_->get_joint_limits();

      for (int i = 0; i < robot_->nv(); ++i) {
        double lower_margin = q_current[i] - q_min[i] - 0.02;
        double upper_margin = q_max[i] - q_current[i] - 0.02;

        auto [lower_limit, upper_limit] = calculate_velocity_box_constraint(
            lower_margin, upper_margin, vel_limits[i], accel_limits[i],
            options.dt);

        c_lower[i] = lower_limit;
        c_upper[i] = upper_limit;
      }
      if (options.limit_change_from_seed) {
        tighten_bounds_with_reference_corridor(
            c_lower, c_upper, q_reference, q_current, vel_limits, options.dt,
            options.dt,
            velocity_to_config_index, robot_->nv());
      }
    }

    if (collision_constraint_result.has_value()) {
      constraint_idx = append_constraint_block(
          C, c_lower, c_upper, constraint_idx, robot_->nv(),
          collision_constraint_result->jacobian,
          collision_constraint_result->lower_bounds,
          collision_constraint_result->upper_bounds);
    }
    if (com_constraint_result.has_value()) {
      constraint_idx = append_constraint_block(
          C, c_lower, c_upper, constraint_idx, robot_->nv(),
          com_constraint_result->jacobian, com_constraint_result->lower_bounds,
          com_constraint_result->upper_bounds);
    }
    if (torso_constraint_result.has_value()) {
      constraint_idx = append_constraint_block(
          C, c_lower, c_upper, constraint_idx, robot_->nv(),
          torso_constraint_result->jacobian,
          torso_constraint_result->lower_bounds,
          torso_constraint_result->upper_bounds);
    }
    if (linear_constraint_result.has_value()) {
      const auto &lc = linear_constraint_result.value();
      const int rows = static_cast<int>(lc.jacobian.rows());
      C.block(constraint_idx, 0, rows, robot_->nv()) = lc.jacobian;
      c_lower.segment(constraint_idx, rows) = lc.lower_bounds;
      c_upper.segment(constraint_idx, rows) = lc.upper_bounds;
      constraint_idx += rows;
    }
    if (tight_pose_constraint_result.has_value()) {
      const auto &tpc = tight_pose_constraint_result.value();
      const int rows = static_cast<int>(tpc.jacobian.rows());
      C.block(constraint_idx, 0, rows, robot_->nv()) = tpc.jacobian;
      c_lower.segment(constraint_idx, rows) = tpc.lower_bounds;
      c_upper.segment(constraint_idx, rows) = tpc.upper_bounds;
      max_softening_factors.segment(constraint_idx, rows).setConstant(4.0);
      constraint_idx += rows;
    }
    if (tight_point_constraint_result.has_value()) {
      const auto &tpc = tight_point_constraint_result.value();
      const int rows = static_cast<int>(tpc.jacobian.rows());
      C.block(constraint_idx, 0, rows, robot_->nv()) = tpc.jacobian;
      c_lower.segment(constraint_idx, rows) = tpc.lower_bounds;
      c_upper.segment(constraint_idx, rows) = tpc.upper_bounds;
      max_softening_factors.segment(constraint_idx, rows).setConstant(4.0);
      constraint_idx += rows;
    }

    const bool has_soft_rows = max_softening_factors.maxCoeff() > 1.0;
    if (has_soft_rows) {
      const int nv = robot_->nv();
      Eigen::VectorXd dq_lower_seed = Eigen::VectorXd::Constant(nv, -1e10);
      Eigen::VectorXd dq_upper_seed = Eigen::VectorXd::Constant(nv, 1e10);
      for (int i = 0; i < nv && i < c_lower.size() && i < c_upper.size(); ++i) {
        dq_lower_seed(i) = c_lower(i);
        dq_upper_seed(i) = c_upper(i);
      }
      if (!has_rowwise_interval_feasibility(C, c_lower, c_upper, dq_lower_seed,
                                            dq_upper_seed,
                                            constraint_tolerance_)) {
        const double pre_relax_scale =
            std::max(1.0, max_softening_factors.maxCoeff());
        apply_constraint_softening_in_place(c_lower, c_upper,
                                            max_softening_factors,
                                            pre_relax_scale);
      }
    }

    sanitize_solver_inputs(goals, jacobians, C, c_lower, c_upper);

    VelocitySolverConfig config;
    config.epsilon = constraint_tolerance_;
    config.precision_threshold = tight_tolerance_;
    config.iteration_limit = max_iterations_;
    config.magnitude_limit = norm_threshold_;
    config.stall_detection_count = max_zero_scale_iterations_;
    if (has_soft_rows) {
      config.stall_detection_count = std::max(5, max_zero_scale_iterations_);
    }
    config.regularization_config.epsilon = solver_tolerance_;
    config.regularization_config.regularization_factor = damping_;

    // Soft joint-space metric (contribution knob), same change of variables as
    // solve_velocity: solve in u-space on scaled copies (J D, C D), un-scale dq.
    const bool metric_active_ps =
        joint_metric_col_scale_.size() == robot_->nv();
    std::vector<Eigen::MatrixXd> metric_jacobians_ps;
    Eigen::MatrixXd metric_C_ps;
    const std::vector<Eigen::MatrixXd> *solve_jacobians_ps = &jacobians;
    const Eigen::MatrixXd *solve_C_ps = &C;
    if (metric_active_ps) {
      const auto D = joint_metric_col_scale_.asDiagonal();
      metric_jacobians_ps.reserve(jacobians.size());
      for (const auto &J : jacobians) metric_jacobians_ps.push_back(J * D);
      metric_C_ps = C * D;
      solve_jacobians_ps = &metric_jacobians_ps;
      solve_C_ps = &metric_C_ps;
    }
    auto vel_result = solveHierarchicalLinearSystemEigen(
        goals, {}, *solve_jacobians_ps, *solve_C_ps, c_lower, c_upper, config,
        objective_configs, nullptr,
        detail::HierarchicalLinearSolverExecutionOptions{
            detail::HierarchicalLinearSolverPolicy::kLegacyVelocity, 0.0, false,
            nullptr, false});
    if (metric_active_ps &&
        static_cast<int>(vel_result.solution.size()) == robot_->nv()) {
      for (int j = 0; j < robot_->nv(); ++j)
        vel_result.solution[j] *= joint_metric_col_scale_(j);
    }

    if (stall_config_.enabled) {
      double primary_goal_norm =
          goals.empty() ? 0.0 : goals[0].norm();
      auto classified = classify_velocity_outcome(
          vel_result.status, vel_result.status_message,
          vel_result.task_scales, primary_goal_norm,
          vel_result.task_modes_effective,
          vel_result.task_used_fallback);

      VelocitySolverResult vsr;
      vsr.status = classified.status;
      vsr.status_message = classified.status_message;
      vsr.joint_velocities = Eigen::Map<const Eigen::VectorXd>(
          vel_result.solution.data(),
          static_cast<Eigen::Index>(vel_result.solution.size()));
      if (c_lower.size() >= robot_->nv()) {
        constexpr double kSaturationTol = 0.01;
        for (int i = 0; i < robot_->nv(); ++i) {
          double lower = c_lower[i];
          double upper = c_upper[i];
          if (static_cast<int>(c_lower.size()) >= 2 * robot_->nv()) {
            lower = std::max(lower, c_lower[robot_->nv() + i]);
            upper = std::min(upper, c_upper[robot_->nv() + i]);
          }
          const double joint_vel = vsr.joint_velocities[i];
          if (joint_vel <= lower + kSaturationTol ||
              joint_vel >= upper - kSaturationTol) {
            vsr.saturated_joints.push_back(i);
          }
        }
      }
      stall_handler_update(vsr);
    }

    if (vel_result.status != SolverStatus::kSuccess &&
        !(stall_config_.enabled &&
          vel_result.status == SolverStatus::kInfeasible)) {
      result.status = vel_result.status;
      result.status_message = vel_result.status_message;
      if (position_ik_debug_) {
        std::cout << "[embodiK][IKDebug] velocity solver failure at iter "
                  << iter << " status=" << static_cast<int>(vel_result.status)
                  << std::endl;
      }
      break;
    }

    Eigen::VectorXd dq = Eigen::Map<const Eigen::VectorXd>(
        vel_result.solution.data(), vel_result.solution.size());
    if (use_contact_projection) {
      dq = contact_P_c * dq;
    }
    if (!use_contact_projection) {
      clamp_joint_velocity_solution_in_place(dq, c_lower, c_upper,
                                             /*include_position_rows=*/false,
                                             robot_->nv());
    }
    if (use_position_limits_ && dq.size() == robot_->nv()) {
      auto [q_min, q_max] = robot_->get_joint_limits();
      if (elastic_band_config_.enabled &&
          elastic_band_state_.delta.size() == robot_->nv()) {
        expand_scalar_joint_limits_for_velocity_delta(
            q_min, q_max, elastic_band_state_.delta, velocity_to_config_index,
            robot_->nv());
      }
      clamp_joint_velocity_to_position_limits_for_integration(
          dq, q_current, q_min, q_max, velocity_to_config_index, options.dt,
          robot_->nv(), options.excluded_joint_indices, tasks_);
    }
    Eigen::VectorXd q_pre_step = q_current;
    q_current =
        pinocchio::integrate(robot_->model(), q_current, options.dt * dq);
    if (use_position_limits_) {
      auto [q_min_true, q_max_true] = robot_->get_joint_limits();
      project_scalar_configuration_to_true_joint_limits(
          q_current, q_min_true, q_max_true, velocity_to_config_index,
          robot_->nv());
    }
    robot_->update_configuration(q_current);

    // Skip expensive post-step checks when integration produced no motion.
    const bool step_moved =
        (q_current - q_pre_step).squaredNorm() > kCollisionEscapeNormEps;
    // Post-solve collision rejection (same logic as solve_position_step).
    if (step_moved && collision_constraint_.has_value() &&
        collision_constraint_->enabled) {
      const auto pre_dist_debug =
          evaluate_post_step_collision_distance_mutating(q_pre_step);
      const auto pre_recovery_margins =
          evaluate_post_step_collision_recovery_margins(q_pre_step);
      const auto post_dist_debug =
          evaluate_post_step_collision_distance_mutating(q_current);
      const auto post_recovery_margins =
          evaluate_post_step_collision_recovery_margins(q_current);
      const double violation_threshold = position_step_collision_global_threshold(
          pre_recovery_margins, post_recovery_margins,
          collision_constraint_->min_distance);
      const double pre_dist =
          (pre_dist_debug.has_value() && std::isfinite(*pre_dist_debug))
              ? *pre_dist_debug
              : std::numeric_limits<double>::infinity();
      const double post_dist =
          (post_dist_debug.has_value() && std::isfinite(*post_dist_debug))
              ? *post_dist_debug
              : std::numeric_limits<double>::infinity();
      const bool seed_was_safe = pre_dist >= violation_threshold;
      const bool deepened =
          pre_dist < violation_threshold &&
          post_dist < pre_dist - kCollisionPenetrationWorsenTolerance;
      const bool hard_jump =
          std::isfinite(pre_dist) &&
          post_dist < kCollisionHardPenetrationRejectDistance &&
          post_dist < pre_dist - kCollisionHardWorsenTolerance;
      const bool recovery_floor_unacceptable =
          !collision_recovery_margins_acceptable(
              pre_recovery_margins, post_recovery_margins, 0.0);
      const bool recovery_floor_seed_was_safe =
          collision_recovery_margins_are_safe(pre_recovery_margins, 0.0);
      if ((post_dist < violation_threshold && (seed_was_safe || deepened)) ||
          hard_jump ||
          recovery_floor_unacceptable) {
        q_current = q_pre_step;
        robot_->update_configuration(q_current);
        result.collision_rejection_count++;
        if (seed_was_safe || recovery_floor_seed_was_safe) {
          collision_violated_flag_mt = true;
          break;
        }
      }
    }

    iter++;
  }

  result.q_solution = q_current;
  result.achieved_pose = robot_->get_frame_pose(frame_name);

  frame_task->update(*robot_);
  Eigen::VectorXd final_error = frame_task->getError();
  result.position_error = final_error.head(3).norm();
  result.orientation_error = final_error.tail(3).norm();
  result.iterations_used = iter;
  result.position_error_trace = std::move(position_trace);
  result.orientation_error_trace = std::move(orientation_trace);

  const bool within_tolerance =
      (result.position_error <= options.position_tolerance) &&
      (result.orientation_error <= options.orientation_tolerance);
  const bool max_iterations_reached =
      (!converged) && (iter >= options.max_iterations);
  const auto classified_position = classify_position_outcome(
      result.status, result.status_message, converged || within_tolerance,
      stagnation_abort, options.classify_stagnation_as_no_progress,
      max_iterations_reached, result.position_error,
      result.orientation_error);
  result.status = classified_position.status;
  result.status_message = classified_position.status_message;
  if (collision_violated_flag_mt) {
    result.status = SolverStatus::kCollisionViolated;
    result.status_message =
        "solve_position: no step could maintain collision min_distance; "
        "q_solution is the last safe configuration";
  }

  if (position_ik_debug_) {
    std::cout << "[embodiK][IKDebug] solve_position finished with status="
              << static_cast<int>(result.status) << " iterations=" << iter
              << " final_pos_err=" << result.position_error
              << " final_ori_err=" << result.orientation_error << std::endl;
  }

  if (auto_stall) {
    disable_stall_handler();
  }

  return result;
}

void KinematicsSolver::record_position_step_trace(const PositionIKResult &result) {
  if (!problem_tracing_enabled_) return;
  last_problem_trace_.position_result_q = result.q_solution;
  last_problem_trace_.position_status = result.status;
  last_problem_trace_.position_status_message = result.status_message;
  last_problem_trace_.position_hold_active = result.position_step_hold_active;
}

PositionIKResult KinematicsSolver::solve_position_step_entry(
    const Eigen::VectorXd &current_q, const Eigen::Matrix4d &target_pose,
    const std::string &frame_task_name, const PositionStepOptions &options) {
  const auto started = std::chrono::steady_clock::now();
  const auto finish = [&started](PositionIKResult value) {
    value.computation_time_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    return value;
  };
  if (problem_tracing_enabled_ && position_step_call_depth_ == 0)
    last_problem_trace_ = {};
  if (!linear_position_execution_supported()) {
    PositionIKResult unsupported;
    unsupported.status = SolverStatus::kInvalidInput;
    unsupported.status_message = "linear position constraints do not certify acceleration or contact execution";
    unsupported.q_solution = current_q;
    unsupported.joint_velocities = Eigen::VectorXd::Zero(robot_->nv());
    record_position_step_trace(unsupported);
    return finish(std::move(unsupported));
  }
  if (has_collision_trajectory_floor_anchor()) {
    PositionIKResult admission;
    admission.q_solution = current_q;
    if (!check_collision_trajectory_step(current_q, admission)) {
      record_position_step_trace(admission);
      return finish(std::move(admission));
    }
  }
  PositionIKResult result = solve_position_step_impl(
      current_q, target_pose, frame_task_name, options);
  if (result.q_solution.size() != 0)
    check_collision_trajectory_step(current_q, result);
  if (result.q_solution.size() != 0 &&
      !linear_position_step_acceptable(current_q, result.q_solution)) {
    result.q_solution = current_q;
    result.status = SolverStatus::kInfeasible;
    result.status_message = "position command violated its coupled position rows";
    reset_position_step_continuity_state();
    result.position_step_hold_active = true;
    result.stall_escape_count = 0;
    sync_position_result_applied_velocity(result, robot_->model(), current_q,
                                          options.dt > 0.0 ? options.dt : dt_);
    previous_dq_ = result.joint_velocities;
    robot_->update_configuration(current_q);
  }
  record_position_step_trace(result);
  return finish(std::move(result));
}

PositionIKResult KinematicsSolver::solve_position_step_entry(
    const Eigen::VectorXd &current_q, const std::vector<TaskTarget> &targets,
    const PositionStepOptions &options) {
  const auto started = std::chrono::steady_clock::now();
  const auto finish = [&started](PositionIKResult value) {
    value.computation_time_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    return value;
  };
  if (problem_tracing_enabled_ && position_step_call_depth_ == 0)
    last_problem_trace_ = {};
  if (!linear_position_execution_supported()) {
    PositionIKResult unsupported;
    unsupported.status = SolverStatus::kInvalidInput;
    unsupported.status_message = "linear position constraints do not certify acceleration or contact execution";
    unsupported.q_solution = current_q;
    unsupported.joint_velocities = Eigen::VectorXd::Zero(robot_->nv());
    record_position_step_trace(unsupported);
    return finish(std::move(unsupported));
  }
  if (has_collision_trajectory_floor_anchor()) {
    PositionIKResult admission;
    admission.q_solution = current_q;
    if (!check_collision_trajectory_step(current_q, admission)) {
      record_position_step_trace(admission);
      return finish(std::move(admission));
    }
  }
  PositionIKResult result = solve_position_step_impl(current_q, targets, options);
  if (result.q_solution.size() != 0)
    check_collision_trajectory_step(current_q, result);
  if (result.q_solution.size() != 0 &&
      !linear_position_step_acceptable(current_q, result.q_solution)) {
    result.q_solution = current_q;
    result.status = SolverStatus::kInfeasible;
    result.status_message = "position command violated its coupled position rows";
    reset_position_step_continuity_state();
    result.position_step_hold_active = true;
    result.stall_escape_count = 0;
    sync_position_result_applied_velocity(result, robot_->model(), current_q,
                                          options.dt > 0.0 ? options.dt : dt_);
    previous_dq_ = result.joint_velocities;
    robot_->update_configuration(current_q);
  }
  record_position_step_trace(result);
  return finish(std::move(result));
}

PositionIKResult KinematicsSolver::solve_position_step_impl(
    const Eigen::VectorXd &current_q, const Eigen::Matrix4d &target_pose,
    const std::string &frame_task_name,
    const PositionStepOptions &options) {

  PositionIKResult result;
  PositionStepHardConstraints hard_constraints;
  ScopedPositionStepCapture capture_hard_constraints(
      position_step_hard_constraints_, &hard_constraints);
  const double step_dt = (options.dt > 0.0) ? options.dt : dt_;
  const Eigen::VectorXd previous_applied_velocity = previous_dq_;

  if (current_q.size() != robot_->nq()) {
    result.status = SolverStatus::kInvalidInput;
    result.status_message =
        "current_q size does not match robot nq in solve_position_step";
    return result;
  }

  if (options.current_joint_velocity.size() != 0 &&
      options.current_joint_velocity.size() != robot_->nv()) {
    result.status = SolverStatus::kInvalidInput;
    result.status_message =
        "PositionStepOptions.current_joint_velocity size does not match robot nv";
    result.q_solution = current_q;
    result.joint_velocities = Eigen::VectorXd::Zero(robot_->nv());
    result.solution.assign(static_cast<std::size_t>(robot_->nv()), 0.0);
    return result;
  }
  if (options.current_joint_velocity.size() != 0 &&
      !options.current_joint_velocity.allFinite()) {
    result.status = SolverStatus::kNonFiniteInput;
    result.status_message =
        "PositionStepOptions.current_joint_velocity contains non-finite values";
    result.q_solution = current_q;
    result.joint_velocities = Eigen::VectorXd::Zero(robot_->nv());
    result.solution.assign(static_cast<std::size_t>(robot_->nv()), 0.0);
    return result;
  }
  if (velocity_zmp_constraint_.has_value() &&
      velocity_zmp_constraint_->enabled &&
      options.current_joint_velocity.size() == 0) {
    result.status = SolverStatus::kInvalidInput;
    result.status_message =
        "velocity-ZMP constraint requires "
        "PositionStepOptions.current_joint_velocity";
    result.q_solution = current_q;
    result.joint_velocities = Eigen::VectorXd::Zero(robot_->nv());
    result.solution.assign(static_cast<std::size_t>(robot_->nv()), 0.0);
    return result;
  }
  std::optional<Eigen::VectorXd> previous_position_step_current_dq =
      position_step_explicit_current_dq_;
  position_step_explicit_current_dq_ =
      options.current_joint_velocity.size() == robot_->nv()
          ? std::optional<Eigen::VectorXd>(options.current_joint_velocity)
          : std::nullopt;
  struct RestorePositionStepCurrentVelocity {
    std::optional<Eigen::VectorXd> *slot;
    std::optional<Eigen::VectorXd> previous;
    ~RestorePositionStepCurrentVelocity() {
      if (slot != nullptr) {
        *slot = std::move(previous);
      }
    }
  } restore_position_step_current_velocity{
      &position_step_explicit_current_dq_,
      std::move(previous_position_step_current_dq)};
  (void)restore_position_step_current_velocity;

  {
    std::string opt_err;
    if (!validate_position_step_joint_index_options(
            options, static_cast<int>(robot_->nv()), &opt_err)) {
      result.status = SolverStatus::kInvalidInput;
      result.status_message = std::move(opt_err);
      return result;
    }
  }

  const bool outermost_position_step_call = position_step_call_depth_ == 0;
  if (outermost_position_step_call) {
    last_post_step_collision_exact_distance_queries_ = 0;
    last_post_step_collision_motion_bound_culled_pairs_ = 0;
  }
  const bool owns_position_step_continuity =
      outermost_position_step_call ||
      (suppress_preferred_lock_step_retry_ &&
       position_step_call_depth_ == 1) ||
      (suppress_min_error_step_retry_ && position_step_call_depth_ <= 2);
  ScopedPositionStepCallDepth position_step_depth(position_step_call_depth_);
  std::optional<pinocchio::SE3> continuity_reference_pose;
  if (!options.continuity_reference_frame.empty()) {
    if (!robot_->has_frame(options.continuity_reference_frame)) {
      result.status = SolverStatus::kInvalidInput;
      result.status_message =
          "continuity_reference_frame not found in robot model";
      return result;
    }
    robot_->update_configuration(current_q);
    continuity_reference_pose =
        robot_->get_frame_pose(options.continuity_reference_frame);
  }
  if (outermost_position_step_call) {
    const bool had_previous_target_signature =
        last_position_step_target_signature_.has_value();
    PositionStepTargetSignature signature;
    signature.command_revision = options.continuity_command_revision;
    const std::unordered_set<std::string> explicit_target_task_names = {
        frame_task_name};
    signature.task_names.push_back(frame_task_name);
    signature.target_poses.push_back(target_pose);
    if (continuity_reference_pose.has_value()) {
      signature.reference_target_poses.push_back(
          canonicalize_position_step_signature_pose(
              frame_task_name, target_pose, continuity_reference_pose));
    }
    signature.gains = {options.position_gain, options.orientation_gain};
    signature.task_names.push_back("#continuity:" +
                                   options.continuity_reference_frame);
    signature.task_names.push_back("#torso:" +
                                   options.torso_constraint.frame_name);
    for (const auto &task : tasks_) {
      if (!task) {
        continue;
      }
      signature.task_names.push_back("#policy:" + task->getName());
      append_task_policy_signature(
          signature.gains, *task,
          explicit_target_task_names.find(task->getName()) ==
              explicit_target_task_names.end());
    }
    append_position_step_option_signature(signature.gains, options);
    update_position_step_target_motion_blocks(signature);
    position_step_target_geometry_moved_ =
        position_step_target_geometry_changed(signature);
    position_step_target_motion_observed_ =
        position_step_target_motion_observed_ ||
        (had_previous_target_signature &&
         position_step_target_geometry_moved_);
    if (update_position_step_target_signature(std::move(signature))) {
      capture_position_step_collision_command_floor(current_q);
    }
  }

  if (!options.preferred_locked_joint_indices.empty() &&
      !suppress_preferred_lock_step_retry_) {
    return solve_position_step_with_preferred_lock(
        current_q, target_pose, frame_task_name, options);
  }

  std::optional<TorsoPoseConstraintOptions> step_torso_constraint = std::nullopt;
  const auto &torso_opts = options.torso_constraint;
  const bool torso_enabled = torso_opts.enabled;
  const bool torso_has_pose_bounds = torso_opts.pose_lower_bounds.has_value() ||
                                     torso_opts.pose_upper_bounds.has_value();
  if (torso_enabled) {
    if (torso_opts.frame_name.empty()) {
      result.status = SolverStatus::kInvalidInput;
      result.status_message =
          "torso_constraint.frame_name must be set when torso constraint is enabled";
      return result;
    }
    if (!robot_->has_frame(torso_opts.frame_name)) {
      result.status = SolverStatus::kInvalidInput;
      result.status_message =
          "torso_constraint.frame_name not found in robot model";
      return result;
    }
    if (torso_has_pose_bounds !=
        (torso_opts.pose_lower_bounds.has_value() &&
         torso_opts.pose_upper_bounds.has_value())) {
      result.status = SolverStatus::kInvalidInput;
      result.status_message =
          "torso_constraint pose bounds require both lower and upper vectors";
      return result;
    }
    if (torso_has_pose_bounds) {
      if (torso_opts.pose_bounds_reference_pose.has_value()) {
        const Eigen::Matrix4d &M = torso_opts.pose_bounds_reference_pose.value();
        if (M.rows() != 4 || M.cols() != 4) {
          result.status = SolverStatus::kInvalidInput;
          result.status_message =
              "torso_constraint.pose_bounds_reference_pose must be 4x4";
          return result;
        }
        for (int r = 0; r < 4; ++r) {
          for (int c = 0; c < 4; ++c) {
            if (!std::isfinite(M(r, c))) {
              result.status = SolverStatus::kInvalidInput;
              result.status_message =
                  "torso_constraint.pose_bounds_reference_pose contains non-finite values";
              return result;
            }
          }
        }
      }
      if (torso_opts.pose_lower_bounds->size() != 6 ||
          torso_opts.pose_upper_bounds->size() != 6 ||
          torso_opts.pose_axis_mask.size() != 6 ||
          torso_opts.velocity_limits.size() != 6 ||
          torso_opts.acceleration_limits.size() != 6) {
        result.status = SolverStatus::kInvalidInput;
        result.status_message =
            "torso_constraint bounds, mask, velocity_limits, and acceleration_limits must all be size 6";
        return result;
      }
      for (int i = 0; i < 6; ++i) {
        if (torso_opts.pose_lower_bounds->coeff(i) >
            torso_opts.pose_upper_bounds->coeff(i)) {
          result.status = SolverStatus::kInvalidInput;
          result.status_message =
              "torso_constraint lower bound exceeds upper bound";
          return result;
        }
        if (torso_opts.pose_axis_mask.coeff(i) > 0.5 &&
            (torso_opts.velocity_limits.coeff(i) <= 0.0 ||
             torso_opts.acceleration_limits.coeff(i) <= 0.0)) {
          result.status = SolverStatus::kInvalidInput;
          result.status_message =
              "torso_constraint velocity/acceleration limits must be positive on constrained axes";
          return result;
        }
      }
      if (!std::isfinite(torso_opts.pose_bound_softening_fraction) ||
          torso_opts.pose_bound_softening_fraction < 0.0 ||
          torso_opts.pose_bound_softening_fraction > 1.0) {
        result.status = SolverStatus::kInvalidInput;
        result.status_message =
            "torso_constraint.pose_bound_softening_fraction must be in [0, 1]";
        return result;
      }
      if (!std::isfinite(torso_opts.velocity_box_headroom.fraction) ||
          torso_opts.velocity_box_headroom.fraction < 0.0 ||
          torso_opts.velocity_box_headroom.fraction > 1.0) {
        result.status = SolverStatus::kInvalidInput;
        result.status_message =
            "torso_constraint.velocity_box_headroom.fraction must be in [0, 1]";
        return result;
      }
      if (!std::isfinite(torso_opts.velocity_box_headroom.activation_margin) ||
          torso_opts.velocity_box_headroom.activation_margin < 0.0) {
        result.status = SolverStatus::kInvalidInput;
        result.status_message =
            "torso_constraint.velocity_box_headroom.activation_margin must be >= 0";
        return result;
      }

      TorsoPoseConstraintOptions normalized = torso_opts;
      if (!normalized.pose_bounds_reference_pose.has_value()) {
        const pinocchio::SE3 ref_pose = robot_->get_frame_pose(normalized.frame_name);
        Eigen::Matrix4d ref = Eigen::Matrix4d::Identity();
        ref.block<3, 3>(0, 0) = ref_pose.rotation();
        ref.block<3, 1>(0, 3) = ref_pose.translation();
        normalized.pose_bounds_reference_pose = ref;
      }
      step_torso_constraint = std::move(normalized);
    }
  }

  auto it = task_map_.find(frame_task_name);
  if (it == task_map_.end() || !it->second) {
    result.status = SolverStatus::kInvalidInput;
    result.status_message = "no task named '" + frame_task_name +
                            "' registered on this solver";
    return result;
  }
  auto frame_task = std::dynamic_pointer_cast<FrameTask>(it->second);
  if (!frame_task) {
    result.status = SolverStatus::kInvalidInput;
    result.status_message = "task '" + frame_task_name +
                            "' is not a FrameTask";
    return result;
  }

  frame_task->setTargetPose(target_pose.block<3, 1>(0, 3),
                            target_pose.block<3, 3>(0, 0));
  if (!suppress_min_error_step_retry_) {
    apply_position_step_primary_task_options(options, frame_task.get());
  }

  // Enable stall handler if requested. enable_stall_handler is idempotent:
  // repeated calls preserve accumulated stall counters so detection works
  // across successive single-step solve_position_step calls.
  if (options.stall_recovery) {
    // While the handler has relaxed the live margin, that value is its own
    // state, not the user's nominal: re-registering it as nominal would make
    // the relaxation permanent (the handler would restore to the relaxed
    // value and stall_handler_is_relaxed() would read false).
    if (!stall_config_.enabled || !stall_handler_is_relaxed()) {
      const double nominal = get_collision_min_distance() > 0.0
                                 ? get_collision_min_distance()
                                 : 0.0;
      enable_stall_handler(nominal);
    }
  }

  if (options.elastic_band && !elastic_band_config_.enabled) {
    robot_->update_configuration(current_q);
    enable_elastic_band(0.05);
    configure_elastic_band(/*delta_max=*/0.05, /*expand_rate=*/0.01,
                           /*decay_rate=*/0.2, /*stall_threshold=*/3,
                           /*expand_only_saturated=*/true);
  }

  Eigen::VectorXd q = current_q;
  const Eigen::VectorXd q_reference = current_q;
  std::optional<PositionStepSeedCorridor> seed_corridor;
  if (options.limit_change_from_seed && position_step_seed_corridor_ == nullptr) {
    seed_corridor = make_position_step_seed_corridor(q_reference, step_dt);
  }
  ScopedPositionStepCapture<const PositionStepSeedCorridor> scoped_seed_corridor(
      position_step_seed_corridor_,
      seed_corridor ? &*seed_corridor : position_step_seed_corridor_);
  robot_->update_configuration(q);
  const auto &velocity_to_config_index = velocity_to_config_index_cache();
  const Eigen::VectorXd vel_limits = robot_->get_velocity_limits();

  const std::vector<int> step_locked_indices =
      build_step_locked_indices(options);
  // Keep the frozen set visible to collision computations that run after the
  // inner solve_velocity() clears pending_velocity_lock_indices_ (stall escape,
  // post-step validation), so the collision debug list and QP slots agree on
  // which pairs are controllable. Cleared on every exit path.
  position_step_locked_indices_ = step_locked_indices;
  struct ClearPositionStepLocks {
    KinematicsSolver *solver;
    ~ClearPositionStepLocks() {
      if (solver != nullptr) {
        solver->position_step_locked_indices_.clear();
      }
    }
  } clear_position_step_locks{this};
  (void)clear_position_step_locks;

  const bool normalized_progress_enabled =
      runtime_config_.normalized_pose_recovery_enabled && !acceleration_limits_enabled_ &&
      !has_contact_frames() && !has_active_velocity_centroidal_hard_constraints() &&
      robot_->nq() == robot_->nv() && frame_task->getType() == TaskType::FRAME_POSE &&
      frame_task->getAllowMinErrorFallback();
  std::optional<PositionStepMutableStateSnapshot> normalized_good_state;
  std::optional<VelocitySolverResult> normalized_good_result;
  if (normalized_progress_enabled) normalized_good_state = capture_position_step_mutable_state();
  VelocitySolverResult last_vel_result;
  bool have_vel_result = false;
  Eigen::VectorXd first_tick_velocity;
  const int steps = std::max(1, options.max_steps);
  int steps_used = 0;
  std::optional<VelocitySolverResult> rejected_seed_primary;
  Eigen::VectorXd vel(6);
  double prev_combined_error = std::numeric_limits<double>::infinity();
  double initial_combined_error = std::numeric_limits<double>::quiet_NaN();
  double initial_commanded_error = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> initial_target_block_merits;
  int no_progress_count = 0;
  bool no_progress_exit = false;
  bool collision_violated_flag = false;
  bool recovery_inside_collision_margin = false;
  bool configuration_step_limited = false;
  bool outer_acceleration_limit_applied = false;
  bool outer_com_constraints_failed = false;

  for (int step = 0; step < steps; ++step) {
    frame_task->update(*robot_);
    const Eigen::VectorXd &error = frame_task->getError();
    double combined_error = 0.0;
    if (error.size() == 3) {
      combined_error = error.head<3>().norm();
      const bool is_orientation_only =
          frame_task->getType() == TaskType::FRAME_ORIENTATION;
      Eigen::VectorXd v3 = (is_orientation_only ? options.orientation_gain
                                                : options.position_gain) *
                           error.head<3>();
      if (is_orientation_only) {
        if (options.max_angular_speed > 0.0) {
          const double n = v3.norm();
          if (n > options.max_angular_speed) {
            v3 *= options.max_angular_speed / n;
          }
        }
      } else {
        if (options.max_linear_speed > 0.0) {
          const double n = v3.norm();
          if (n > options.max_linear_speed) {
            v3 *= options.max_linear_speed / n;
          }
        }
      }
      frame_task->setPositionStepTargetVelocity(v3);
    } else if (error.size() >= 6) {
      combined_error = error.head<3>().norm() + error.tail<3>().norm();
      vel.head<3>() = options.position_gain * error.head<3>();
      vel.tail<3>() = options.orientation_gain * error.tail<3>();
      clamp_spatial_velocity_components(vel, options.max_linear_speed,
                                        options.max_angular_speed);
      frame_task->setPositionStepTargetVelocity(vel);
    } else {
      result.status = SolverStatus::kInvalidInput;
      result.status_message =
          "frame task has invalid pose error dimension for solve_position_step";
      break;
    }
    if (step == 0) {
      initial_combined_error = combined_error;
      initial_commanded_error = commanded_frame_merit(
          error, frame_task->getType(), options.position_gain,
          options.orientation_gain);
      const auto block_merits = commanded_frame_block_merits(
          error, frame_task->getType(), options.position_gain,
          options.orientation_gain);
      initial_target_block_merits.assign(block_merits.begin(),
                                         block_merits.end());
    }
    if (step > 0 && options.no_progress_max_steps > 0 && have_vel_result) {
      const bool low_error_change =
          std::abs(prev_combined_error - combined_error) <=
          options.no_progress_error_tolerance;
      const bool low_velocity =
          last_vel_result.joint_velocities.size() == robot_->nv() &&
          last_vel_result.joint_velocities.norm() <=
              options.no_progress_dq_norm_tolerance;
      if (low_error_change && low_velocity) {
        ++no_progress_count;
        if (no_progress_count >= options.no_progress_max_steps) {
          no_progress_exit = true;
          break;
        }
      } else {
        no_progress_count = 0;
      }
    }
    prev_combined_error = combined_error;

    double step_dt_eff = compute_adaptive_position_step_dt(
        options, step_dt, error.head<3>().norm(),
        collision_constraint_.has_value() && collision_constraint_->enabled,
        last_constraint_min_recovery_margin_);
    std::optional<PositionStepMutableStateSnapshot> adaptive_seed_snapshot;
    if (position_step_seed_corridor_ != nullptr && step_dt_eff > step_dt) {
      adaptive_seed_snapshot = capture_position_step_mutable_state();
    }
    pending_velocity_lock_indices_ = step_locked_indices;
    pending_step_torso_constraint_ = step_torso_constraint;
    pending_step_validation_dt_ = step_dt_eff;
    pending_reuse_current_kinematics_ = true;
    const bool apply_setpoint_acceleration_limits =
        acceleration_limits_enabled_ && !position_step_target_geometry_moved_ &&
        step == 0;
    pending_position_step_acceleration_limits_ =
        apply_setpoint_acceleration_limits;
    VelocitySolverResult vel_out = solve_velocity(q, true);
    vel_out = retry_auto_task_layout_as_split_if_needed(
        q, std::move(vel_out), step_locked_indices, step_torso_constraint,
        step_dt_eff, {}, apply_setpoint_acceleration_limits);
    if (adaptive_seed_snapshot && vel_out.status == SolverStatus::kInfeasible) {
      restore_position_step_mutable_state(*adaptive_seed_snapshot);
      position_step_locked_indices_ = step_locked_indices;
      step_dt_eff = step_dt;
      pending_velocity_lock_indices_ = step_locked_indices;
      pending_step_torso_constraint_ = step_torso_constraint;
      pending_step_validation_dt_ = step_dt_eff;
      pending_position_step_acceleration_limits_ = apply_setpoint_acceleration_limits;
      vel_out = solve_velocity(q, true);
      vel_out = retry_auto_task_layout_as_split_if_needed(
          q, std::move(vel_out), step_locked_indices, step_torso_constraint,
          step_dt_eff, {}, apply_setpoint_acceleration_limits);
    }
    have_vel_result = true;
    last_vel_result = std::move(vel_out);
    ++steps_used;

    if (last_vel_result.status != SolverStatus::kSuccess &&
        last_vel_result.status != SolverStatus::kInfeasible &&
        last_vel_result.status != SolverStatus::kNumericalError) {
      break;
    }
    if (position_step_seed_corridor_ != nullptr &&
        failed_strict_primary_scale(last_vel_result)) {
      // A failed lower objective is not an executable strict-primary image.
      // Retain any earlier accepted step and the failed solve's metadata.
      rejected_seed_primary = last_vel_result;
      break;
    }

    Eigen::VectorXd diagnostic_solver_velocity;
    if (options.record_velocity_candidates) {
      diagnostic_solver_velocity = last_vel_result.joint_velocities;
    }
    Eigen::VectorXd q_pre_step = q;
    double accepted_step_dt = step_dt_eff;
    bool step_collision_rejected = false;
    const bool adaptive_step_large = (step_dt_eff > step_dt * 1.01);
    Eigen::VectorXd collision_trial_raw;
    const auto integrate_single_candidate = [&](VelocitySolverResult &trial) {
      if (options.record_velocity_candidates) collision_trial_raw = trial.joint_velocities;
      if (!options.integration_zero_velocity_indices.empty())
        apply_integration_velocity_mask(trial.joint_velocities, options.integration_zero_velocity_indices);
      if (use_position_limits_) {
        auto [lower, upper] = robot_->get_joint_limits();
        if (elastic_band_config_.enabled && elastic_band_state_.delta.size() == robot_->nv())
          expand_scalar_joint_limits_for_velocity_delta(lower, upper, elastic_band_state_.delta,
                                                        velocity_to_config_index, robot_->nv());
        clamp_joint_velocity_to_position_limits_for_integration(
            trial.joint_velocities, q_pre_step, lower, upper, velocity_to_config_index,
            step_dt_eff, robot_->nv(), step_locked_indices, tasks_);
      }
      Eigen::VectorXd next = pinocchio::integrate(
          robot_->model(), q_pre_step, step_dt_eff * trial.joint_velocities);
      if (use_position_limits_) {
        auto [lower, upper] = robot_->get_joint_limits();
        project_scalar_configuration_to_true_joint_limits(
            next, lower, upper, velocity_to_config_index, robot_->nv());
      }
      configuration_step_limited = clamp_configuration_delta_from_reference(
          robot_->model(), q_reference, next, options.max_configuration_step_norm) || configuration_step_limited;
      if (!linear_position_step_acceptable(q_pre_step, next)) {
        next = q_pre_step;
        trial.joint_velocities.setZero();
      }
      robot_->update_configuration(next);
      return next;
    };
    q = integrate_single_candidate(last_vel_result);
    const auto solve_collision_trial = [&]() {
      pending_velocity_lock_indices_ = step_locked_indices;
      pending_step_torso_constraint_ = step_torso_constraint;
      pending_step_validation_dt_ = step_dt_eff;
      return solve_velocity(q_pre_step, true);
    };
    if (refine_position_step_collision_candidate(q_pre_step, step_dt_eff, q, last_vel_result,
                                                solve_collision_trial, integrate_single_candidate) &&
        options.record_velocity_candidates)
      diagnostic_solver_velocity = collision_trial_raw;
    if (step == 0 && last_vel_result.joint_velocities.size() == robot_->nv() &&
        last_vel_result.joint_velocities.allFinite()) first_tick_velocity = last_vel_result.joint_velocities;
    if (options.record_velocity_candidates) {
      result.velocity_candidates.push_back(PositionStepVelocityCandidate{
          step, step_dt_eff, q_pre_step, diagnostic_solver_velocity,
          pinocchio::difference(robot_->model(), q_pre_step, q) / step_dt_eff,
          q, last_vel_result.task_scales});
    }

    // Skip expensive post-step checks when integration produced no motion.
    const bool step_moved =
        (q - q_pre_step).squaredNorm() > kCollisionEscapeNormEps;

    // Adaptive steps need all active pairs reconsidered at q_eval. The recovery
    // evaluator already performs that broadphase expansion and leaves a scalar
    // distance result behind, so reuse it instead of issuing a second scan.
    auto eval_broadphase_expanded = [&](const Eigen::VectorXd &q_eval)
        -> std::optional<double> {
      evaluate_post_step_collision_recovery_margins(q_eval);
      return evaluate_post_step_collision_distance_from_current_results();
    };

    // Post-solve collision rejection (same logic as multi-target overload).
    if (step_moved && collision_constraint_.has_value() &&
        collision_constraint_->enabled) {
      const auto pre_dist_debug =
          evaluate_post_step_collision_distance_mutating(q_pre_step);
      const auto pre_recovery_margins =
          evaluate_post_step_collision_recovery_margins(q_pre_step);
      std::optional<double> post_dist_debug =
          adaptive_step_large
          ? eval_broadphase_expanded(q)
          : evaluate_post_step_collision_distance_mutating(q);
      const auto post_recovery_margins =
          evaluate_post_step_collision_recovery_margins(q);
      const double pre_dist =
          (pre_dist_debug.has_value() && std::isfinite(*pre_dist_debug))
              ? *pre_dist_debug
              : std::numeric_limits<double>::infinity();
      const double post_dist =
          (post_dist_debug.has_value() && std::isfinite(*post_dist_debug))
              ? *post_dist_debug
              : std::numeric_limits<double>::infinity();
      const double violation_threshold = position_step_collision_global_threshold(
          pre_recovery_margins, post_recovery_margins,
          collision_constraint_->min_distance);
      const bool recovery_floor_unacceptable =
          !collision_recovery_margins_acceptable(
              pre_recovery_margins, post_recovery_margins, 0.0);
      const bool recovery_floor_seed_was_safe =
          collision_recovery_margins_are_safe(pre_recovery_margins, 0.0);
      if (options.record_collision_candidates) {
        result.collision_candidates.push_back(PositionStepCollisionCandidate{
            "collision_nominal", q_pre_step, q, pre_recovery_margins,
            post_recovery_margins, pre_dist, post_dist, violation_threshold,
            !recovery_floor_unacceptable});
      }
      if (post_dist < violation_threshold ||
          recovery_floor_unacceptable) {
        bool seed_was_safe = (pre_dist >= violation_threshold);
        bool deepened =
            (pre_dist < violation_threshold &&
             post_dist <
                 pre_dist - kCollisionPenetrationWorsenTolerance);
        const bool hard_jump =
            std::isfinite(pre_dist) &&
            post_dist < kCollisionHardPenetrationRejectDistance &&
            post_dist < pre_dist - kCollisionHardWorsenTolerance;
        const bool pure_primary_min_error =
            !last_vel_result.task_modes_effective.empty() &&
            last_vel_result.task_modes_effective[0] == TaskSolveMode::kMinError &&
            (last_vel_result.task_used_fallback.empty() ||
             !last_vel_result.task_used_fallback[0]);
        const bool step_has_velocity_locks =
            !options.excluded_joint_indices.empty() ||
            !options.integration_zero_velocity_indices.empty();
        const bool enforce_material_penetration_guard =
            !pure_primary_min_error || step_has_velocity_locks;
        const bool post_penetrating =
            post_dist < kCollisionPenetrationDistanceThreshold;
        const bool crossed_into_penetration =
            enforce_material_penetration_guard && post_penetrating &&
            (!std::isfinite(pre_dist) ||
             pre_dist >= kCollisionPenetrationDistanceThreshold);
        const bool material_penetration_worsened =
            enforce_material_penetration_guard &&
            post_penetrating && std::isfinite(pre_dist) &&
            pre_dist < kCollisionPenetrationDistanceThreshold &&
            post_dist < pre_dist - kCollisionTolerance;
        if (seed_was_safe || deepened || hard_jump ||
            crossed_into_penetration || material_penetration_worsened ||
            recovery_floor_unacceptable) {
          // Backoff threshold depends on seed state:
          //   safe seed   → must restore full safety (>= min_distance)
          //   violated seed + hard geometry jump → stop geometry penetration
          //   violated seed + deepened → must not worsen beyond tolerance
          double backoff_threshold;
          if (seed_was_safe) {
            backoff_threshold = violation_threshold;
          } else if (crossed_into_penetration) {
            backoff_threshold = kCollisionPenetrationDistanceThreshold;
          } else if (material_penetration_worsened) {
            backoff_threshold = pre_dist - kCollisionTolerance;
          } else if (hard_jump) {
            backoff_threshold = kCollisionPenetrationDistanceThreshold;
          } else {
            backoff_threshold = pre_dist - kCollisionPenetrationWorsenTolerance;
          }
          bool accepted_backoff = false;
          const Eigen::VectorXd dq_nominal =
              step_dt_eff * last_vel_result.joint_velocities;
          for (double frac : kCollisionRejectionBackoffFractions) {
            Eigen::VectorXd q_backoff = pinocchio::integrate(
                robot_->model(), q_pre_step, frac * dq_nominal);
            robot_->update_configuration(q_backoff);
            // Use same evaluation level as initial check: broadphase-expanded
            // when adaptive_step_large so newly-entered pairs are checked at
            // each backoff position without a full GJK scan.
            auto backoff_dist_debug =
                adaptive_step_large
                ? eval_broadphase_expanded(q_backoff)
                : evaluate_post_step_collision_distance_mutating(q_backoff);
            const auto backoff_recovery_margins =
                evaluate_post_step_collision_recovery_margins(q_backoff);
            const bool backoff_recovery_acceptable =
                collision_recovery_margins_acceptable(
                    pre_recovery_margins, backoff_recovery_margins, 0.0);
            if (options.record_collision_candidates) {
              result.collision_candidates.push_back(PositionStepCollisionCandidate{
                  "collision_backoff", q_pre_step, q_backoff,
                  pre_recovery_margins, backoff_recovery_margins, pre_dist,
                  backoff_dist_debug.value_or(std::numeric_limits<double>::quiet_NaN()),
                  backoff_threshold, backoff_recovery_acceptable});
            }
            if (backoff_dist_debug.has_value() &&
                std::isfinite(*backoff_dist_debug) &&
                *backoff_dist_debug >= backoff_threshold &&
                backoff_recovery_acceptable) {
              q = q_backoff;
              accepted_backoff = true;
              break;
            }
          }
          if (!accepted_backoff) {
            q = q_pre_step;
            robot_->update_configuration(q);
            step_collision_rejected = true;
            result.collision_rejection_count++;
            if (seed_was_safe || recovery_floor_seed_was_safe) {
              // Safe seed: no step could maintain min_distance → violation.
              // Signal after loop; break so we don't attempt further steps.
              collision_violated_flag = true;
              break;
            }
            // Violated seed: hold at seed, let stall handler relax min_distance.
          }
        }
      }
    }

    // Cache invalidation on stall (same as multi-target overload).
    // Only invalidate when actually near collision — in clear space the cache
    // remains valid and avoids an expensive full scan on the next step.
    const double step_dq_norm = last_vel_result.joint_velocities.norm();
    const double effective_step_dq_norm =
        step_collision_rejected ? 0.0 : step_dq_norm;
    if (effective_step_dq_norm < stall_config_.dq_stall_eps) {
      const bool near_penetration =
          !std::isfinite(last_constraint_min_distance_) ||
          last_collision_budget_exhausted_ ||
          last_constraint_min_distance_ <
              kCollisionPenetrationDistanceThreshold +
                  kPostStepSafeMargin;
      if (near_penetration) {
        collision_pair_cache_has_full_scan_ = false;
      }
    }

    // Stall escape (same logic as multi-target overload).
    // Skip the expensive escape logic entirely when we know from the
    // constraint computation that all pairs are well clear.
    const bool stall_escape_eligible =
        collision_constraint_.has_value() && collision_constraint_->enabled &&
        (effective_step_dq_norm < stall_config_.dq_stall_eps ||
         step_collision_rejected);
    const bool stall_escape_near_collision =
        stall_escape_eligible &&
        (!std::isfinite(last_constraint_min_distance_) ||
         last_collision_budget_exhausted_ ||
         last_constraint_min_distance_ <
             collision_constraint_->min_distance +
                 kPostStepSafeMargin);
    bool collision_escape_needed = false;
    if (stall_escape_near_collision) {
      const auto margins = evaluate_post_step_collision_recovery_margins(q);
      collision_escape_needed = std::any_of(
          margins.begin(), margins.end(), [](double margin) {
            return std::isfinite(margin) && margin < -1e-8;
          });
      robot_->update_configuration(q);
    }
    if (collision_escape_needed) {
      double min_dist = std::numeric_limits<double>::infinity();
      int worst_row = -1;
      for (int i = 0; i < static_cast<int>(last_collision_debug_list_.size()); ++i) {
        if (last_collision_debug_list_[i].distance < min_dist) {
          min_dist = last_collision_debug_list_[i].distance;
          worst_row = i;
        }
      }

      // For stalled steps, also allow escape when we violate configured
      // clearance (distance < min_distance) even if still non-penetrating.
      const double escape_activation_threshold =
          (step_collision_rejected
               ? kCollisionEscapeActivationDistance
               : std::max(kCollisionEscapeActivationDistance,
                          collision_constraint_->min_distance));
      bool use_jacobian_escape =
          (min_dist < escape_activation_threshold && worst_row >= 0);
      bool use_normal_escape = false;
      Eigen::Vector3d escape_normal = Eigen::Vector3d::Zero();
      std::string escape_frame_a, escape_frame_b;
      double global_min_dist = min_dist;

      if (!use_jacobian_escape) {
        // Fast path: when the constraint computation already has a reliable
        // global minimum distance, use it directly instead of the expensive
        // full-scan evaluate_collision_debug().  Only fall back to the full
        // scan when no constraint data is available or budget was exhausted.
        const bool have_reliable_constraint_dist =
            std::isfinite(last_constraint_min_distance_) &&
            !last_collision_budget_exhausted_;
        if (have_reliable_constraint_dist) {
          if (last_constraint_min_distance_ < escape_activation_threshold &&
              last_collision_debug_.has_value() &&
              std::isfinite(last_collision_debug_->distance)) {
            global_min_dist = last_collision_debug_->distance;
            Eigen::Vector3d diff = last_collision_debug_->point_b_world -
                                   last_collision_debug_->point_a_world;
            double diff_norm = diff.norm();
            if (diff_norm > kCollisionEscapeNormEps) {
              escape_normal = diff / diff_norm;
            } else {
              escape_normal = Eigen::Vector3d(0, 0, 1);
            }
            escape_frame_a = last_collision_debug_->object_a;
            escape_frame_b = last_collision_debug_->object_b;
            use_normal_escape = true;
          }
        } else {
          auto global_debug = evaluate_collision_debug(q);
          if (global_debug.has_value() && std::isfinite(global_debug->distance) &&
              global_debug->distance < escape_activation_threshold) {
            global_min_dist = global_debug->distance;
            Eigen::Vector3d diff = global_debug->point_b_world - global_debug->point_a_world;
            double diff_norm = diff.norm();
            if (diff_norm > kCollisionEscapeNormEps) {
              escape_normal = diff / diff_norm;
            } else {
              escape_normal = Eigen::Vector3d(0, 0, 1);
            }
            escape_frame_a = global_debug->object_a;
            escape_frame_b = global_debug->object_b;
            use_normal_escape = true;
          }
        }
      }

      if (use_jacobian_escape) {
        auto coll_result = compute_collision_constraint();
        if (coll_result.has_value() &&
            worst_row < coll_result->jacobian.rows()) {
          Eigen::RowVectorXd n_row = coll_result->jacobian.row(worst_row);
          double nn = n_row.squaredNorm();
          if (nn > kCollisionEscapeNormEps) {
            double escape_mag =
                std::min(kCollisionEscapeStepMax, std::abs(min_dist));
            if (step_collision_rejected) {
              escape_mag = std::max(escape_mag, kCollisionEscapeStepMinOnRejection);
            }
            const Eigen::VectorXd dq_unit =
                (1.0 / std::sqrt(nn)) * n_row.transpose();
            auto try_signed_escape = [&](double sign) -> bool {
              Eigen::VectorXd q_candidate;
              if (!make_position_step_escape_candidate(
                      q_pre_step, q, sign * escape_mag * dq_unit,
                      accepted_step_dt, q_reference, options, q_candidate)) {
                return false;
              }
              robot_->update_configuration(q_candidate);
              auto esc_dist =
                  evaluate_post_step_collision_distance_mutating(q_candidate);
              if (esc_dist.has_value() && std::isfinite(*esc_dist) &&
                  *esc_dist > min_dist) {
                q = q_candidate;
                result.stall_escape_count++;
                return true;
              }
              robot_->update_configuration(q);
              return false;
            };
            if (!try_signed_escape(+1.0)) {
              try_signed_escape(-1.0);
            }
          }
        }
      } else if (use_normal_escape) {
        const auto *collision_model =
            static_cast<const RobotModel &>(*robot_).collision_model();
        auto object_to_frame_name = [&](const std::string &obj_name) -> std::string {
          if (!collision_model) return std::string();
          for (std::size_t gi = 0; gi < collision_model->ngeoms; ++gi) {
            const auto &go = collision_model->geometryObjects[gi];
            if (go.name == obj_name) {
              return robot_->model().frames[go.parentFrame].name;
            }
          }
          return std::string();
        };
        const std::string escape_frame_a_name = object_to_frame_name(escape_frame_a);
        const std::string escape_frame_b_name = object_to_frame_name(escape_frame_b);

        auto try_frame_jacobian_escape = [&](const std::string &frame_name) -> bool {
          if (frame_name.empty() || !robot_->has_frame(frame_name)) return false;

          pinocchio::Data &data = robot_->data();
          pinocchio::computeJointJacobians(robot_->model(), data, q);
          auto frame_id = robot_->model().getFrameId(frame_name);
          Eigen::MatrixXd J(6, robot_->nv());
          J.setZero();
          pinocchio::getFrameJacobian(robot_->model(), data, frame_id,
                                      pinocchio::LOCAL_WORLD_ALIGNED, J);
          Eigen::MatrixXd J_lin = J.topRows<3>();
          Eigen::VectorXd dq_escape = J_lin.transpose() * escape_normal;
          double dq_n = dq_escape.norm();
          if (dq_n < kCollisionEscapeNormEps) return false;
          double escape_mag =
              std::min(kCollisionEscapeStepMax, std::abs(global_min_dist));
          if (step_collision_rejected) {
            escape_mag = std::max(escape_mag, kCollisionEscapeStepMinOnRejection);
          }
          dq_escape = (escape_mag / dq_n) * dq_escape;

          Eigen::VectorXd q_candidate;
          if (!make_position_step_escape_candidate(
                  q_pre_step, q, dq_escape, accepted_step_dt,
                  q_reference, options, q_candidate)) return false;
          robot_->update_configuration(q_candidate);
          auto esc_dist =
              evaluate_post_step_collision_distance_mutating(q_candidate);
          if (esc_dist.has_value() && std::isfinite(*esc_dist) &&
              *esc_dist > global_min_dist) {
            q = q_candidate;
            result.stall_escape_count++;
            return true;
          }
          robot_->update_configuration(q);
          return false;
        };

        if (!try_frame_jacobian_escape(escape_frame_b_name)) {
          try_frame_jacobian_escape(escape_frame_a_name);
        }
      }
    }

    // Limit-dominated lock breaker: if the QP reports near-zero joint motion
    // while several joints are saturated, nudge those joints slightly away
    // from hard limits to recover feasible directions.
    const bool collapsed_primary_scale =
        !last_vel_result.task_scales.empty() &&
        std::abs(last_vel_result.task_scales[0]) <= 1e-6;
    const bool plateau_status =
        last_vel_result.status == SolverStatus::kNumericalError ||
        last_vel_result.status == SolverStatus::kInfeasible ||
        collapsed_primary_scale;
    const int plateau_stall_steps =
        stall_handler_enabled() ? stall_state_.consecutive_stall_steps : 0;
    std::vector<int> desaturation_candidates = last_vel_result.saturated_joints;
    const bool saturated_zero_motion_plateau =
        combined_error > 1e-4 &&
        effective_step_dq_norm < stall_config_.dq_stall_eps &&
        !desaturation_candidates.empty() &&
        plateau_stall_steps >= kJointLimitDesaturationPlateauThreshold;
    const bool plateau_escape =
        (plateau_status || saturated_zero_motion_plateau) &&
        plateau_stall_steps >= kJointLimitDesaturationPlateauThreshold;
    auto [q_min, q_max] = robot_->get_joint_limits();
    if (plateau_escape) {
      for (int vi = 0;
           vi < static_cast<int>(velocity_to_config_index.size()); ++vi) {
        if (std::find(desaturation_candidates.begin(),
                      desaturation_candidates.end(),
                      vi) != desaturation_candidates.end()) {
          continue;
        }
        const int qi = velocity_to_config_index[vi];
        if (qi < 0 || qi >= static_cast<int>(q.size()) ||
            qi >= static_cast<int>(q_min.size()) ||
            qi >= static_cast<int>(q_max.size())) {
          continue;
        }
        const double margin_low = q[qi] - q_min[qi];
        const double margin_up = q_max[qi] - q[qi];
        if ((margin_low >= 0.0 &&
             margin_low < kJointLimitDesaturationExpandedMargin) ||
            (margin_up >= 0.0 &&
             margin_up < kJointLimitDesaturationExpandedMargin)) {
          desaturation_candidates.push_back(vi);
        }
      }
    }
    if (effective_step_dq_norm < stall_config_.dq_stall_eps &&
        (desaturation_candidates.size() >= 4 ||
         (plateau_escape && !desaturation_candidates.empty()))) {
      Eigen::VectorXd q_candidate = q;
      bool changed = false;
      const double desaturation_margin =
          plateau_escape ? kJointLimitDesaturationExpandedMargin
                         : kJointLimitDesaturationMargin;
      const double desaturation_step =
          plateau_escape ? kJointLimitDesaturationBoostStep
                         : kJointLimitDesaturationStep;
      for (int vi : desaturation_candidates) {
        if (vi < 0 || vi >= static_cast<int>(velocity_to_config_index.size())) {
          continue;
        }
        if (std::binary_search(step_locked_indices.begin(),
                               step_locked_indices.end(), vi)) {
          continue;
        }
        const int qi = velocity_to_config_index[vi];
        if (qi < 0 || qi >= static_cast<int>(q_candidate.size()) ||
            qi >= static_cast<int>(q_min.size()) ||
            qi >= static_cast<int>(q_max.size())) {
          continue;
        }
        const double margin_low = q_candidate[qi] - q_min[qi];
        const double margin_up = q_max[qi] - q_candidate[qi];
        if (margin_low >= 0.0 && margin_low < desaturation_margin) {
          q_candidate[qi] += desaturation_step;
          changed = true;
        } else if (margin_up >= 0.0 && margin_up < desaturation_margin) {
          q_candidate[qi] -= desaturation_step;
          changed = true;
        }
      }
      if (changed) {
        const Eigen::VectorXd proposed_delta =
            pinocchio::difference(robot_->model(), q, q_candidate);
        const bool hard_acceptable = make_position_step_escape_candidate(
            q_pre_step, q, proposed_delta, accepted_step_dt,
            q_reference, options, q_candidate);
        if (!hard_acceptable) {
          robot_->update_configuration(q);
        } else {
          auto curr_dist = evaluate_post_step_collision_distance_mutating(q);
          robot_->update_configuration(q_candidate);
          auto cand_dist =
              evaluate_post_step_collision_distance_mutating(q_candidate);
          const double desat_safe_threshold =
              (collision_constraint_.has_value() && collision_constraint_->enabled)
              ? collision_constraint_->min_distance
              : kCollisionPenetrationDistanceThreshold;
          if (hard_acceptable && collision_recovery_candidate_acceptable(
                  curr_dist, cand_dist, desat_safe_threshold) &&
              position_step_com_recovery_acceptable(q, q_candidate)) {
            q = q_candidate;
            result.stall_escape_count++;
            recovery_inside_collision_margin =
                recovery_inside_collision_margin ||
                (curr_dist.has_value() && std::isfinite(*curr_dist) &&
                 *curr_dist < desat_safe_threshold &&
                 cand_dist.has_value() && std::isfinite(*cand_dist) &&
                 *cand_dist < desat_safe_threshold);
          } else {
            robot_->update_configuration(q);
          }
        }
      }
    }
    if (has_active_velocity_centroidal_hard_constraints()) {
      const Eigen::VectorXd accepted_velocity =
          pinocchio::difference(robot_->model(), q_pre_step, q) /
          std::max(step_dt_eff, 1e-9);
      std::string validation_message;
      if (!validate_centroidal_velocity_candidate(
              q_pre_step, active_explicit_current_dq(), accepted_velocity,
              &validation_message)) {
        q = q_pre_step;
        robot_->update_configuration(q);
        last_vel_result.status = SolverStatus::kInfeasible;
        last_vel_result.status_message = validation_message;
        last_vel_result.joint_velocities =
            Eigen::VectorXd::Zero(robot_->nv());
        last_vel_result.solution.assign(
            static_cast<std::size_t>(robot_->nv()), 0.0);
        break;
      }
      last_vel_result.joint_velocities = accepted_velocity;
      last_vel_result.solution.assign(
          accepted_velocity.data(),
          accepted_velocity.data() + accepted_velocity.size());
      if (position_step_explicit_current_dq_.has_value()) {
        position_step_explicit_current_dq_ = accepted_velocity;
      }
    }
    if (normalized_progress_enabled) {
      auto blocks_at = [&](const Eigen::VectorXd &state) {
        robot_->update_configuration(state); frame_task->update(*robot_);
        const auto b = commanded_frame_block_merits(frame_task->getError(), frame_task->getType(), options.position_gain, options.orientation_gain);
        return std::vector<double>{b[0], b[1]};
      };
      const auto before = blocks_at(q_pre_step);
      const auto after = blocks_at(q);
      if (!normalized_pose_progress(before, after, runtime_config_)) {
        q = q_pre_step;
        restore_position_step_mutable_state(*normalized_good_state);
        if (normalized_good_result) last_vel_result = *normalized_good_result;
        else {
          last_vel_result.status = SolverStatus::kNoProgress;
          last_vel_result.status_message = "normalized pose recovery rejected the first inner step";
          last_vel_result.joint_velocities = Eigen::VectorXd::Zero(robot_->nv());
          last_vel_result.solution.assign(static_cast<size_t>(robot_->nv()), 0.0);
        }
        robot_->update_configuration(q);
        break;
      }
      normalized_good_result = last_vel_result;
      normalized_good_state = capture_position_step_mutable_state();
    }
  }

  if (auto retry_result = attempt_min_error_position_step_retry(
          current_q, options, step_dt, have_vel_result, last_vel_result, q,
          [&](std::vector<std::pair<Task *, TaskSolveMode>> *saved_modes) {
            return flip_scale_family_task(frame_task.get(), saved_modes);
          },
          [&]() {
            return solve_position_step(current_q, target_pose, frame_task_name,
                                       options);
          });
      retry_result.has_value()) {
    return retry_result.value();
  }

  if (position_step_target_geometry_moved_) {
    const Eigen::VectorXd terminal_q = q;
    robot_->update_configuration(current_q);
    frame_task->update(*robot_);
    const Eigen::VectorXd &current_error = frame_task->getError();
    const bool all_task_blocks_commanded = all_frame_task_blocks_commanded(
        current_error, frame_task->getType(), options.position_gain,
        options.orientation_gain);
    if (current_error.size() == 3) {
      const bool is_orientation_only =
          frame_task->getType() == TaskType::FRAME_ORIENTATION;
      Eigen::VectorXd current_velocity =
          (is_orientation_only ? options.orientation_gain
                               : options.position_gain) *
          current_error.head<3>();
      const double speed_limit = is_orientation_only
                                     ? options.max_angular_speed
                                     : options.max_linear_speed;
      if (speed_limit > 0.0 && current_velocity.norm() > speed_limit) {
        current_velocity *= speed_limit / current_velocity.norm();
      }
      frame_task->setPositionStepTargetVelocity(current_velocity);
    } else if (current_error.size() >= 6) {
      vel.head<3>() = options.position_gain * current_error.head<3>();
      vel.tail<3>() = options.orientation_gain * current_error.tail<3>();
      clamp_spatial_velocity_components(vel, options.max_linear_speed,
                                        options.max_angular_speed);
      frame_task->setPositionStepTargetVelocity(vel);
    }
    const double terminal_prediction_weight =
        position_step_task_terminal_prediction_weight(*frame_task,
                                                      current_error);
    const auto componentwise_candidate =
        !has_active_velocity_centroidal_hard_constraints() &&
                all_task_blocks_commanded && terminal_prediction_weight > 0.0
            ? estimate_position_step_componentwise_outer_candidate(
                  current_q, previous_applied_velocity, options, step_dt,
                  terminal_q)
            : std::nullopt;
    if (auto projected_result = apply_position_step_task_metric_projection(
            current_q, step_dt, first_tick_velocity, step_locked_indices,
            step_torso_constraint, {}, options.current_joint_velocity, q);
        projected_result.has_value()) {
      last_vel_result = std::move(*projected_result);
      have_vel_result = true;
      if (componentwise_candidate.has_value() && all_task_blocks_commanded &&
          terminal_prediction_weight > 0.0) {
        const Eigen::VectorXd projected_q = q;
        const auto block_merits_at = [&](const Eigen::VectorXd &candidate_q) {
          robot_->update_configuration(candidate_q);
          frame_task->update(*robot_);
          return commanded_frame_block_merits(
              frame_task->getError(), frame_task->getType(),
              options.position_gain, options.orientation_gain);
        };
        const auto projected_merits = block_merits_at(q);
        const auto candidate_is_preferred =
            [&](const Eigen::VectorXd &candidate_q) {
          const auto candidate_merits = block_merits_at(candidate_q);
          const double projected_total =
              projected_merits[0] + projected_merits[1];
          const double candidate_total =
              candidate_merits[0] + candidate_merits[1];
          return std::isfinite(projected_merits[0]) &&
                 std::isfinite(projected_merits[1]) &&
                 std::isfinite(candidate_merits[0]) &&
                 std::isfinite(candidate_merits[1]) &&
                 candidate_merits[0] <= projected_merits[0] + 1e-9 &&
                 candidate_merits[1] <= projected_merits[1] + 1e-9 &&
                 candidate_total + 1e-9 < projected_total;
        };
        Eigen::VectorXd safe_componentwise_candidate =
            *componentwise_candidate;
        if (terminal_prediction_weight < 1.0) {
          const Eigen::VectorXd projected_delta = pinocchio::difference(
              robot_->model(), current_q, projected_q);
          const Eigen::VectorXd componentwise_delta = pinocchio::difference(
              robot_->model(), current_q, safe_componentwise_candidate);
          safe_componentwise_candidate = pinocchio::integrate(
              robot_->model(), current_q,
              projected_delta + terminal_prediction_weight *
                                    (componentwise_delta - projected_delta));
        }
        if (candidate_is_preferred(safe_componentwise_candidate)) {
          apply_position_step_outer_acceleration_limit(
              current_q, previous_applied_velocity, options, step_dt,
              safe_componentwise_candidate);
          if (candidate_is_preferred(safe_componentwise_candidate)) {
            q = std::move(safe_componentwise_candidate);
            outer_acceleration_limit_applied = true;
          }
        }
        if (outer_acceleration_limit_applied) {
          last_vel_result.joint_velocities =
              pinocchio::difference(robot_->model(), current_q, q) / step_dt;
        }
        robot_->update_configuration(q);
      }
    }
  } else if (acceleration_limits_enabled_ &&
             first_tick_velocity.size() == robot_->nv() &&
             pinocchio::difference(robot_->model(), current_q, q)
                     .squaredNorm() > kCollisionEscapeNormEps) {
    q = pinocchio::integrate(robot_->model(), current_q,
                             step_dt * first_tick_velocity);
    if (use_position_limits_) {
      auto [q_min, q_max] = robot_->get_joint_limits();
      project_scalar_configuration_to_true_joint_limits(
          q, q_min, q_max, velocity_to_config_index, robot_->nv());
    }
    robot_->update_configuration(q);
  }

  for (auto &task : tasks_) {
    if (task) {
      task->clearPositionStepTargetVelocity();
    }
  }

  const bool final_configuration_limited =
      clamp_configuration_delta_from_reference(
          robot_->model(), q_reference, q,
          options.max_configuration_step_norm);
  configuration_step_limited =
      final_configuration_limited || configuration_step_limited;
  if (final_configuration_limited) {
    robot_->update_configuration(q);
  }
  if (!outer_acceleration_limit_applied || final_configuration_limited) {
    bool outer_com_constraints_satisfied = false;
    apply_position_step_outer_acceleration_limit(
        current_q, previous_applied_velocity, options, step_dt, q,
        nullptr, &outer_com_constraints_satisfied);
    outer_com_constraints_failed = acceleration_limits_enabled_ &&
        com_constraint_.has_value() && com_constraint_->enabled &&
        !outer_com_constraints_satisfied;
  }
  if (has_active_velocity_centroidal_hard_constraints()) {
    const Eigen::VectorXd final_velocity =
        pinocchio::difference(robot_->model(), current_q, q) /
        std::max(step_dt, 1e-9);
    const Eigen::VectorXd *final_current_dq =
        options.current_joint_velocity.size() == robot_->nv()
            ? &options.current_joint_velocity
            : nullptr;
    std::string validation_message;
    if (!validate_centroidal_velocity_candidate(
            current_q, final_current_dq, final_velocity, &validation_message)) {
      q = current_q;
      last_vel_result.status = SolverStatus::kInfeasible;
      last_vel_result.status_message = validation_message;
      last_vel_result.joint_velocities = Eigen::VectorXd::Zero(robot_->nv());
      last_vel_result.solution.assign(
          static_cast<std::size_t>(robot_->nv()), 0.0);
    } else {
      last_vel_result.joint_velocities = final_velocity;
      last_vel_result.solution.assign(
          final_velocity.data(), final_velocity.data() + final_velocity.size());
    }
    have_vel_result = true;
  }
  if (normalized_progress_enabled) {
    auto blocks_at = [&](const Eigen::VectorXd &state) {
      robot_->update_configuration(state); frame_task->update(*robot_);
      const auto blocks = commanded_frame_block_merits(frame_task->getError(),
          frame_task->getType(), options.position_gain, options.orientation_gain);
      return std::vector<double>{blocks[0], blocks[1]};
    };
    const auto before = blocks_at(current_q);
    const auto after = blocks_at(q);
    if (!normalized_pose_progress(before, after, runtime_config_)) {
      q = current_q;
      last_vel_result.status = SolverStatus::kNoProgress;
      last_vel_result.status_message = "normalized pose publication rejected regressive motion";
      last_vel_result.joint_velocities = Eigen::VectorXd::Zero(robot_->nv());
      last_vel_result.solution.assign(static_cast<size_t>(robot_->nv()), 0.0);
      have_vel_result = true;
    }
  }
  robot_->update_configuration(q);

  result.q_solution = q;
  result.achieved_pose = robot_->get_frame_pose(frame_task->getFrameName());
  result.iterations_used = steps_used;

  frame_task->update(*robot_);
  const Eigen::VectorXd &final_error = frame_task->getError();
  if (final_error.size() == 3) {
    result.position_error = final_error.head<3>().norm();
    result.orientation_error = 0.0;
  } else if (final_error.size() >= 6) {
    result.position_error = final_error.head<3>().norm();
    result.orientation_error = final_error.tail<3>().norm();
  }

  if (have_vel_result) {
    if (last_vel_result.joint_velocities.size() == robot_->nv()) {
      last_vel_result.solution.assign(last_vel_result.joint_velocities.data(),
                                      last_vel_result.joint_velocities.data() +
                                          last_vel_result.joint_velocities.size());
    }
    static_cast<VelocitySolverResult &>(result) = std::move(last_vel_result);
    if (!runtime_config_.enable_auto_task_layout) {
      result.active_task_layout =
          frame_task->getType() == TaskType::FRAME_POSE ? TaskLayout::kMerged
                                                        : TaskLayout::kSplit;
    }
  }
  if (no_progress_exit && result.status != SolverStatus::kInvalidInput) {
    result.status = SolverStatus::kNoProgress;
    result.status_message =
        "solve_position_step exited due to no progress near active bounds/"
        "constraints";
  }
  if (collision_violated_flag) {
    result.status = SolverStatus::kCollisionViolated;
    result.status_message =
        "solve_position_step: no step could maintain collision min_distance; "
        "q_solution is the last safe configuration";
  }
  if (collision_constraint_.has_value() && collision_constraint_->enabled &&
      (result.stall_escape_count > 0 ||
       result.collision_rejection_count > 0 ||
       recovery_inside_collision_margin)) {
    // Only the comparison matters here: skip pairs the broadphase certifies
    // farther than the margin instead of an exact scan of every pair.
    if (collision_distance_below(
            q, collision_constraint_->min_distance - kCollisionTolerance)) {
      recovery_inside_collision_margin = true;
    }
  }
  if (recovery_inside_collision_margin &&
      result.status == SolverStatus::kSuccess) {
    result.status = SolverStatus::kNoProgress;
    result.status_message =
        "solve_position_step applied recovery motion inside collision margin";
  }
  if (!rejected_seed_primary && !recovery_inside_collision_margin &&
      should_report_position_recovery_success(
          result, current_q,
          stall_config_.dq_stall_eps * std::max(step_dt, 1e-9))) {
    result.status = SolverStatus::kSuccess;
    result.status_message =
        "solve_position_step applied constraint recovery motion";
  }
  const double final_commanded_error = commanded_frame_merit(
      final_error, frame_task->getType(), options.position_gain,
      options.orientation_gain);
  const auto final_block_merits = commanded_frame_block_merits(
      final_error, frame_task->getType(), options.position_gain,
      options.orientation_gain);
  const std::vector<double> final_target_block_merits(
      final_block_merits.begin(), final_block_merits.end());
  const double candidate_step_norm =
      result.q_solution.size() == current_q.size()
          ? pinocchio::difference(robot_->model(), current_q,
                                  result.q_solution)
                .norm()
          : std::numeric_limits<double>::quiet_NaN();
  const auto continuity_initial_blocks = normalized_progress_enabled
      ? normalized_continuity_blocks(initial_target_block_merits, runtime_config_) : initial_target_block_merits;
  const auto continuity_final_blocks = normalized_progress_enabled
      ? normalized_continuity_blocks(final_target_block_merits, runtime_config_) : final_target_block_merits;
  const double continuity_initial_error = normalized_progress_enabled
      ? continuity_initial_blocks[0] : initial_commanded_error;
  const double continuity_final_error = normalized_progress_enabled
      ? continuity_final_blocks[0] : final_commanded_error;
  const bool held_non_improving_step =
      !rejected_seed_primary && should_hold_position_step_for_continuity(
          result, current_q, continuity_initial_error, continuity_final_error,
          {continuity_initial_error}, {continuity_final_error},
          continuity_initial_blocks, continuity_final_blocks,
          frame_task->getPriority(), candidate_step_norm,
          owns_position_step_continuity,
          collision_violated_flag, step_torso_constraint.has_value());
  if (held_non_improving_step) {
    const bool target_satisfied =
        initial_commanded_error <= kPositionStepSatisfiedMeritTolerance;
    Eigen::VectorXd braking_q = current_q;
    const bool braking_to_hold = compute_position_step_continuity_brake(
        current_q, previous_applied_velocity, options, step_dt, braking_q);
    result.position_step_hold_active = !braking_to_hold;
    q = braking_to_hold ? std::move(braking_q) : current_q;
    robot_->update_configuration(q);
    result.q_solution = q;
    result.achieved_pose = robot_->get_frame_pose(frame_task->getFrameName());
    frame_task->update(*robot_);
    const Eigen::VectorXd &held_error = frame_task->getError();
    if (held_error.size() == 3) {
      result.position_error = held_error.head<3>().norm();
      result.orientation_error = 0.0;
    } else if (held_error.size() >= 6) {
      result.position_error = held_error.head<3>().norm();
      result.orientation_error = held_error.tail<3>().norm();
    }
    result.status = braking_to_hold
                        ? SolverStatus::kSuccess
                        : (target_satisfied ? SolverStatus::kSuccess
                                            : SolverStatus::kNoProgress);
    result.status_message =
        braking_to_hold
            ? "solve_position_step decelerating before continuity hold"
            : (target_satisfied
                   ? "solve_position_step held satisfied stationary target at "
                     "the current configuration"
                   : "solve_position_step held current configuration because "
                     "the nominal step did not reduce commanded task error");
    sync_position_result_applied_velocity(result, robot_->model(), current_q,
                                          step_dt);
    last_solution_dq_norm_ = result.joint_velocities.norm();
    if (!braking_to_hold && previous_dq_.size() == robot_->nv()) {
      previous_dq_.setZero();
    }
  }
  if (result.stall_escape_count > 0 || result.collision_rejection_count > 0 ||
      collision_violated_flag || configuration_step_limited) {
    sync_position_result_applied_velocity(result, robot_->model(), current_q,
                                          step_dt);
  }
  if (!rejected_seed_primary && !held_non_improving_step &&
      should_hold_soft_infeasible_position_step(
          result, current_q, initial_combined_error,
          result.position_error + result.orientation_error,
          result.position_error, result.orientation_error,
          collision_violated_flag,
          recovery_inside_collision_margin)) {
    Eigen::VectorXd braking_q = current_q;
    const bool braking_to_hold = compute_position_step_continuity_brake(
        current_q, previous_applied_velocity, options, step_dt, braking_q);
    result.position_step_hold_active = !braking_to_hold;
    q = braking_to_hold ? std::move(braking_q) : current_q;
    robot_->update_configuration(q);
    result.q_solution = q;
    result.achieved_pose = robot_->get_frame_pose(frame_task->getFrameName());
    frame_task->update(*robot_);
    const Eigen::VectorXd &held_error = frame_task->getError();
    if (held_error.size() == 3) {
      result.position_error = held_error.head<3>().norm();
      result.orientation_error = 0.0;
    } else if (held_error.size() >= 6) {
      result.position_error = held_error.head<3>().norm();
      result.orientation_error = held_error.tail<3>().norm();
    }
    result.status = braking_to_hold ? SolverStatus::kSuccess
                                    : SolverStatus::kNoProgress;
    result.status_message = braking_to_hold
                                ? "solve_position_step decelerating before "
                                  "soft-infeasible continuity hold"
                                : "solve_position_step held current configuration "
                                  "because the primary SCALE task was "
                                  "soft-infeasible";
    sync_position_result_applied_velocity(result, robot_->model(), current_q,
                                          step_dt);
    last_solution_dq_norm_ = result.joint_velocities.norm();
    if (!braking_to_hold && previous_dq_.size() == robot_->nv()) {
      previous_dq_.setZero();
    }
  }

  sync_position_result_applied_velocity(result, robot_->model(), current_q,
                                        step_dt);
  const bool com_rows_rejected =
      acceleration_limits_enabled_ && com_constraint_.has_value() &&
      com_constraint_->enabled &&
      (outer_com_constraints_failed ||
       !position_step_final_com_acceptable(
           *robot_, dt_, step_dt, current_q, result.q_solution,
           10.0 * std::min(constraint_tolerance_, kOuterComProjectionEpsilon),
           [&]() { return compute_com_constraint(); }));
  const bool seed_corridor_rejected =
      !position_step_seed_corridor_acceptable(result.q_solution);
  if (seed_corridor_rejected || com_rows_rejected) {
    result.q_solution = current_q;
    result.status = SolverStatus::kInfeasible;
    result.status_message = com_rows_rejected
        ? "position command violated its original CoM velocity rows"
        : "position command exceeded its seed corridor";
    result.position_step_hold_active = true;
    result.stall_escape_count = 0;
    sync_position_result_applied_velocity(result, robot_->model(), current_q,
                                          step_dt);
    robot_->update_configuration(current_q);
  }
  if (seed_corridor_rejected || com_rows_rejected ||
      !enforce_final_position_step_centroidal_candidate(
          current_q, options.current_joint_velocity, step_dt, result)) {
    q = current_q;
    result.achieved_pose = robot_->get_frame_pose(frame_task->getFrameName());
    frame_task->update(*robot_);
    const Eigen::VectorXd &held_error = frame_task->getError();
    if (held_error.size() == 3) {
      result.position_error = held_error.head<3>().norm();
      result.orientation_error = 0.0;
    } else if (held_error.size() >= 6) {
      result.position_error = held_error.head<3>().norm();
      result.orientation_error = held_error.tail<3>().norm();
    }
    last_solution_dq_norm_ = 0.0;
  }
  if (rejected_seed_primary) {
    retain_failed_primary_metadata(*rejected_seed_primary, result);
  }
  if (acceleration_limits_enabled_) {
    const bool accepted_command =
        result.joint_velocities.size() == robot_->nv() &&
        (result.status == SolverStatus::kSuccess ||
         result.status == SolverStatus::kNoProgress);
    previous_dq_ = accepted_command ? result.joint_velocities
                                   : previous_applied_velocity;
  }

  if (position_ik_debug_) {
    std::cout << "[embodik][IKDebug] final retry gate: status=" << static_cast<int>(result.status)
              << " hold=" << result.position_step_hold_active << " have_velocity=" << have_vel_result
              << " reported_scale=" << (result.task_scales.empty() ? -2.0 : result.task_scales.front())
              << std::endl;
  }
  if (auto retry = attempt_best_effort_posture_position_step_retry(
          current_q, options, step_dt,
          frame_task->isActive() ? frame_task->getPriority() : std::numeric_limits<int>::min(), result,
          [&](const PositionStepOptions &retry_options) {
            return solve_position_step(current_q, target_pose, frame_task_name, retry_options);
          }); retry.has_value()) return *retry;

  // Nominal SCALE processing can fail final priority or collision guards even
  // when its backend already used MIN_ERROR. An explicit primary-mode retry
  // rebuilds the complete adapter; backend mode/scale labels do not certify it
  // was tried. The helper requires permission, an unchanged command state,
  // requested SCALE tasks, nonzero validated progress and bounded recursion.
  const bool final_execution_rejected =
      (result.position_step_hold_active && result.status == SolverStatus::kNoProgress) ||
      result.status == SolverStatus::kCollisionViolated;
  if (!acceleration_limits_enabled_ && final_execution_rejected && have_vel_result) {
    if (auto retry = attempt_min_error_position_step_retry(
            current_q, options, step_dt, have_vel_result, result, result.q_solution,
            [&](std::vector<std::pair<Task *, TaskSolveMode>> *saved_modes) {
              return flip_scale_family_task(frame_task.get(), saved_modes);
            },
            [&]() { return solve_position_step(current_q, target_pose, frame_task_name, options); }, true);
        retry.has_value()) return *retry;
  }

  // In teleop-style loops (max_steps=1), stall handling must accumulate across
  // successive solve_position_step calls based on *applied* motion, not only
  // raw QP status.  This post-step update prevents success/no-progress
  // oscillations from resetting the consecutive stall counter.
  if (stall_handler_enabled()) {
    if (held_non_improving_step) {
      stall_state_.consecutive_stall_steps = 0;
    } else {
      const double applied_step_norm = (result.q_solution - current_q).norm();
      const double applied_step_eps =
          stall_config_.dq_stall_eps * std::max(step_dt, 1e-9);
      if (applied_step_norm < applied_step_eps) {
        stall_state_.consecutive_stall_steps++;
        stall_state_.total_stall_steps++;
      } else {
        stall_state_.consecutive_stall_steps = 0;
      }
    }
  }

  return result;
}

PositionIKResult KinematicsSolver::solve_position_step_impl(
    const Eigen::VectorXd &current_q, const std::vector<TaskTarget> &targets,
    const PositionStepOptions &options) {

  PositionIKResult result;
  PositionStepHardConstraints hard_constraints;
  ScopedPositionStepCapture capture_hard_constraints(
      position_step_hard_constraints_, &hard_constraints);
  const double step_dt = (options.dt > 0.0) ? options.dt : dt_;
  const Eigen::VectorXd previous_applied_velocity = previous_dq_;

  if (current_q.size() != robot_->nq()) {
    result.status = SolverStatus::kInvalidInput;
    result.status_message =
        "current_q size does not match robot nq in solve_position_step";
    return result;
  }
  if (options.current_joint_velocity.size() != 0 &&
      options.current_joint_velocity.size() != robot_->nv()) {
    result.status = SolverStatus::kInvalidInput;
    result.status_message =
        "PositionStepOptions.current_joint_velocity size does not match robot nv";
    result.q_solution = current_q;
    result.joint_velocities = Eigen::VectorXd::Zero(robot_->nv());
    result.solution.assign(static_cast<std::size_t>(robot_->nv()), 0.0);
    return result;
  }
  if (options.current_joint_velocity.size() != 0 &&
      !options.current_joint_velocity.allFinite()) {
    result.status = SolverStatus::kNonFiniteInput;
    result.status_message =
        "PositionStepOptions.current_joint_velocity contains non-finite values";
    result.q_solution = current_q;
    result.joint_velocities = Eigen::VectorXd::Zero(robot_->nv());
    result.solution.assign(static_cast<std::size_t>(robot_->nv()), 0.0);
    return result;
  }
  if (velocity_zmp_constraint_.has_value() &&
      velocity_zmp_constraint_->enabled &&
      options.current_joint_velocity.size() == 0) {
    result.status = SolverStatus::kInvalidInput;
    result.status_message =
        "velocity-ZMP constraint requires "
        "PositionStepOptions.current_joint_velocity";
    result.q_solution = current_q;
    result.joint_velocities = Eigen::VectorXd::Zero(robot_->nv());
    result.solution.assign(static_cast<std::size_t>(robot_->nv()), 0.0);
    return result;
  }
  std::optional<Eigen::VectorXd> previous_position_step_current_dq =
      position_step_explicit_current_dq_;
  position_step_explicit_current_dq_ =
      options.current_joint_velocity.size() == robot_->nv()
          ? std::optional<Eigen::VectorXd>(options.current_joint_velocity)
          : std::nullopt;
  struct RestorePositionStepCurrentVelocity {
    std::optional<Eigen::VectorXd> *slot;
    std::optional<Eigen::VectorXd> previous;
    ~RestorePositionStepCurrentVelocity() {
      if (slot != nullptr) {
        *slot = std::move(previous);
      }
    }
  } restore_position_step_current_velocity{
      &position_step_explicit_current_dq_,
      std::move(previous_position_step_current_dq)};
  (void)restore_position_step_current_velocity;
  if (targets.empty()) {
    result.status = SolverStatus::kInvalidInput;
    result.status_message = "targets must be non-empty in solve_position_step";
    return result;
  }

  {
    std::string opt_err;
    if (!validate_position_step_joint_index_options(
            options, static_cast<int>(robot_->nv()), &opt_err)) {
      result.status = SolverStatus::kInvalidInput;
      result.status_message = std::move(opt_err);
      return result;
    }
  }

  const bool outermost_position_step_call = position_step_call_depth_ == 0;
  if (outermost_position_step_call) {
    last_post_step_collision_exact_distance_queries_ = 0;
    last_post_step_collision_motion_bound_culled_pairs_ = 0;
  }
  const bool owns_position_step_continuity =
      outermost_position_step_call ||
      (suppress_preferred_lock_step_retry_ &&
       position_step_call_depth_ == 1) ||
      (suppress_min_error_step_retry_ && position_step_call_depth_ <= 2);
  ScopedPositionStepCallDepth position_step_depth(position_step_call_depth_);
  std::optional<pinocchio::SE3> continuity_reference_pose;
  if (!options.continuity_reference_frame.empty()) {
    if (!robot_->has_frame(options.continuity_reference_frame)) {
      result.status = SolverStatus::kInvalidInput;
      result.status_message =
          "continuity_reference_frame not found in robot model";
      return result;
    }
    robot_->update_configuration(current_q);
    continuity_reference_pose =
        robot_->get_frame_pose(options.continuity_reference_frame);
  }
  if (outermost_position_step_call) {
    const bool had_previous_target_signature =
        last_position_step_target_signature_.has_value();
    PositionStepTargetSignature signature;
    signature.command_revision = options.continuity_command_revision;
    std::unordered_set<std::string> explicit_target_task_names;
    for (const auto &target : targets) {
      explicit_target_task_names.insert(target.task_name);
      signature.task_names.push_back(target.task_name);
      signature.target_poses.push_back(target.target_pose);
      if (continuity_reference_pose.has_value()) {
        signature.reference_target_poses.push_back(
            canonicalize_position_step_signature_pose(
                target.task_name, target.target_pose,
                continuity_reference_pose));
      }
      signature.gains.push_back(target.position_gain);
      signature.gains.push_back(target.orientation_gain);
      signature.gains.push_back(target.priority_position_tolerance);
      signature.gains.push_back(target.priority_orientation_tolerance);
      if (target.has_secondary_target_pose) {
        signature.task_names.push_back(target.task_name + "#secondary");
        signature.target_poses.push_back(target.secondary_target_pose);
        if (continuity_reference_pose.has_value()) {
          signature.reference_target_poses.push_back(
              canonicalize_position_step_signature_pose(
                  target.task_name, target.secondary_target_pose,
                  continuity_reference_pose));
        }
      }
    }
    signature.task_names.push_back("#continuity:" +
                                   options.continuity_reference_frame);
    signature.task_names.push_back("#torso:" +
                                   options.torso_constraint.frame_name);
    for (const auto &task : tasks_) {
      if (!task) {
        continue;
      }
      signature.task_names.push_back("#policy:" + task->getName());
      append_task_policy_signature(
          signature.gains, *task,
          explicit_target_task_names.find(task->getName()) ==
              explicit_target_task_names.end());
    }
    append_position_step_option_signature(signature.gains, options);
    update_position_step_target_motion_blocks(signature);
    position_step_target_geometry_moved_ =
        position_step_target_geometry_changed(signature);
    position_step_target_motion_observed_ =
        position_step_target_motion_observed_ ||
        (had_previous_target_signature &&
         position_step_target_geometry_moved_);
    if (update_position_step_target_signature(std::move(signature))) {
      capture_position_step_collision_command_floor(current_q);
    }
  }

  if (!options.preferred_locked_joint_indices.empty() &&
      !suppress_preferred_lock_step_retry_) {
    return solve_position_step_with_preferred_lock(current_q, targets, options);
  }

  std::optional<TorsoPoseConstraintOptions> step_torso_constraint = std::nullopt;
  const auto &torso_opts = options.torso_constraint;
  const bool torso_enabled = torso_opts.enabled;
  const bool torso_has_pose_bounds = torso_opts.pose_lower_bounds.has_value() ||
                                     torso_opts.pose_upper_bounds.has_value();
  if (torso_enabled) {
    if (torso_opts.frame_name.empty()) {
      result.status = SolverStatus::kInvalidInput;
      result.status_message =
          "torso_constraint.frame_name must be set when torso constraint is enabled";
      return result;
    }
    if (!robot_->has_frame(torso_opts.frame_name)) {
      result.status = SolverStatus::kInvalidInput;
      result.status_message =
          "torso_constraint.frame_name not found in robot model";
      return result;
    }
    if (torso_has_pose_bounds !=
        (torso_opts.pose_lower_bounds.has_value() &&
         torso_opts.pose_upper_bounds.has_value())) {
      result.status = SolverStatus::kInvalidInput;
      result.status_message =
          "torso_constraint pose bounds require both lower and upper vectors";
      return result;
    }
    if (torso_has_pose_bounds) {
      if (torso_opts.pose_bounds_reference_pose.has_value()) {
        const Eigen::Matrix4d &M = torso_opts.pose_bounds_reference_pose.value();
        if (M.rows() != 4 || M.cols() != 4) {
          result.status = SolverStatus::kInvalidInput;
          result.status_message =
              "torso_constraint.pose_bounds_reference_pose must be 4x4";
          return result;
        }
        for (int r = 0; r < 4; ++r) {
          for (int c = 0; c < 4; ++c) {
            if (!std::isfinite(M(r, c))) {
              result.status = SolverStatus::kInvalidInput;
              result.status_message =
                  "torso_constraint.pose_bounds_reference_pose contains non-finite values";
              return result;
            }
          }
        }
      }
      if (torso_opts.pose_lower_bounds->size() != 6 ||
          torso_opts.pose_upper_bounds->size() != 6 ||
          torso_opts.pose_axis_mask.size() != 6 ||
          torso_opts.velocity_limits.size() != 6 ||
          torso_opts.acceleration_limits.size() != 6) {
        result.status = SolverStatus::kInvalidInput;
        result.status_message =
            "torso_constraint bounds, mask, velocity_limits, and acceleration_limits must all be size 6";
        return result;
      }
      for (int i = 0; i < 6; ++i) {
        if (torso_opts.pose_lower_bounds->coeff(i) >
            torso_opts.pose_upper_bounds->coeff(i)) {
          result.status = SolverStatus::kInvalidInput;
          result.status_message =
              "torso_constraint lower bound exceeds upper bound";
          return result;
        }
        if (torso_opts.pose_axis_mask.coeff(i) > 0.5 &&
            (torso_opts.velocity_limits.coeff(i) <= 0.0 ||
             torso_opts.acceleration_limits.coeff(i) <= 0.0)) {
          result.status = SolverStatus::kInvalidInput;
          result.status_message =
              "torso_constraint velocity/acceleration limits must be positive on constrained axes";
          return result;
        }
      }
      if (!std::isfinite(torso_opts.pose_bound_softening_fraction) ||
          torso_opts.pose_bound_softening_fraction < 0.0 ||
          torso_opts.pose_bound_softening_fraction > 1.0) {
        result.status = SolverStatus::kInvalidInput;
        result.status_message =
            "torso_constraint.pose_bound_softening_fraction must be in [0, 1]";
        return result;
      }
      if (!std::isfinite(torso_opts.velocity_box_headroom.fraction) ||
          torso_opts.velocity_box_headroom.fraction < 0.0 ||
          torso_opts.velocity_box_headroom.fraction > 1.0) {
        result.status = SolverStatus::kInvalidInput;
        result.status_message =
            "torso_constraint.velocity_box_headroom.fraction must be in [0, 1]";
        return result;
      }
      if (!std::isfinite(torso_opts.velocity_box_headroom.activation_margin) ||
          torso_opts.velocity_box_headroom.activation_margin < 0.0) {
        result.status = SolverStatus::kInvalidInput;
        result.status_message =
            "torso_constraint.velocity_box_headroom.activation_margin must be >= 0";
        return result;
      }

      TorsoPoseConstraintOptions normalized = torso_opts;
      if (!normalized.pose_bounds_reference_pose.has_value()) {
        const pinocchio::SE3 ref_pose = robot_->get_frame_pose(normalized.frame_name);
        Eigen::Matrix4d ref = Eigen::Matrix4d::Identity();
        ref.block<3, 3>(0, 0) = ref_pose.rotation();
        ref.block<3, 1>(0, 3) = ref_pose.translation();
        normalized.pose_bounds_reference_pose = ref;
      }
      step_torso_constraint = std::move(normalized);
    }
  }

  enum class PoseTaskKind { kFrame, kAbsolute, kRelative };

  struct ResolvedTask {
    std::shared_ptr<Task> task;
    PoseTaskKind kind;
  };

  const size_t n_targets = targets.size();
  std::vector<ResolvedTask> resolved;
  resolved.reserve(n_targets);
  for (const auto &target : targets) {
    auto it = task_map_.find(target.task_name);
    if (it == task_map_.end() || !it->second) {
      result.status = SolverStatus::kInvalidInput;
      result.status_message = "no task named '" + target.task_name +
                              "' registered on this solver";
      return result;
    }
    const auto &task = it->second;
    if (std::dynamic_pointer_cast<FrameTask>(task)) {
      resolved.push_back({task, PoseTaskKind::kFrame});
    } else if (std::dynamic_pointer_cast<AbsoluteFrameTask>(task)) {
      resolved.push_back({task, PoseTaskKind::kAbsolute});
    } else if (std::dynamic_pointer_cast<RelativeFrameTask>(task)) {
      resolved.push_back({task, PoseTaskKind::kRelative});
    } else {
      result.status = SolverStatus::kInvalidInput;
      result.status_message = "task '" + target.task_name +
                              "' is not a supported pose task type";
      return result;
    }
  }

  for (const auto &rt : resolved) {
    if (!suppress_min_error_step_retry_) {
      apply_position_step_primary_task_options(options, rt.task.get());
    }
  }

  int highest_active_target_priority = std::numeric_limits<int>::max();
  for (const auto &rt : resolved) {
    if (rt.task->isActive()) {
      highest_active_target_priority =
          std::min(highest_active_target_priority, rt.task->getPriority());
    }
  }

  // Enable stall handler if requested. enable_stall_handler is idempotent:
  // repeated calls preserve accumulated stall counters so detection works
  // across successive single-step solve_position_step calls.
  if (options.stall_recovery) {
    // While the handler has relaxed the live margin, that value is its own
    // state, not the user's nominal: re-registering it as nominal would make
    // the relaxation permanent (the handler would restore to the relaxed
    // value and stall_handler_is_relaxed() would read false).
    if (!stall_config_.enabled || !stall_handler_is_relaxed()) {
      const double nominal = get_collision_min_distance() > 0.0
                                 ? get_collision_min_distance()
                                 : 0.0;
      enable_stall_handler(nominal);
    }
  }

  if (options.elastic_band && !elastic_band_config_.enabled) {
    enable_elastic_band(0.05);
    configure_elastic_band(/*delta_max=*/0.05, /*expand_rate=*/0.01,
                           /*decay_rate=*/0.2, /*stall_threshold=*/3,
                           /*expand_only_saturated=*/true);
  }

  Eigen::VectorXd q = current_q;
  const Eigen::VectorXd q_reference = current_q;
  std::optional<PositionStepSeedCorridor> seed_corridor;
  if (options.limit_change_from_seed && position_step_seed_corridor_ == nullptr) {
    seed_corridor = make_position_step_seed_corridor(q_reference, step_dt);
  }
  ScopedPositionStepCapture<const PositionStepSeedCorridor> scoped_seed_corridor(
      position_step_seed_corridor_,
      seed_corridor ? &*seed_corridor : position_step_seed_corridor_);
  robot_->update_configuration(q);
  const auto &velocity_to_config_index = velocity_to_config_index_cache();
  const Eigen::VectorXd vel_limits = robot_->get_velocity_limits();

  std::vector<std::shared_ptr<Task>> pose_only;
  pose_only.reserve(resolved.size());
  for (const auto &rt : resolved) {
    pose_only.push_back(rt.task);
  }
  const std::vector<int> step_locked_indices =
      build_step_locked_indices(options);
  // Keep the frozen set visible to collision computations that run after the
  // inner solve_velocity() clears pending_velocity_lock_indices_ (stall escape,
  // post-step validation), so the collision debug list and QP slots agree on
  // which pairs are controllable. Cleared on every exit path.
  position_step_locked_indices_ = step_locked_indices;
  struct ClearPositionStepLocks {
    KinematicsSolver *solver;
    ~ClearPositionStepLocks() {
      if (solver != nullptr) {
        solver->position_step_locked_indices_.clear();
      }
    }
  } clear_position_step_locks{this};
  (void)clear_position_step_locks;

  const bool normalized_progress_enabled =
      runtime_config_.normalized_pose_recovery_enabled && !acceleration_limits_enabled_ &&
      !has_contact_frames() && !has_active_velocity_centroidal_hard_constraints() &&
      robot_->nq() == robot_->nv() && std::all_of(resolved.begin(), resolved.end(),
          [](const auto &rt) { return rt.kind == PoseTaskKind::kFrame &&
              rt.task->getType() == TaskType::FRAME_POSE && rt.task->getAllowMinErrorFallback(); });
  std::optional<PositionStepMutableStateSnapshot> normalized_good_state;
  std::optional<VelocitySolverResult> normalized_good_result;
  if (normalized_progress_enabled) normalized_good_state = capture_position_step_mutable_state();
  VelocitySolverResult last_vel_result;
  bool have_vel_result = false;
  Eigen::VectorXd first_tick_velocity;
  const int steps = std::max(1, options.max_steps);
  int steps_used = 0;
  std::optional<VelocitySolverResult> rejected_seed_primary;
  Eigen::Matrix<double, 6, 1> vel;
  double prev_combined_error = std::numeric_limits<double>::infinity();
  double initial_primary_combined_error =
      std::numeric_limits<double>::quiet_NaN();
  std::vector<double> initial_target_merits;
  std::vector<double> initial_target_block_merits;
  int no_progress_count = 0;
  bool no_progress_exit = false;
  bool collision_violated_flag_mts = false;  // multi-target solve_position_step
  bool recovery_inside_collision_margin = false;
  bool configuration_step_limited = false;
  bool outer_acceleration_limit_applied = false;
  bool priority_candidate_rejected = false;
  bool direct_escape_priority_rejected = false;

  int max_active_target_priority = std::numeric_limits<int>::min();
  for (const auto &rt : resolved) {
    if (rt.task->isActive()) {
      max_active_target_priority =
          std::max(max_active_target_priority, rt.task->getPriority());
    }
  }
  std::vector<int> protected_target_priorities;
  for (const auto &rt : resolved) {
    if (rt.task->isActive() &&
        rt.task->getPriority() < max_active_target_priority) {
      protected_target_priorities.push_back(rt.task->getPriority());
    }
  }
  if (options.per_target_priority_budgets) {
    for (std::size_t index = 0; index < resolved.size(); ++index) {
      const auto &target = targets[index];
      if (resolved[index].task->isActive() &&
          ((std::isfinite(target.priority_position_tolerance) &&
            target.priority_position_tolerance > 0.0 && target.position_gain > 0.0) ||
           (std::isfinite(target.priority_orientation_tolerance) &&
            target.priority_orientation_tolerance > 0.0 && target.orientation_gain > 0.0))) {
        protected_target_priorities.push_back(resolved[index].task->getPriority());
      }
    }
  }
  std::sort(protected_target_priorities.begin(),
            protected_target_priorities.end());
  protected_target_priorities.erase(
      std::unique(protected_target_priorities.begin(),
                  protected_target_priorities.end()),
      protected_target_priorities.end());

  const auto build_priority_constraint_specs = [&](double step_dt_eff) {
    std::vector<PositionStepPriorityConstraintSpec> specs;
    if (!options.per_target_priority_budgets &&
        (!acceleration_limits_enabled_ ||
         acceleration_limits_.size() != robot_->nv())) {
      return specs;
    }
    specs.reserve(resolved.size());
    for (std::size_t index = 0; index < resolved.size(); ++index) {
      const auto &resolved_target = resolved[index];
      if (!resolved_target.task->isActive() ||
          !std::binary_search(protected_target_priorities.begin(),
                              protected_target_priorities.end(),
                              resolved_target.task->getPriority())) {
        continue;
      }
      const auto &target = targets[index];
      double position_tolerance = target.priority_position_tolerance;
      double orientation_tolerance = target.priority_orientation_tolerance;
      if (position_step_weighted_retry_priority_.has_value() &&
          resolved_target.task->getPriority() < *position_step_weighted_retry_priority_) {
        if (!std::isfinite(position_tolerance) || position_tolerance <= 0.0)
          position_tolerance = kPositionStepSatisfiedMeritTolerance;
        if (!std::isfinite(orientation_tolerance) || orientation_tolerance <= 0.0)
          orientation_tolerance = kPositionStepSatisfiedMeritTolerance;
      }
      const bool protect_position =
          std::isfinite(position_tolerance) && position_tolerance > 0.0 &&
          (!options.per_target_priority_budgets || target.position_gain > 0.0);
      const bool protect_orientation =
          std::isfinite(orientation_tolerance) && orientation_tolerance > 0.0 &&
          (!options.per_target_priority_budgets || target.orientation_gain > 0.0);
      if (!protect_position && !protect_orientation) {
        continue;
      }
      specs.push_back({resolved_target.task,
                       protect_position ? position_tolerance
                                        : -1.0,
                       protect_orientation
                           ? orientation_tolerance
                           : -1.0,
                       step_dt_eff, options.per_target_priority_budgets});
    }
    return specs;
  };

  const auto target_block_merits_at = [&](const Eigen::VectorXd &q_eval) {
    robot_->update_configuration(q_eval);
    std::vector<std::array<double, 2>> merits;
    merits.reserve(resolved.size());
    for (std::size_t index = 0; index < resolved.size(); ++index) {
      const auto &resolved_target = resolved[index];
      resolved_target.task->update(*robot_);
      TaskType merit_task_type = TaskType::FRAME_POSE;
      if (resolved_target.kind == PoseTaskKind::kFrame) {
        merit_task_type =
            static_cast<const FrameTask *>(resolved_target.task.get())
                ->getType();
      }
      merits.push_back(commanded_frame_block_merits(
          resolved_target.task->getError(), merit_task_type,
          targets[index].position_gain, targets[index].orientation_gain));
    }
    return merits;
  };

  const auto priority_candidate_acceptable =
      [&](const std::vector<std::array<double, 2>> &baseline_merits,
          const std::vector<std::array<double, 2>> &candidate_merits) {
        if (baseline_merits.size() != resolved.size() ||
            candidate_merits.size() != resolved.size()) {
          return false;
        }
        constexpr double kPriorityMeritNumericalTolerance = 1e-9;
        for (int priority : protected_target_priorities) {
          for (int block = 0; block < 2; ++block) {
            double acceptable_total = 0.0;
            double protected_tolerance_total = 0.0;
            double candidate_total = 0.0;
            bool saw_task = false;
            for (std::size_t index = 0; index < resolved.size(); ++index) {
              if (!resolved[index].task->isActive() ||
                  resolved[index].task->getPriority() != priority) {
                continue;
              }
              saw_task = true;
              const double baseline = baseline_merits[index][block];
              const double candidate = candidate_merits[index][block];
              const double configured_tolerance =
                  block == 0 ? targets[index].priority_position_tolerance
                             : targets[index].priority_orientation_tolerance;
              const bool has_configured_tolerance =
                  std::isfinite(configured_tolerance) &&
                  configured_tolerance > 0.0;
              const double protected_tolerance =
                  has_configured_tolerance
                      ? configured_tolerance
                      : kPositionStepSatisfiedMeritTolerance;
              if (!std::isfinite(baseline) || !std::isfinite(candidate)) {
                return false;
              }
              if (options.per_target_priority_budgets && has_configured_tolerance &&
                  candidate > std::max(baseline, protected_tolerance +
                                                    kPriorityMeritNumericalTolerance)) {
                return false;
              }
              acceptable_total += std::max(baseline, protected_tolerance);
              protected_tolerance_total += protected_tolerance;
              candidate_total += candidate;
            }
            // Numerical slack belongs to the configured budget, not to the
            // previous candidate. Adding it to an already exceeded baseline
            // would ratchet the permitted error upward on every control tick.
            const double stable_acceptable_total = std::max(
                acceptable_total,
                protected_tolerance_total + kPriorityMeritNumericalTolerance);
            if (saw_task && candidate_total > stable_acceptable_total) {
              return false;
            }
          }
        }
        return true;
      };

  const auto position_step_priority_scale =
      [&](const Eigen::VectorXd &q_before,
          const Eigen::VectorXd &q_after) {
        if (protected_target_priorities.empty()) {
          return 1.0;
        }
        const Eigen::VectorXd delta =
            pinocchio::difference(robot_->model(), q_before, q_after);
        if (!delta.allFinite()) {
          return 0.0;
        }
        // Even tiny nonzero steps can exceed or accumulate past a protected
        // merit budget. Only exactly unchanged configurations skip validation.
        if (delta.isZero(0.0)) {
          robot_->update_configuration(q_after);
          return 1.0;
        }
        const auto baseline_merits = target_block_merits_at(q_before);
        const auto candidate_merits = target_block_merits_at(q_after);
        const auto record_candidate = [&](double fraction) {
          if (!problem_tracing_enabled_) return;
          PriorityCandidateTrace trace;
          trace.before_q = q_before;
          trace.proposed_q = q_after;
          trace.accepted_fraction = fraction;
          for (std::size_t index = 0; index < resolved.size(); ++index) {
            trace.task_names.push_back(targets[index].task_name);
            trace.task_priorities.push_back(resolved[index].task->getPriority());
            trace.baseline_block_merits.emplace_back(
                baseline_merits[index][0], baseline_merits[index][1]);
            trace.proposed_block_merits.emplace_back(
                candidate_merits[index][0], candidate_merits[index][1]);
          }
          last_problem_trace_.priority_candidates.push_back(std::move(trace));
        };
        if (priority_candidate_acceptable(baseline_merits,
                                          candidate_merits)) {
          record_candidate(1.0);
          robot_->update_configuration(q_after);
          return 1.0;
        }

        double accepted_fraction = 0.0;
        double rejected_fraction = 1.0;
        for (int iteration = 0;
             iteration < kPositionStepPriorityBacktrackIterations;
             ++iteration) {
          const double fraction =
              0.5 * (accepted_fraction + rejected_fraction);
          Eigen::VectorXd candidate_q = pinocchio::integrate(
              robot_->model(), q_before, fraction * delta);
          const auto backoff_merits = target_block_merits_at(candidate_q);
          if (priority_candidate_acceptable(baseline_merits,
                                            backoff_merits)) {
            accepted_fraction = fraction;
          } else {
            rejected_fraction = fraction;
          }
        }
        record_candidate(accepted_fraction);
        robot_->update_configuration(q_after);
        return accepted_fraction;
      };

  const bool can_refine_individual_budgets =
      options.per_target_priority_budgets && !acceleration_limits_enabled_ &&
      !robot_->is_floating_base() && robot_->nv() > 0 && robot_->nq() == robot_->nv() &&
      !has_contact_frames() && !has_active_velocity_centroidal_hard_constraints() &&
      std::all_of(resolved.begin(), resolved.end(), [](const auto &rt) {
        return rt.kind == PoseTaskKind::kFrame;
      }) &&
      std::all_of(robot_->model().joints.begin() + 1, robot_->model().joints.end(),
                  [](const auto &joint) { return joint.nq() == 1 && joint.nv() == 1; });
  const auto refine_individual_budget_rows =
      [&](const Eigen::VectorXd &before_q, const Eigen::VectorXd &candidate_q,
          double horizon, bool reserve_curvature) {
        if (!can_refine_individual_budgets) return false;
        const auto before_merits = target_block_merits_at(before_q);
        const auto candidate_merits = target_block_merits_at(candidate_q);
        struct ViolatedBudget {
          std::size_t target;
          int block;
          double limit;
          double tolerance;
        };
        std::vector<ViolatedBudget> violated;
        for (std::size_t i = 0; i < resolved.size(); ++i) {
          if (!resolved[i].task->isActive()) continue;
          for (int block = 0; block < 2; ++block) {
            double tolerance = block == 0 ? targets[i].priority_position_tolerance
                                                : targets[i].priority_orientation_tolerance;
            if ((!std::isfinite(tolerance) || tolerance <= 0.0) &&
                position_step_weighted_retry_priority_.has_value() &&
                resolved[i].task->getPriority() < *position_step_weighted_retry_priority_)
              tolerance = kPositionStepSatisfiedMeritTolerance;
            if (!std::isfinite(tolerance) || tolerance <= 0.0) continue;
            const double limit = std::max(before_merits[i][block], tolerance + 1e-9);
            if (candidate_merits[i][block] > limit)
              violated.push_back({i, block, limit, tolerance});
          }
        }
        if (violated.empty()) return false;
        Eigen::MatrixXd gradients(violated.size(), robot_->nv());
        std::vector<std::size_t> finite_difference_rows;
        for (std::size_t row = 0; row < violated.size(); ++row) {
          const auto &budget = violated[row];
          const auto *frame = static_cast<const FrameTask *>(resolved[budget.target].task.get());
          Eigen::Vector3d error;
          Eigen::Vector3d mask;
          Eigen::MatrixXd derivative;
          bool analytic = false;
          if (budget.block == 0 && frame->target_position_ &&
              frame->task_type_ != TaskType::FRAME_ORIENTATION) {
            mask = frame->position_mask_;
            error = (*frame->target_position_ - frame->current_position_).cwiseProduct(mask);
            derivative = frame->position_jacobian_;
            analytic = true;
          } else if (budget.block == 1 && frame->target_orientation_ &&
                     frame->task_type_ != TaskType::FRAME_POSITION) {
            const Eigen::Vector3d angle = frame->computeOrientationError(
                frame->current_orientation_, *frame->target_orientation_);
            const double theta = angle.norm();
            // Preserve the disposable-probe fallback at the log-map branch.
            if (angle.allFinite() && theta < std::acos(-1.0) - 1e-5) {
              mask = frame->orientation_mask_;
              error = angle.cwiseProduct(mask);
              Eigen::Matrix3d cross;
              cross << 0.0, -angle.z(), angle.y(), angle.z(), 0.0, -angle.x(),
                  -angle.y(), angle.x(), 0.0;
              const double coefficient = theta < 1e-4
                  ? 1.0 / 12.0 + theta * theta / 720.0
                  : 1.0 / (theta * theta) -
                        (1.0 + std::cos(theta)) / (2.0 * theta * std::sin(theta));
              const Eigen::Matrix3d right_inverse =
                  Eigen::Matrix3d::Identity() + 0.5 * cross + coefficient * cross * cross;
              derivative = right_inverse * frame->orientation_jacobian_;
              analytic = true;
            }
          }
          if (analytic && error.allFinite() && error.norm() > 1e-12 &&
              derivative.rows() == 3 && derivative.cols() == robot_->nv() &&
              derivative.allFinite()) {
            // A hard merit row uses physical columns, including coordinates
            // excluded only from the soft task. Nonbinary masks contribute
            // twice: once to the error and once through its derivative.
            gradients.row(row) =
                -(error.cwiseProduct(mask) / error.norm()).transpose() * derivative;
          } else {
            finite_difference_rows.push_back(row);
          }
        }
        // Unsupported/branch-local derivatives retain the original disposable
        // FK probes. No surrogate configuration is published.
        constexpr double probe_step = 1e-6;
        for (int column = 0; !finite_difference_rows.empty() && column < robot_->nv(); ++column) {
          Eigen::VectorXd plus = candidate_q, minus = candidate_q;
          plus[column] += probe_step;
          minus[column] -= probe_step;
          const auto plus_merits = target_block_merits_at(plus);
          const auto minus_merits = target_block_merits_at(minus);
          for (std::size_t row : finite_difference_rows) {
            const auto &budget = violated[row];
            gradients(row, column) =
                (plus_merits[budget.target][budget.block] -
                 minus_merits[budget.target][budget.block]) / (2.0 * probe_step);
          }
        }
        target_block_merits_at(candidate_q);
        if (!gradients.allFinite()) return false;
        const Eigen::VectorXd delta = candidate_q - before_q;
        Eigen::VectorXd lower = Eigen::VectorXd::Constant(violated.size(), -kUnboundedConstraintLimit);
        Eigen::VectorXd upper(violated.size());
        for (std::size_t row = 0; row < violated.size(); ++row) {
          const auto &budget = violated[row];
          // A tangent through the boundary leaves no room for the next
          // nonlinear realization. After repeated misses, reserve a bounded
          // fraction of the caller's tolerance (not an outside seed's larger
          // error). This tightens only the disposable correction row;
          // admission still uses the original nonlinear budget.
          const double numerical_reserve = std::min(
              0.05 * budget.limit,
              4.0 * constraint_tolerance_ * horizon *
                  std::max(1.0, gradients.row(row).norm()));
          const double curvature_reserve = reserve_curvature ? 0.05 * budget.tolerance : 0.0;
          const double reserve = std::max(numerical_reserve, curvature_reserve);
          upper[row] = (budget.limit - candidate_merits[budget.target][budget.block] +
                        gradients.row(row).dot(delta) - reserve) / horizon;
        }
        append_linear_velocity_constraints(gradients, lower, upper);
        return true;
      };

  const bool direct_priority_backtrack_is_safe =
      !acceleration_limits_enabled_ && !step_torso_constraint.has_value() &&
      !(collision_constraint_.has_value() &&
        collision_constraint_->enabled) &&
      !(com_constraint_.has_value() && com_constraint_->enabled) &&
      !has_active_velocity_centroidal_hard_constraints() &&
      !(relative_pose_constraint_.has_value() &&
        relative_pose_constraint_->enabled) &&
      get_linear_velocity_constraint_rows() == 0 &&
      get_linear_position_constraint_rows() == 0 &&
      tight_frame_pose_constraints_.empty() &&
      tight_point_constraints_.empty() && !has_contact_frames();

  // Even the initial tangent budget row can require redistribution into a
  // redundant coordinate. Do not accept a suboptimal partial SNS rate before
  // trying the certified refinement, then shrinking an otherwise feasible step.
  ScopedPositionStepValueRestore restore_budget_refinement(runtime_config_.refine_partial_scale);
  if (can_refine_individual_budgets) runtime_config_.refine_partial_scale = true;

  for (int step = 0; step < steps; ++step) {
    double combined_error = 0.0;
    double commanded_error = 0.0;
    std::vector<double> current_target_merits;
    current_target_merits.reserve(n_targets);
    std::vector<double> current_target_block_merits;
    current_target_block_merits.reserve(2 * n_targets);
    double max_position_error = 0.0;
    double primary_combined_error = std::numeric_limits<double>::quiet_NaN();
    std::vector<Eigen::VectorXd> target_velocities(n_targets);
    bool task_apply_failed = false;
    std::string task_apply_error;
    for (size_t i = 0; i < n_targets; ++i) {
      const auto &target = targets[i];
      const auto &rt = resolved[i];

      switch (rt.kind) {
      case PoseTaskKind::kFrame:
        static_cast<FrameTask *>(rt.task.get())
            ->setTargetPose(target.target_pose.block<3, 1>(0, 3),
                            target.target_pose.block<3, 3>(0, 0));
        break;
      case PoseTaskKind::kAbsolute:
        if (target.has_secondary_target_pose) {
          static_cast<AbsoluteFrameTask *>(rt.task.get())
              ->set_target_from_arm_targets(target.target_pose,
                                            target.secondary_target_pose);
        } else {
          static_cast<AbsoluteFrameTask *>(rt.task.get())
              ->setTargetPose(target.target_pose.block<3, 1>(0, 3),
                              target.target_pose.block<3, 3>(0, 0));
        }
        break;
      case PoseTaskKind::kRelative:
        static_cast<RelativeFrameTask *>(rt.task.get())
            ->setTargetPose(target.target_pose.block<3, 1>(0, 3),
                            target.target_pose.block<3, 3>(0, 0));
        break;
      }

      rt.task->update(*robot_);
      const Eigen::VectorXd &error = rt.task->getError();
      TaskType merit_task_type = TaskType::FRAME_POSE;
      if (rt.kind == PoseTaskKind::kFrame) {
        merit_task_type =
            static_cast<const FrameTask *>(rt.task.get())->getType();
      }
      const auto block_merits = commanded_frame_block_merits(
          error, merit_task_type, target.position_gain,
          target.orientation_gain);
      const double target_merit = block_merits[0] + block_merits[1];
      commanded_error += target_merit;
      current_target_merits.push_back(target_merit);
      current_target_block_merits.push_back(block_merits[0]);
      current_target_block_merits.push_back(block_merits[1]);
      if (error.size() == 3) {
        bool is_orientation_only = false;
        if (rt.kind == PoseTaskKind::kFrame) {
          const auto *ft = static_cast<const FrameTask *>(rt.task.get());
          is_orientation_only = ft->getType() == TaskType::FRAME_ORIENTATION;
        }
        Eigen::VectorXd v3 = (is_orientation_only ? target.orientation_gain
                                                  : target.position_gain) *
                             error.head<3>();
        if (is_orientation_only) {
          if (options.max_angular_speed > 0.0) {
            const double n = v3.norm();
            if (n > options.max_angular_speed) {
              v3 *= options.max_angular_speed / n;
            }
          }
        } else {
          if (options.max_linear_speed > 0.0) {
            const double n = v3.norm();
            if (n > options.max_linear_speed) {
              v3 *= options.max_linear_speed / n;
            }
          }
        }
        const double task_position_error = error.head<3>().norm();
        if (rt.task->isActive() &&
            rt.task->getPriority() == highest_active_target_priority) {
          primary_combined_error =
              std::isfinite(primary_combined_error)
                  ? std::max(primary_combined_error, task_position_error)
                  : task_position_error;
        }
        combined_error += task_position_error;
        if (!is_orientation_only) {
          max_position_error =
              std::max(max_position_error, task_position_error);
        }
        target_velocities[i] = v3;
      } else if (error.size() >= 6) {
        const double task_position_error = error.head<3>().norm();
        const double task_combined_error =
            task_position_error + error.tail<3>().norm();
        if (rt.task->isActive() &&
            rt.task->getPriority() == highest_active_target_priority) {
          primary_combined_error =
              std::isfinite(primary_combined_error)
                  ? std::max(primary_combined_error, task_combined_error)
                  : task_combined_error;
        }
        combined_error += task_combined_error;
        max_position_error = std::max(max_position_error, task_position_error);
        vel.head<3>() = target.position_gain * error.head<3>();
        vel.tail<3>() = target.orientation_gain * error.tail<3>();
        clamp_spatial_velocity_components(vel, options.max_linear_speed,
                                          options.max_angular_speed);
        target_velocities[i] = vel;
      } else {
        task_apply_failed = true;
        task_apply_error =
            "task '" + target.task_name + "' has invalid pose error dimension";
        break;
      }
    }

    if (task_apply_failed) {
      result.status = SolverStatus::kInvalidInput;
      result.status_message = task_apply_error;
      break;
    }
    if (step == 0) {
      initial_primary_combined_error = primary_combined_error;
      initial_target_merits = current_target_merits;
      initial_target_block_merits = current_target_block_merits;
    }
    if (step > 0 && options.no_progress_max_steps > 0 && have_vel_result) {
      const bool low_error_change =
          std::abs(prev_combined_error - combined_error) <=
          options.no_progress_error_tolerance;
      const bool low_velocity =
          last_vel_result.joint_velocities.size() == robot_->nv() &&
          last_vel_result.joint_velocities.norm() <=
              options.no_progress_dq_norm_tolerance;
      if (low_error_change && low_velocity) {
        ++no_progress_count;
        if (no_progress_count >= options.no_progress_max_steps) {
          no_progress_exit = true;
          break;
        }
      } else {
        no_progress_count = 0;
      }
    }
    prev_combined_error = combined_error;

    for (size_t i = 0; i < n_targets; ++i) {
      resolved[i].task->setPositionStepTargetVelocity(target_velocities[i]);
    }

    double step_dt_eff = compute_adaptive_position_step_dt(
        options, step_dt, max_position_error,
        collision_constraint_.has_value() && collision_constraint_->enabled,
        last_constraint_min_recovery_margin_);
    std::optional<PositionStepMutableStateSnapshot> adaptive_seed_snapshot;
    if (position_step_seed_corridor_ != nullptr && step_dt_eff > step_dt) {
      adaptive_seed_snapshot = capture_position_step_mutable_state();
    }
    auto priority_constraint_specs =
        build_priority_constraint_specs(step_dt_eff);
    pending_velocity_lock_indices_ = step_locked_indices;
    pending_step_torso_constraint_ = step_torso_constraint;
    pending_step_validation_dt_ = step_dt_eff;
    pending_position_step_priority_constraints_ = priority_constraint_specs;
    pending_reuse_current_kinematics_ = true;
    const bool apply_setpoint_acceleration_limits =
        acceleration_limits_enabled_ && !position_step_target_geometry_moved_ &&
        step == 0;
    pending_position_step_acceleration_limits_ =
        apply_setpoint_acceleration_limits;
    VelocitySolverResult vel_out = solve_velocity(q, true);
    vel_out = retry_auto_task_layout_as_split_if_needed(
        q, std::move(vel_out), step_locked_indices, step_torso_constraint,
        step_dt_eff, priority_constraint_specs,
        apply_setpoint_acceleration_limits);
    if (adaptive_seed_snapshot && vel_out.status == SolverStatus::kInfeasible) {
      restore_position_step_mutable_state(*adaptive_seed_snapshot);
      position_step_locked_indices_ = step_locked_indices;
      step_dt_eff = step_dt;
      priority_constraint_specs = build_priority_constraint_specs(step_dt_eff);
      pending_velocity_lock_indices_ = step_locked_indices;
      pending_step_torso_constraint_ = step_torso_constraint;
      pending_step_validation_dt_ = step_dt_eff;
      pending_position_step_priority_constraints_ = priority_constraint_specs;
      pending_position_step_acceleration_limits_ = apply_setpoint_acceleration_limits;
      vel_out = solve_velocity(q, true);
      vel_out = retry_auto_task_layout_as_split_if_needed(
          q, std::move(vel_out), step_locked_indices, step_torso_constraint,
          step_dt_eff, priority_constraint_specs,
          apply_setpoint_acceleration_limits);
    }
    const bool allow_backtrack =
        options.stall_recovery && vel_out.status != SolverStatus::kSuccess &&
        (vel_out.status == SolverStatus::kInfeasible ||
         vel_out.status == SolverStatus::kNumericalError ||
         vel_out.status == SolverStatus::kNoProgress) &&
        vel_out.joint_velocities.size() == robot_->nv() &&
        (!vel_out.joint_velocities.allFinite() ||
         vel_out.joint_velocities.norm() <= stall_config_.dq_stall_eps);
    if (allow_backtrack) {
      PositionStepHardConstraints original_hard_constraints =
          std::move(hard_constraints);
      for (size_t i = 0; i < n_targets; ++i) {
        resolved[i].task->setPositionStepTargetVelocity(
            kPositionStepBacktrackGainScale * target_velocities[i]);
      }
      pending_velocity_lock_indices_ = step_locked_indices;
      pending_step_torso_constraint_ = step_torso_constraint;
      pending_step_validation_dt_ = step_dt_eff;
      pending_position_step_priority_constraints_ = priority_constraint_specs;
      pending_reuse_current_kinematics_ = true;
      pending_position_step_acceleration_limits_ =
          apply_setpoint_acceleration_limits;
      VelocitySolverResult retry = solve_velocity(q, true);
      if (retry.status == SolverStatus::kSuccess) {
        vel_out = std::move(retry);
      } else {
        hard_constraints = std::move(original_hard_constraints);
      }
    }
    have_vel_result = true;
    last_vel_result = std::move(vel_out);
    ++steps_used;

    if (last_vel_result.status != SolverStatus::kSuccess &&
        last_vel_result.status != SolverStatus::kInfeasible &&
        last_vel_result.status != SolverStatus::kNumericalError) {
      break;
    }
    if (position_step_seed_corridor_ != nullptr &&
        failed_strict_primary_scale(last_vel_result)) {
      // A failed lower objective is not an executable strict-primary image.
      // Retain any earlier accepted step and the failed solve's metadata.
      rejected_seed_primary = last_vel_result;
      break;
    }

    Eigen::VectorXd q_pre_step = q;
    double accepted_step_dt = step_dt_eff;
    const auto direct_escape_priority_acceptable =
        [&](const Eigen::VectorXd &candidate) {
          if (position_step_priority_scale(q_pre_step, candidate) >= 1.0) {
            return true;
          }
          direct_escape_priority_rejected = true;
          return false;
        };
    bool step_collision_rejected = false;
    const bool adaptive_step_large = (step_dt_eff > step_dt * 1.01);
    const auto integrate_velocity_candidate =
        [&](VelocitySolverResult &velocity_result, double integration_dt) {
          if (!options.integration_zero_velocity_indices.empty() &&
              velocity_result.joint_velocities.size() == robot_->nv()) {
            apply_integration_velocity_mask(
                velocity_result.joint_velocities,
                options.integration_zero_velocity_indices);
          }
          if (use_position_limits_ &&
              velocity_result.joint_velocities.size() == robot_->nv()) {
            auto [q_min, q_max] = robot_->get_joint_limits();
            if (elastic_band_config_.enabled &&
                elastic_band_state_.delta.size() == robot_->nv()) {
              expand_scalar_joint_limits_for_velocity_delta(
                  q_min, q_max, elastic_band_state_.delta,
                  velocity_to_config_index, robot_->nv());
            }
            clamp_joint_velocity_to_position_limits_for_integration(
                velocity_result.joint_velocities, q_pre_step, q_min, q_max,
                velocity_to_config_index, integration_dt, robot_->nv(),
                step_locked_indices, tasks_);
          }
          Eigen::VectorXd candidate = pinocchio::integrate(
              robot_->model(), q_pre_step,
              integration_dt * velocity_result.joint_velocities);
          if (use_position_limits_) {
            auto [q_min_true, q_max_true] = robot_->get_joint_limits();
            project_scalar_configuration_to_true_joint_limits(
                candidate, q_min_true, q_max_true, velocity_to_config_index,
                robot_->nv());
          }
          const bool candidate_configuration_limited =
              clamp_configuration_delta_from_reference(
                  robot_->model(), q_reference, candidate,
                  options.max_configuration_step_norm);
          configuration_step_limited =
              candidate_configuration_limited || configuration_step_limited;
          if (!linear_position_step_acceptable(q_pre_step, candidate)) {
            candidate = q_pre_step;
            velocity_result.joint_velocities.setZero();
          }
          robot_->update_configuration(candidate);
          return candidate;
        };

    Eigen::VectorXd diagnostic_solver_velocity;
    if (options.record_velocity_candidates) {
      diagnostic_solver_velocity = last_vel_result.joint_velocities;
    }
    const auto solve_collision_trial = [&]() {
      pending_velocity_lock_indices_ = step_locked_indices;
      pending_step_torso_constraint_ = step_torso_constraint;
      pending_step_validation_dt_ = step_dt_eff;
      pending_position_step_priority_constraints_ = priority_constraint_specs;
      return solve_velocity(q_pre_step, true);
    };
    Eigen::VectorXd collision_trial_raw;
    // Preserve the original physical rows: scaling is not safe for rows with
    // mandatory nonzero motion. Revalidate every realized fraction explicitly.
    auto backtrack_hard = position_step_weighted_retry_priority_.has_value()
        ? std::optional<PositionStepHardConstraints>(hard_constraints) : std::nullopt;
    std::vector<std::array<double, 2>> backtrack_before;
    bool backtrack_near_zone = false;
    double backtrack_primary_before = 0.0;
    // Limit this supplemental realization to a single physical command;
    // multi-step/adaptive virtual horizons retain their existing admission.
    if (options.max_steps == 1 && step_dt_eff == step_dt &&
        backtrack_hard && backtrack_hard->valid) {
      backtrack_before = target_block_merits_at(q_pre_step);
      for (std::size_t i = 0; i < resolved.size(); ++i) {
        if (!resolved[i].task->isActive()) continue;
        const int priority = resolved[i].task->getPriority();
        if (priority == *position_step_weighted_retry_priority_)
          backtrack_primary_before += backtrack_before[i][0] + backtrack_before[i][1];
        if (priority >= *position_step_weighted_retry_priority_) continue;
        for (int block = 0; block < 2; ++block) {
          const double requested = block == 0 ? targets[i].priority_position_tolerance
                                               : targets[i].priority_orientation_tolerance;
          const double tolerance = std::isfinite(requested) && requested > 0.0
              ? requested : kPositionStepSatisfiedMeritTolerance;
          backtrack_near_zone |= backtrack_before[i][block] >= 0.75 * tolerance;
        }
      }
    }
    const auto integrate_guarded_trial = [&](VelocitySolverResult &trial, double trial_dt) {
      Eigen::VectorXd proposed = integrate_velocity_candidate(trial, trial_dt);
      if (backtrack_near_zone) {
        const Eigen::VectorXd delta = proposed - q_pre_step;
        for (int half = 0; half <= 12; ++half) {
          Eigen::VectorXd candidate;
          bool physical = false;
          {
            ScopedPositionStepCapture capture_rows(position_step_hard_constraints_, &*backtrack_hard);
            physical = make_position_step_escape_candidate(
                q_pre_step, q_pre_step, std::ldexp(1.0, -half) * delta,
                step_dt_eff, current_q, options, candidate);
          }
          if (!physical) continue;
          const auto after = target_block_merits_at(candidate);
          if (!priority_candidate_acceptable(backtrack_before, after)) continue;
          double merit = 0.0;
          for (std::size_t i = 0; i < resolved.size(); ++i)
            if (resolved[i].task->isActive() &&
                resolved[i].task->getPriority() == *position_step_weighted_retry_priority_)
              merit += after[i][0] + after[i][1];
          if (merit >= backtrack_primary_before - kPositionStepMinAbsoluteErrorReduction) continue;
          proposed = std::move(candidate);
          trial.joint_velocities = (proposed - q_pre_step) / trial_dt;
          hard_constraints = *backtrack_hard;
          break;
        }
      }
      robot_->update_configuration(proposed);
      return proposed;
    };
    q = integrate_guarded_trial(last_vel_result, step_dt_eff);
    const auto integrate_collision_trial = [&](VelocitySolverResult &trial) {
      if (options.record_velocity_candidates) collision_trial_raw = trial.joint_velocities;
      return integrate_guarded_trial(trial, step_dt_eff);
    };
    if (refine_position_step_collision_candidate(q_pre_step, step_dt_eff, q, last_vel_result,
                                                solve_collision_trial, integrate_collision_trial) &&
        options.record_velocity_candidates)
      diagnostic_solver_velocity = collision_trial_raw;
    if (options.record_velocity_candidates) {
      result.velocity_candidates.push_back(PositionStepVelocityCandidate{
          step, step_dt_eff, q_pre_step, diagnostic_solver_velocity,
          pinocchio::difference(robot_->model(), q_pre_step, q) / step_dt_eff,
          q, last_vel_result.task_scales});
    }
    double priority_scale = position_step_priority_scale(q_pre_step, q);
    if (priority_scale < 1.0) {
      ScopedPositionStepValueRestore restore_rows(linear_velocity_constraints_);
      ScopedPositionStepValueRestore restore_refinement(runtime_config_.refine_partial_scale);
      const auto original_rows = linear_velocity_constraints_;
      const bool original_refinement = runtime_config_.refine_partial_scale;
      bool refined_budget = refine_individual_budget_rows(q_pre_step, q, step_dt_eff, false);
      if (refined_budget) runtime_config_.refine_partial_scale = true;
      const bool retry_requires_solve = !direct_priority_backtrack_is_safe || refined_budget;
      bool accepted_priority_retry = false;
      if (direct_priority_backtrack_is_safe && !refined_budget && priority_scale > 0.0) {
        const Eigen::VectorXd nominal_delta =
            pinocchio::difference(robot_->model(), q_pre_step, q);
        Eigen::VectorXd backtracked_q = pinocchio::integrate(
            robot_->model(), q_pre_step, priority_scale * nominal_delta);
        if (position_step_priority_scale(q_pre_step, backtracked_q) >= 1.0) {
          q = std::move(backtracked_q);
          last_vel_result.joint_velocities =
              pinocchio::difference(robot_->model(), q_pre_step, q) /
              std::max(step_dt_eff, 1e-9);
          last_vel_result.solution.assign(
              last_vel_result.joint_velocities.data(),
              last_vel_result.joint_velocities.data() +
                  last_vel_result.joint_velocities.size());
          accepted_priority_retry = true;
        }
      }
      double retry_dt =
          refined_budget ? step_dt_eff : step_dt_eff * priority_retry_contraction(priority_scale);
      for (int retry_index = 0;
           retry_requires_solve &&
           !accepted_priority_retry &&
           retry_index < kPositionStepPriorityRetryIterations;
           ++retry_index) {
        for (std::size_t index = 0; index < resolved.size(); ++index) {
          resolved[index].task->setPositionStepTargetVelocity(
              target_velocities[index]);
        }
        robot_->update_configuration(q_pre_step);
        const auto retry_priority_constraint_specs =
            build_priority_constraint_specs(retry_dt);
        const auto solve_priority_retry = [&]() {
          pending_velocity_lock_indices_ = step_locked_indices;
          pending_step_torso_constraint_ = step_torso_constraint;
          pending_step_validation_dt_ = retry_dt;
          pending_position_step_priority_constraints_ =
              retry_priority_constraint_specs;
          pending_reuse_current_kinematics_ = true;
          pending_position_step_acceleration_limits_ =
              apply_setpoint_acceleration_limits;
          auto trial = solve_velocity(q_pre_step, true);
          return retry_auto_task_layout_as_split_if_needed(
              q_pre_step, std::move(trial), step_locked_indices,
              step_torso_constraint, retry_dt, retry_priority_constraint_specs,
              apply_setpoint_acceleration_limits);
        };
        VelocitySolverResult retry = solve_priority_retry();
        const bool retry_has_candidate =
            (retry.status == SolverStatus::kSuccess ||
             retry.status == SolverStatus::kInfeasible ||
             retry.status == SolverStatus::kNumericalError) &&
            retry.joint_velocities.size() == robot_->nv() &&
            retry.joint_velocities.allFinite();
        if (!retry_has_candidate) {
          linear_velocity_constraints_ = original_rows;
          runtime_config_.refine_partial_scale = original_refinement;
          retry_dt *= 0.5;
          continue;
        }
        Eigen::VectorXd retry_q =
            integrate_guarded_trial(retry, retry_dt);
        double retry_scale = position_step_priority_scale(q_pre_step, retry_q);
        if (retry_scale >= 1.0) {
          // A new budget realization can curve through a collision floor even
          // when the original proposal was corrected. Repair at this retry's
          // actual horizon, then repeat the unchanged finite-budget admission.
          const auto integrate_priority_retry = [&](VelocitySolverResult &trial) {
            return integrate_guarded_trial(trial, retry_dt);
          };
          refine_position_step_collision_candidate(
              q_pre_step, retry_dt, retry_q, retry, solve_priority_retry,
              integrate_priority_retry);
          retry_scale = position_step_priority_scale(q_pre_step, retry_q);
        }
        if (retry_scale >= 1.0) {
          last_vel_result = std::move(retry);
          q = std::move(retry_q);
          accepted_step_dt = retry_dt;
          accepted_priority_retry = true;
          break;
        }
        if (retry_index + 1 < kPositionStepPriorityRetryIterations &&
            // Preserve ordinary successful corrections. Only repeated misses
            // spend the late half of the existing budget with a curvature
            // reserve; no extra solves or relaxed endpoint checks are added.
            refine_individual_budget_rows(q_pre_step, retry_q, retry_dt,
                retry_index >= kPositionStepPriorityRetryIterations / 2 - 1)) {
          runtime_config_.refine_partial_scale = true;
          continue;
        }
        linear_velocity_constraints_ = original_rows;
        runtime_config_.refine_partial_scale = original_refinement;
        retry_dt *= priority_retry_contraction(retry_scale);
      }
      if (!accepted_priority_retry) {
        q = q_pre_step;
        robot_->update_configuration(q);
        priority_candidate_rejected = true;
        if (last_vel_result.joint_velocities.size() == robot_->nv()) {
          last_vel_result.joint_velocities.setZero();
        }
        break;
      }
    }
    if (step == 0 &&
        last_vel_result.joint_velocities.size() == robot_->nv() &&
        last_vel_result.joint_velocities.allFinite()) {
      first_tick_velocity = last_vel_result.joint_velocities;
    }

    // Skip expensive post-step checks when integration produced no motion.
    const bool step_moved =
        (q - q_pre_step).squaredNorm() > kCollisionEscapeNormEps;

    auto eval_broadphase_expanded = [&](const Eigen::VectorXd &q_eval)
        -> std::optional<double> {
      evaluate_post_step_collision_recovery_margins(q_eval);
      return evaluate_post_step_collision_distance_from_current_results();
    };

    // Validate effective pair floors and retain the independent penetration guard.
    if (step_moved && collision_constraint_.has_value() &&
        collision_constraint_->enabled) {
      const auto pre_dist_debug =
          evaluate_post_step_collision_distance_mutating(q_pre_step);
      const auto pre_recovery_margins =
          evaluate_post_step_collision_recovery_margins(q_pre_step);
      auto post_dist_debug =
          adaptive_step_large ? eval_broadphase_expanded(q)
                              : evaluate_post_step_collision_distance_mutating(q);
      const auto post_recovery_margins =
          evaluate_post_step_collision_recovery_margins(q);
      const double pre_dist =
          (pre_dist_debug.has_value() && std::isfinite(*pre_dist_debug))
              ? *pre_dist_debug
              : std::numeric_limits<double>::infinity();
      const double post_dist =
          (post_dist_debug.has_value() && std::isfinite(*post_dist_debug))
              ? *post_dist_debug
              : std::numeric_limits<double>::infinity();
      const double violation_threshold = position_step_collision_global_threshold(
          pre_recovery_margins, post_recovery_margins,
          collision_constraint_->min_distance);
      const bool recovery_floor_unacceptable =
          !collision_recovery_margins_acceptable(
              pre_recovery_margins, post_recovery_margins, 0.0);
      const bool recovery_floor_seed_was_safe =
          collision_recovery_margins_are_safe(pre_recovery_margins, 0.0);
      if (options.record_collision_candidates) {
        result.collision_candidates.push_back(PositionStepCollisionCandidate{
            "collision_nominal", q_pre_step, q, pre_recovery_margins,
            post_recovery_margins, pre_dist, post_dist, violation_threshold,
            !recovery_floor_unacceptable});
      }
      if (post_dist < violation_threshold ||
          recovery_floor_unacceptable) {
        bool seed_was_safe = (pre_dist >= violation_threshold);
        bool deepened =
            (pre_dist < violation_threshold &&
             post_dist <
                 pre_dist - kCollisionPenetrationWorsenTolerance);
        const bool hard_jump =
            std::isfinite(pre_dist) &&
            post_dist < kCollisionHardPenetrationRejectDistance &&
            post_dist < pre_dist - kCollisionHardWorsenTolerance;
        const bool pure_primary_min_error =
            !last_vel_result.task_modes_effective.empty() &&
            last_vel_result.task_modes_effective[0] == TaskSolveMode::kMinError &&
            (last_vel_result.task_used_fallback.empty() ||
             !last_vel_result.task_used_fallback[0]);
        const bool step_has_velocity_locks =
            !options.excluded_joint_indices.empty() ||
            !options.integration_zero_velocity_indices.empty();
        const bool enforce_material_penetration_guard =
            !pure_primary_min_error || step_has_velocity_locks;
        const bool post_penetrating =
            post_dist < kCollisionPenetrationDistanceThreshold;
        const bool crossed_into_penetration =
            enforce_material_penetration_guard && post_penetrating &&
            (!std::isfinite(pre_dist) ||
             pre_dist >= kCollisionPenetrationDistanceThreshold);
        const bool material_penetration_worsened =
            enforce_material_penetration_guard &&
            post_penetrating && std::isfinite(pre_dist) &&
            pre_dist < kCollisionPenetrationDistanceThreshold &&
            post_dist < pre_dist - kCollisionTolerance;
        if (seed_was_safe || deepened || hard_jump ||
            crossed_into_penetration || material_penetration_worsened ||
            recovery_floor_unacceptable) {
          double backoff_threshold;
          if (seed_was_safe) {
            backoff_threshold = violation_threshold;
          } else if (crossed_into_penetration) {
            backoff_threshold = kCollisionPenetrationDistanceThreshold;
          } else if (material_penetration_worsened) {
            backoff_threshold = pre_dist - kCollisionTolerance;
          } else if (hard_jump) {
            backoff_threshold = kCollisionPenetrationDistanceThreshold;
          } else {
            backoff_threshold = pre_dist - kCollisionPenetrationWorsenTolerance;
          }
          bool accepted_backoff = false;
          const Eigen::VectorXd dq_nominal =
              pinocchio::difference(robot_->model(), q_pre_step, q);
          for (double frac : kCollisionRejectionBackoffFractions) {
            Eigen::VectorXd q_backoff = pinocchio::integrate(
                robot_->model(), q_pre_step, frac * dq_nominal);
            robot_->update_configuration(q_backoff);
            auto backoff_dist_debug =
                adaptive_step_large
                    ? eval_broadphase_expanded(q_backoff)
                    : evaluate_post_step_collision_distance_mutating(q_backoff);
            const auto backoff_recovery_margins =
                evaluate_post_step_collision_recovery_margins(q_backoff);
            const bool backoff_recovery_acceptable =
                collision_recovery_margins_acceptable(
                    pre_recovery_margins, backoff_recovery_margins, 0.0);
            if (options.record_collision_candidates) {
              result.collision_candidates.push_back(PositionStepCollisionCandidate{
                  "collision_backoff", q_pre_step, q_backoff,
                  pre_recovery_margins, backoff_recovery_margins, pre_dist,
                  backoff_dist_debug.value_or(std::numeric_limits<double>::quiet_NaN()),
                  backoff_threshold, backoff_recovery_acceptable});
            }
            if (backoff_dist_debug.has_value() &&
                std::isfinite(*backoff_dist_debug) &&
                *backoff_dist_debug >= backoff_threshold &&
                backoff_recovery_acceptable &&
                position_step_priority_scale(q_pre_step, q_backoff) >=
                    1.0) {
              q = q_backoff;
              accepted_backoff = true;
              break;
            }
          }
          if (!accepted_backoff) {
            q = q_pre_step;
            robot_->update_configuration(q);
            step_collision_rejected = true;
            result.collision_rejection_count++;
            if (seed_was_safe || recovery_floor_seed_was_safe) {
              collision_violated_flag_mts = true;
              break;
            }
          }
        }
      }
    }

    // When stalled, invalidate the collision pair cache so the next solve
    // tick performs a full scan and picks up any penetrating pairs that the
    // cached candidate set may have missed.
    // Only invalidate when actually near collision — in clear space the cache
    // remains valid and avoids an expensive full scan on the next step.
    const double step_dq_norm = last_vel_result.joint_velocities.norm();
    const double effective_step_dq_norm =
        step_collision_rejected ? 0.0 : step_dq_norm;
    if (effective_step_dq_norm < stall_config_.dq_stall_eps) {
      const bool near_penetration =
          !std::isfinite(last_constraint_min_distance_) ||
          last_collision_budget_exhausted_ ||
          last_constraint_min_distance_ <
              kCollisionPenetrationDistanceThreshold +
                  kPostStepSafeMargin;
      if (near_penetration) {
        collision_pair_cache_has_full_scan_ = false;
      }
    }

    // Stall escape: when stalled in penetration, nudge the config along the
    // collision normal to escape.  First check the QP's active constraint
    // list; if that doesn't show penetration, fall back to the full-scan
    // evaluate_collision_debug() which finds pairs the cache may have missed.
    // Skip the expensive escape logic entirely when we know from the
    // constraint computation that all pairs are well clear.
    const bool mt_stall_escape_eligible =
        collision_constraint_.has_value() && collision_constraint_->enabled &&
        (effective_step_dq_norm < stall_config_.dq_stall_eps ||
         step_collision_rejected);
    const bool mt_stall_escape_near_collision =
        mt_stall_escape_eligible &&
        (!std::isfinite(last_constraint_min_distance_) ||
         last_collision_budget_exhausted_ ||
         last_constraint_min_distance_ <
             collision_constraint_->min_distance +
                 kPostStepSafeMargin);
    bool collision_escape_needed = false;
    if (mt_stall_escape_near_collision) {
      const auto margins = evaluate_post_step_collision_recovery_margins(q);
      collision_escape_needed = std::any_of(
          margins.begin(), margins.end(), [](double margin) {
            return std::isfinite(margin) && margin < -1e-8;
          });
      robot_->update_configuration(q);
    }
    if (collision_escape_needed) {
      double min_dist = std::numeric_limits<double>::infinity();
      int worst_row = -1;
      for (int i = 0; i < static_cast<int>(last_collision_debug_list_.size()); ++i) {
        if (last_collision_debug_list_[i].distance < min_dist) {
          min_dist = last_collision_debug_list_[i].distance;
          worst_row = i;
        }
      }

      // For stalled steps, also allow escape when we violate configured
      // clearance (distance < min_distance) even if still non-penetrating.
      const double escape_activation_threshold =
          (step_collision_rejected
               ? kCollisionEscapeActivationDistance
               : std::max(kCollisionEscapeActivationDistance,
                          collision_constraint_->min_distance));
      bool use_jacobian_escape =
          (min_dist < escape_activation_threshold && worst_row >= 0);
      bool use_normal_escape = false;
      Eigen::Vector3d escape_normal = Eigen::Vector3d::Zero();
      std::string escape_frame_a, escape_frame_b;
      double global_min_dist = min_dist;

      if (!use_jacobian_escape) {
        // Fast path: when the constraint computation already has a reliable
        // global minimum distance, use it directly instead of the expensive
        // full-scan evaluate_collision_debug().  Only fall back to the full
        // scan when no constraint data is available or budget was exhausted.
        const bool have_reliable_constraint_dist =
            std::isfinite(last_constraint_min_distance_) &&
            !last_collision_budget_exhausted_;
        if (have_reliable_constraint_dist) {
          if (last_constraint_min_distance_ < escape_activation_threshold &&
              last_collision_debug_.has_value() &&
              std::isfinite(last_collision_debug_->distance)) {
            global_min_dist = last_collision_debug_->distance;
            Eigen::Vector3d diff = last_collision_debug_->point_b_world -
                                   last_collision_debug_->point_a_world;
            double diff_norm = diff.norm();
            if (diff_norm > kCollisionEscapeNormEps) {
              escape_normal = diff / diff_norm;
            } else {
              escape_normal = Eigen::Vector3d(0, 0, 1);
            }
            escape_frame_a = last_collision_debug_->object_a;
            escape_frame_b = last_collision_debug_->object_b;
            use_normal_escape = true;
          }
        } else {
          auto global_debug = evaluate_collision_debug(q);
          if (global_debug.has_value() && std::isfinite(global_debug->distance) &&
              global_debug->distance < escape_activation_threshold) {
            global_min_dist = global_debug->distance;
            Eigen::Vector3d diff = global_debug->point_b_world - global_debug->point_a_world;
            double diff_norm = diff.norm();
            if (diff_norm > kCollisionEscapeNormEps) {
              escape_normal = diff / diff_norm;
            } else {
              escape_normal = Eigen::Vector3d(0, 0, 1);
            }
            escape_frame_a = global_debug->object_a;
            escape_frame_b = global_debug->object_b;
            use_normal_escape = true;
          }
        }
      }

      if (use_jacobian_escape) {
        auto coll_result = compute_collision_constraint();
        if (coll_result.has_value() &&
            worst_row < coll_result->jacobian.rows()) {
          Eigen::RowVectorXd n_row = coll_result->jacobian.row(worst_row);
          double nn = n_row.squaredNorm();
          if (nn > kCollisionEscapeNormEps) {
            double escape_mag =
                std::min(kCollisionEscapeStepMax, std::abs(min_dist));
            if (step_collision_rejected) {
              escape_mag = std::max(escape_mag, kCollisionEscapeStepMinOnRejection);
            }
            const Eigen::VectorXd dq_unit =
                (1.0 / std::sqrt(nn)) * n_row.transpose();
            auto try_signed_escape = [&](double sign) -> bool {
              Eigen::VectorXd q_candidate;
              if (!make_position_step_escape_candidate(
                      q_pre_step, q, sign * escape_mag * dq_unit,
                      accepted_step_dt, q_reference, options, q_candidate)) {
                return false;
              }
              robot_->update_configuration(q_candidate);
              auto esc_dist =
                  evaluate_post_step_collision_distance_mutating(q_candidate);
              if (esc_dist.has_value() && std::isfinite(*esc_dist) &&
                  *esc_dist > min_dist &&
                  direct_escape_priority_acceptable(q_candidate)) {
                q = q_candidate;
                result.stall_escape_count++;
                return true;
              }
              robot_->update_configuration(q);
              return false;
            };
            if (!try_signed_escape(+1.0)) {
              try_signed_escape(-1.0);
            }
          }
        }
      } else if (use_normal_escape) {
        // Use contact normal from the globally-closest penetrating pair.
        // Build a body-level Jacobian for the link owning object_a, project
        // the Cartesian escape direction into joint space.
        const auto *collision_model =
            static_cast<const RobotModel &>(*robot_).collision_model();
        auto object_to_frame_name = [&](const std::string &obj_name) -> std::string {
          if (!collision_model) return std::string();
          for (std::size_t gi = 0; gi < collision_model->ngeoms; ++gi) {
            const auto &go = collision_model->geometryObjects[gi];
            if (go.name == obj_name) {
              return robot_->model().frames[go.parentFrame].name;
            }
          }
          return std::string();
        };
        const std::string escape_frame_a_name = object_to_frame_name(escape_frame_a);
        const std::string escape_frame_b_name = object_to_frame_name(escape_frame_b);

        auto try_frame_jacobian_escape = [&](const std::string &frame_name) -> bool {
          if (frame_name.empty() || !robot_->has_frame(frame_name)) return false;

          pinocchio::Data &data = robot_->data();
          pinocchio::computeJointJacobians(robot_->model(), data, q);
          auto frame_id = robot_->model().getFrameId(frame_name);
          Eigen::MatrixXd J(6, robot_->nv());
          J.setZero();
          pinocchio::getFrameJacobian(robot_->model(), data, frame_id,
                                      pinocchio::LOCAL_WORLD_ALIGNED, J);
          Eigen::MatrixXd J_lin = J.topRows<3>();
          Eigen::VectorXd dq_escape = J_lin.transpose() * escape_normal;
          double dq_n = dq_escape.norm();
          if (dq_n < kCollisionEscapeNormEps) return false;
          double escape_mag =
              std::min(kCollisionEscapeStepMax, std::abs(global_min_dist));
          if (step_collision_rejected) {
            escape_mag = std::max(escape_mag, kCollisionEscapeStepMinOnRejection);
          }
          dq_escape = (escape_mag / dq_n) * dq_escape;

          Eigen::VectorXd q_candidate;
          if (!make_position_step_escape_candidate(
                  q_pre_step, q, dq_escape, accepted_step_dt,
                  q_reference, options, q_candidate)) return false;
          robot_->update_configuration(q_candidate);
          auto esc_dist =
              evaluate_post_step_collision_distance_mutating(q_candidate);
          if (esc_dist.has_value() && std::isfinite(*esc_dist) &&
              *esc_dist > global_min_dist &&
              direct_escape_priority_acceptable(q_candidate)) {
            q = q_candidate;
            result.stall_escape_count++;
            return true;
          }
          robot_->update_configuration(q);
          return false;
        };

        if (!try_frame_jacobian_escape(escape_frame_b_name)) {
          try_frame_jacobian_escape(escape_frame_a_name);
        }
      }
    }

    // Limit-dominated lock breaker: if the QP reports near-zero joint motion
    // while several joints are saturated, nudge those joints slightly away
    // from hard limits to recover feasible directions.
    const bool collapsed_primary_scale =
        !last_vel_result.task_scales.empty() &&
        std::abs(last_vel_result.task_scales[0]) <= 1e-6;
    const bool plateau_status =
        last_vel_result.status == SolverStatus::kNumericalError ||
        last_vel_result.status == SolverStatus::kInfeasible ||
        collapsed_primary_scale;
    const int plateau_stall_steps =
        stall_handler_enabled() ? stall_state_.consecutive_stall_steps : 0;
    std::vector<int> desaturation_candidates = last_vel_result.saturated_joints;
    const bool saturated_zero_motion_plateau =
        combined_error > 1e-4 &&
        effective_step_dq_norm < stall_config_.dq_stall_eps &&
        !desaturation_candidates.empty() &&
        plateau_stall_steps >= kJointLimitDesaturationPlateauThreshold;
    const bool plateau_escape =
        (plateau_status || saturated_zero_motion_plateau) &&
        plateau_stall_steps >= kJointLimitDesaturationPlateauThreshold;
    auto [q_min, q_max] = robot_->get_joint_limits();
    if (plateau_escape) {
      for (int vi = 0;
           vi < static_cast<int>(velocity_to_config_index.size()); ++vi) {
        if (std::find(desaturation_candidates.begin(),
                      desaturation_candidates.end(),
                      vi) != desaturation_candidates.end()) {
          continue;
        }
        const int qi = velocity_to_config_index[vi];
        if (qi < 0 || qi >= static_cast<int>(q.size()) ||
            qi >= static_cast<int>(q_min.size()) ||
            qi >= static_cast<int>(q_max.size())) {
          continue;
        }
        const double margin_low = q[qi] - q_min[qi];
        const double margin_up = q_max[qi] - q[qi];
        if ((margin_low >= 0.0 &&
             margin_low < kJointLimitDesaturationExpandedMargin) ||
            (margin_up >= 0.0 &&
             margin_up < kJointLimitDesaturationExpandedMargin)) {
          desaturation_candidates.push_back(vi);
        }
      }
    }
    if (effective_step_dq_norm < stall_config_.dq_stall_eps &&
        (desaturation_candidates.size() >= 4 ||
         (plateau_escape && !desaturation_candidates.empty()))) {
      Eigen::VectorXd q_candidate = q;
      bool changed = false;
      const double desaturation_margin =
          plateau_escape ? kJointLimitDesaturationExpandedMargin
                         : kJointLimitDesaturationMargin;
      const double desaturation_step =
          plateau_escape ? kJointLimitDesaturationBoostStep
                         : kJointLimitDesaturationStep;
      for (int vi : desaturation_candidates) {
        if (vi < 0 || vi >= static_cast<int>(velocity_to_config_index.size())) {
          continue;
        }
        if (std::binary_search(step_locked_indices.begin(),
                               step_locked_indices.end(), vi)) {
          continue;
        }
        const int qi = velocity_to_config_index[vi];
        if (qi < 0 || qi >= static_cast<int>(q_candidate.size()) ||
            qi >= static_cast<int>(q_min.size()) ||
            qi >= static_cast<int>(q_max.size())) {
          continue;
        }
        const double margin_low = q_candidate[qi] - q_min[qi];
        const double margin_up = q_max[qi] - q_candidate[qi];
        if (margin_low >= 0.0 && margin_low < desaturation_margin) {
          q_candidate[qi] += desaturation_step;
          changed = true;
        } else if (margin_up >= 0.0 && margin_up < desaturation_margin) {
          q_candidate[qi] -= desaturation_step;
          changed = true;
        }
      }
      if (changed) {
        const Eigen::VectorXd proposed_delta =
            pinocchio::difference(robot_->model(), q, q_candidate);
        const bool hard_acceptable = make_position_step_escape_candidate(
            q_pre_step, q, proposed_delta, accepted_step_dt,
            q_reference, options, q_candidate);
        if (!hard_acceptable) {
          robot_->update_configuration(q);
        } else {
          auto curr_dist = evaluate_post_step_collision_distance_mutating(q);
          robot_->update_configuration(q_candidate);
          auto cand_dist =
              evaluate_post_step_collision_distance_mutating(q_candidate);
          const double desat_safe_threshold_mt =
              (collision_constraint_.has_value() && collision_constraint_->enabled)
              ? collision_constraint_->min_distance
              : kCollisionPenetrationDistanceThreshold;
          if (hard_acceptable && collision_recovery_candidate_acceptable(
                  curr_dist, cand_dist, desat_safe_threshold_mt) &&
              position_step_com_recovery_acceptable(q, q_candidate) &&
              direct_escape_priority_acceptable(q_candidate)) {
            q = q_candidate;
            result.stall_escape_count++;
            recovery_inside_collision_margin =
                recovery_inside_collision_margin ||
                (curr_dist.has_value() && std::isfinite(*curr_dist) &&
                 *curr_dist < desat_safe_threshold_mt &&
                 cand_dist.has_value() && std::isfinite(*cand_dist) &&
                 *cand_dist < desat_safe_threshold_mt);
          } else {
            robot_->update_configuration(q);
          }
        }
      }
    }
    if (has_active_velocity_centroidal_hard_constraints()) {
      const Eigen::VectorXd accepted_velocity =
          pinocchio::difference(robot_->model(), q_pre_step, q) /
          std::max(step_dt_eff, 1e-9);
      std::string validation_message;
      if (!validate_centroidal_velocity_candidate(
              q_pre_step, active_explicit_current_dq(), accepted_velocity,
              &validation_message)) {
        q = q_pre_step;
        robot_->update_configuration(q);
        last_vel_result.status = SolverStatus::kInfeasible;
        last_vel_result.status_message = validation_message;
        last_vel_result.joint_velocities =
            Eigen::VectorXd::Zero(robot_->nv());
        last_vel_result.solution.assign(
            static_cast<std::size_t>(robot_->nv()), 0.0);
        break;
      }
      last_vel_result.joint_velocities = accepted_velocity;
      last_vel_result.solution.assign(
          accepted_velocity.data(),
          accepted_velocity.data() + accepted_velocity.size());
      if (position_step_explicit_current_dq_.has_value()) {
        position_step_explicit_current_dq_ = accepted_velocity;
      }
    }
    if (normalized_progress_enabled) {
      auto blocks_at = [&](const Eigen::VectorXd &state) {
        std::vector<double> blocks;
        for (const auto &b : target_block_merits_at(state)) { blocks.push_back(b[0]); blocks.push_back(b[1]); }
        return blocks;
      };
      const auto before = blocks_at(q_pre_step);
      const auto after = blocks_at(q);
      if (!normalized_pose_progress(before, after, runtime_config_)) {
        q = q_pre_step;
        restore_position_step_mutable_state(*normalized_good_state);
        if (normalized_good_result) last_vel_result = *normalized_good_result;
        else {
          last_vel_result.status = SolverStatus::kNoProgress;
          last_vel_result.status_message = "normalized pose recovery rejected the first inner step";
          last_vel_result.joint_velocities = Eigen::VectorXd::Zero(robot_->nv());
          last_vel_result.solution.assign(static_cast<size_t>(robot_->nv()), 0.0);
        }
        robot_->update_configuration(q);
        break;
      }
      normalized_good_result = last_vel_result;
      normalized_good_state = capture_position_step_mutable_state();
    }
  }

  if (auto retry_result = attempt_min_error_position_step_retry(
          current_q, options, step_dt, have_vel_result, last_vel_result, q,
          [&resolved](std::vector<std::pair<Task *, TaskSolveMode>> *saved_modes) {
            return flip_primary_scale_tasks_to_min_error(resolved, saved_modes);
          },
          [&]() { return solve_position_step(current_q, targets, options); });
      retry_result.has_value()) {
    return retry_result.value();
  }

  if (position_step_target_geometry_moved_) {
    const Eigen::VectorXd terminal_q = q;
    robot_->update_configuration(current_q);
    bool all_target_blocks_commanded = true;
    double componentwise_prediction_weight = 1.0;
    for (size_t i = 0; i < n_targets; ++i) {
      const auto &target = targets[i];
      const auto &rt = resolved[i];
      rt.task->update(*robot_);
      const Eigen::VectorXd &current_error = rt.task->getError();
      TaskType command_task_type = TaskType::FRAME_POSE;
      if (rt.kind == PoseTaskKind::kFrame) {
        command_task_type =
            static_cast<const FrameTask *>(rt.task.get())->getType();
      }
      all_target_blocks_commanded =
          all_target_blocks_commanded &&
          all_frame_task_blocks_commanded(
              current_error, command_task_type, target.position_gain,
              target.orientation_gain);
      if (current_error.size() == 3) {
        bool is_orientation_only = false;
        if (rt.kind == PoseTaskKind::kFrame) {
          const auto *ft = static_cast<const FrameTask *>(rt.task.get());
          is_orientation_only =
              ft->getType() == TaskType::FRAME_ORIENTATION;
        }
        Eigen::VectorXd current_velocity =
            (is_orientation_only ? target.orientation_gain
                                 : target.position_gain) *
            current_error.head<3>();
        const double speed_limit = is_orientation_only
                                       ? options.max_angular_speed
                                       : options.max_linear_speed;
        if (speed_limit > 0.0 && current_velocity.norm() > speed_limit) {
          current_velocity *= speed_limit / current_velocity.norm();
        }
        rt.task->setPositionStepTargetVelocity(current_velocity);
      } else if (current_error.size() >= 6) {
        vel.head<3>() = target.position_gain * current_error.head<3>();
        vel.tail<3>() = target.orientation_gain * current_error.tail<3>();
        clamp_spatial_velocity_components(vel, options.max_linear_speed,
                                          options.max_angular_speed);
        rt.task->setPositionStepTargetVelocity(vel);
      }
      componentwise_prediction_weight =
          std::min(componentwise_prediction_weight,
                   position_step_task_terminal_prediction_weight(
                       *rt.task, current_error));
    }
    const auto componentwise_candidate =
        !has_active_velocity_centroidal_hard_constraints() &&
                all_target_blocks_commanded &&
                componentwise_prediction_weight > 0.0
            ? estimate_position_step_componentwise_outer_candidate(
                  current_q, previous_applied_velocity, options, step_dt,
                  terminal_q)
            : std::nullopt;
    const auto outer_priority_constraint_specs =
        build_priority_constraint_specs(step_dt);
    if (auto projected_result = apply_position_step_task_metric_projection(
            current_q, step_dt, first_tick_velocity, step_locked_indices,
            step_torso_constraint, outer_priority_constraint_specs,
            options.current_joint_velocity, q);
        projected_result.has_value()) {
      last_vel_result = std::move(*projected_result);
      have_vel_result = true;
      if (outer_priority_constraint_specs.empty()) {
        outer_acceleration_limit_applied = true;
        if (componentwise_candidate.has_value() &&
            all_target_blocks_commanded &&
            componentwise_prediction_weight > 0.0) {
          const Eigen::VectorXd projected_q = q;
          const auto legacy_target_block_merits_at =
              [&](const Eigen::VectorXd &candidate_q) {
                robot_->update_configuration(candidate_q);
                std::vector<std::array<double, 2>> merits;
                merits.reserve(resolved.size());
                for (std::size_t index = 0; index < resolved.size(); ++index) {
                  const auto &resolved_target = resolved[index];
                  resolved_target.task->update(*robot_);
                  TaskType merit_task_type = TaskType::FRAME_POSE;
                  if (resolved_target.kind == PoseTaskKind::kFrame) {
                    merit_task_type =
                        static_cast<const FrameTask *>(resolved_target.task.get())
                            ->getType();
                  }
                  merits.push_back(commanded_frame_block_merits(
                      resolved_target.task->getError(), merit_task_type,
                      targets[index].position_gain,
                      targets[index].orientation_gain));
                }
                return merits;
              };
          const auto projected_merits = legacy_target_block_merits_at(q);
          const auto candidate_is_preferred =
              [&](const Eigen::VectorXd &candidate_q) {
                const auto candidate_merits =
                    legacy_target_block_merits_at(candidate_q);
                double projected_total = 0.0;
                double candidate_total = 0.0;
                bool all_targets_non_worsening =
                    projected_merits.size() == candidate_merits.size();
                for (std::size_t index = 0;
                     all_targets_non_worsening &&
                     index < projected_merits.size();
                     ++index) {
                  for (int block = 0; block < 2; ++block) {
                    all_targets_non_worsening =
                        all_targets_non_worsening &&
                        std::isfinite(projected_merits[index][block]) &&
                        std::isfinite(candidate_merits[index][block]) &&
                        candidate_merits[index][block] <=
                            projected_merits[index][block] + 1e-9;
                    projected_total += projected_merits[index][block];
                    candidate_total += candidate_merits[index][block];
                  }
                }
                return all_targets_non_worsening &&
                       std::isfinite(projected_total) &&
                       std::isfinite(candidate_total) &&
                       candidate_total + 1e-9 < projected_total;
              };
          Eigen::VectorXd safe_componentwise_candidate =
              *componentwise_candidate;
          if (componentwise_prediction_weight < 1.0) {
            const Eigen::VectorXd projected_delta = pinocchio::difference(
                robot_->model(), current_q, projected_q);
            const Eigen::VectorXd componentwise_delta = pinocchio::difference(
                robot_->model(), current_q, safe_componentwise_candidate);
            safe_componentwise_candidate = pinocchio::integrate(
                robot_->model(), current_q,
                projected_delta + componentwise_prediction_weight *
                                      (componentwise_delta - projected_delta));
          }
          if (candidate_is_preferred(safe_componentwise_candidate)) {
            apply_position_step_outer_acceleration_limit(
                current_q, previous_applied_velocity, options, step_dt,
                safe_componentwise_candidate);
            if (candidate_is_preferred(safe_componentwise_candidate)) {
              q = std::move(safe_componentwise_candidate);
              outer_acceleration_limit_applied = true;
            }
          }
          if (outer_acceleration_limit_applied) {
            last_vel_result.joint_velocities =
                pinocchio::difference(robot_->model(), current_q, q) / step_dt;
          }
          robot_->update_configuration(q);
        }
      } else {
        const Eigen::VectorXd projected_q = q;
        Eigen::VectorXd outer_validated_projected_q = projected_q;
        const bool projection_was_validated =
            apply_position_step_outer_acceleration_limit(
                current_q, previous_applied_velocity, options, step_dt,
                outer_validated_projected_q);
        const Eigen::VectorXd projection_adjustment = pinocchio::difference(
            robot_->model(), projected_q, outer_validated_projected_q);
        outer_acceleration_limit_applied =
            projection_was_validated && projection_adjustment.allFinite() &&
            projection_adjustment.norm() <=
                10.0 * constraint_tolerance_ * std::max(step_dt, 1e-9);
        robot_->update_configuration(projected_q);
        if (componentwise_candidate.has_value() &&
            all_target_blocks_commanded &&
            componentwise_prediction_weight > 0.0) {
          const auto current_merits = target_block_merits_at(current_q);
          const auto projected_merits = target_block_merits_at(q);
          const auto candidate_is_preferred =
              [&](const Eigen::VectorXd &candidate_q) {
                const auto candidate_merits = target_block_merits_at(candidate_q);
                if (!priority_candidate_acceptable(current_merits,
                                                    candidate_merits)) {
                  return false;
                }
                double projected_total = 0.0;
                double candidate_total = 0.0;
                bool lower_priority_merits_valid =
                    projected_merits.size() == candidate_merits.size();
                for (std::size_t index = 0;
                     lower_priority_merits_valid &&
                     index < projected_merits.size();
                     ++index) {
                  if (!resolved[index].task->isActive() ||
                      std::binary_search(
                          protected_target_priorities.begin(),
                          protected_target_priorities.end(),
                          resolved[index].task->getPriority())) {
                    continue;
                  }
                  for (int block = 0; block < 2; ++block) {
                    lower_priority_merits_valid =
                        lower_priority_merits_valid &&
                        std::isfinite(projected_merits[index][block]) &&
                        std::isfinite(candidate_merits[index][block]);
                    projected_total += projected_merits[index][block];
                    candidate_total += candidate_merits[index][block];
                  }
                }
                return lower_priority_merits_valid &&
                       std::isfinite(projected_total) &&
                       std::isfinite(candidate_total) &&
                       candidate_total + 1e-9 < projected_total;
              };
          Eigen::VectorXd safe_componentwise_candidate =
              *componentwise_candidate;
          if (componentwise_prediction_weight < 1.0) {
            const Eigen::VectorXd projected_delta = pinocchio::difference(
                robot_->model(), current_q, projected_q);
            const Eigen::VectorXd componentwise_delta = pinocchio::difference(
                robot_->model(), current_q, safe_componentwise_candidate);
            safe_componentwise_candidate = pinocchio::integrate(
                robot_->model(), current_q,
                projected_delta + componentwise_prediction_weight *
                                      (componentwise_delta - projected_delta));
          }
          if (candidate_is_preferred(safe_componentwise_candidate)) {
            apply_position_step_outer_acceleration_limit(
                current_q, previous_applied_velocity, options, step_dt,
                safe_componentwise_candidate);
            if (candidate_is_preferred(safe_componentwise_candidate)) {
              const Eigen::VectorXd componentwise_velocity =
                  pinocchio::difference(robot_->model(), current_q,
                                        safe_componentwise_candidate) /
                  std::max(step_dt, 1e-9);
              auto componentwise_projection =
                  apply_position_step_task_metric_projection(
                      current_q, step_dt, componentwise_velocity,
                      step_locked_indices, step_torso_constraint,
                      outer_priority_constraint_specs,
                      options.current_joint_velocity,
                      safe_componentwise_candidate);
              if (componentwise_projection.has_value() &&
                  componentwise_projection->joint_velocities.size() ==
                      robot_->nv() &&
                  componentwise_projection->joint_velocities.allFinite() &&
                  candidate_is_preferred(safe_componentwise_candidate)) {
                q = std::move(safe_componentwise_candidate);
                last_vel_result = std::move(*componentwise_projection);
                outer_acceleration_limit_applied = true;
              }
            }
          }
          if (outer_acceleration_limit_applied) {
            last_vel_result.joint_velocities =
                pinocchio::difference(robot_->model(), current_q, q) / step_dt;
          }
          robot_->update_configuration(q);
        }
      }
    }
  } else if (acceleration_limits_enabled_ &&
             first_tick_velocity.size() == robot_->nv() &&
             pinocchio::difference(robot_->model(), current_q, q)
                     .squaredNorm() > kCollisionEscapeNormEps) {
    q = pinocchio::integrate(robot_->model(), current_q,
                             step_dt * first_tick_velocity);
    if (use_position_limits_) {
      auto [q_min, q_max] = robot_->get_joint_limits();
      project_scalar_configuration_to_true_joint_limits(
          q, q_min, q_max, velocity_to_config_index, robot_->nv());
    }
    robot_->update_configuration(q);
  }

  const bool final_configuration_limited =
      clamp_configuration_delta_from_reference(
          robot_->model(), q_reference, q,
          options.max_configuration_step_norm);
  configuration_step_limited =
      final_configuration_limited || configuration_step_limited;
  if (final_configuration_limited) {
    robot_->update_configuration(q);
  }
  bool final_outer_com_constraints_satisfied = false;
  const bool final_outer_acceleration_limit_applied =
      apply_position_step_outer_acceleration_limit(
          current_q, previous_applied_velocity, options, step_dt, q,
          nullptr, &final_outer_com_constraints_satisfied);
  outer_acceleration_limit_applied =
      outer_acceleration_limit_applied ||
      final_outer_acceleration_limit_applied;
  double final_priority_scale = position_step_priority_scale(current_q, q);
  if (final_priority_scale < 1.0) {
    const Eigen::VectorXd terminal_delta =
        pinocchio::difference(robot_->model(), current_q, q);
    bool accepted_final_priority_retry = false;
    if (direct_priority_backtrack_is_safe && final_priority_scale > 0.0) {
      Eigen::VectorXd backtracked_q = pinocchio::integrate(
          robot_->model(), current_q,
          final_priority_scale * terminal_delta);
      if (position_step_priority_scale(current_q, backtracked_q) >= 1.0) {
        q = std::move(backtracked_q);
        last_vel_result.joint_velocities =
            pinocchio::difference(robot_->model(), current_q, q) /
            std::max(step_dt, 1e-9);
        last_vel_result.solution.assign(
            last_vel_result.joint_velocities.data(),
            last_vel_result.joint_velocities.data() +
                last_vel_result.joint_velocities.size());
        have_vel_result = true;
        accepted_final_priority_retry = true;
      }
    }
    double retry_fraction =
        priority_retry_contraction(final_priority_scale);
    for (int retry_index = 0;
         !direct_priority_backtrack_is_safe &&
         !accepted_final_priority_retry &&
         retry_index < kPositionStepPriorityRetryIterations;
         ++retry_index) {
      Eigen::VectorXd retry_q = pinocchio::integrate(
          robot_->model(), current_q, retry_fraction * terminal_delta);
      auto projected_result = apply_position_step_task_metric_projection(
          current_q, step_dt, Eigen::VectorXd(), step_locked_indices,
          step_torso_constraint, build_priority_constraint_specs(step_dt),
          options.current_joint_velocity, retry_q);
      const bool retry_has_candidate =
          projected_result.has_value() &&
          projected_result->joint_velocities.size() == robot_->nv() &&
          projected_result->joint_velocities.allFinite();
      if (!retry_has_candidate) {
        retry_fraction *= 0.5;
        continue;
      }
      if (acceleration_limits_enabled_ &&
          !apply_position_step_outer_acceleration_limit(
              current_q, previous_applied_velocity, options, step_dt,
              retry_q)) {
        retry_fraction *= 0.5;
        continue;
      }

      bool collision_acceptable = true;
      if (collision_constraint_.has_value() &&
          collision_constraint_->enabled) {
        const auto current_dist =
            evaluate_post_step_collision_distance_mutating(current_q);
        const auto current_margins =
            evaluate_post_step_collision_recovery_margins(current_q);
        const auto retry_dist =
            evaluate_post_step_collision_distance_mutating(retry_q);
        const auto retry_margins =
            evaluate_post_step_collision_recovery_margins(retry_q);
        collision_acceptable =
            current_dist.has_value() && retry_dist.has_value() &&
            std::isfinite(*current_dist) && std::isfinite(*retry_dist) &&
            collision_recovery_margins_acceptable(
                current_margins, retry_margins, 0.0) &&
            ((*current_dist >= collision_constraint_->min_distance)
                 ? (*retry_dist >= collision_constraint_->min_distance -
                                      kCollisionTolerance)
                 : (*retry_dist >=
                    *current_dist - kCollisionPenetrationWorsenTolerance));
      }
      const double retry_priority_scale =
          position_step_priority_scale(current_q, retry_q);
      if (collision_acceptable && retry_priority_scale >= 1.0) {
        q = std::move(retry_q);
        projected_result->joint_velocities =
            pinocchio::difference(robot_->model(), current_q, q) /
            std::max(step_dt, 1e-9);
        last_vel_result = std::move(*projected_result);
        have_vel_result = true;
        outer_acceleration_limit_applied = true;
        accepted_final_priority_retry = true;
        break;
      }
      retry_fraction *= priority_retry_contraction(retry_priority_scale);
    }
    if (!accepted_final_priority_retry) {
      q = current_q;
      priority_candidate_rejected = true;
    }
    robot_->update_configuration(q);
  }

  std::unordered_set<Task *> resolved_tasks;
  resolved_tasks.reserve(resolved.size());
  for (const auto &rt : resolved) {
    resolved_tasks.insert(rt.task.get());
    rt.task->clearPositionStepTargetVelocity();
  }
  for (auto &task : tasks_) {
    if (task && resolved_tasks.find(task.get()) == resolved_tasks.end()) {
      task->clearPositionStepTargetVelocity();
    }
  }

  if (has_active_velocity_centroidal_hard_constraints()) {
    const Eigen::VectorXd final_velocity =
        pinocchio::difference(robot_->model(), current_q, q) /
        std::max(step_dt, 1e-9);
    const Eigen::VectorXd *final_current_dq =
        options.current_joint_velocity.size() == robot_->nv()
            ? &options.current_joint_velocity
            : nullptr;
    std::string validation_message;
    if (!validate_centroidal_velocity_candidate(
            current_q, final_current_dq, final_velocity, &validation_message)) {
      q = current_q;
      last_vel_result.status = SolverStatus::kInfeasible;
      last_vel_result.status_message = validation_message;
      last_vel_result.joint_velocities = Eigen::VectorXd::Zero(robot_->nv());
      last_vel_result.solution.assign(
          static_cast<std::size_t>(robot_->nv()), 0.0);
    } else {
      last_vel_result.joint_velocities = final_velocity;
      last_vel_result.solution.assign(
          final_velocity.data(), final_velocity.data() + final_velocity.size());
    }
    have_vel_result = true;
  }
  if (normalized_progress_enabled) {
    auto flatten = [](const auto &blocks) {
      std::vector<double> result;
      for (const auto &block : blocks) { result.push_back(block[0]); result.push_back(block[1]); }
      return result;
    };
    const auto before = flatten(target_block_merits_at(current_q));
    const auto after = flatten(target_block_merits_at(q));
    if (!normalized_pose_progress(before, after, runtime_config_)) {
      q = current_q;
      last_vel_result.status = SolverStatus::kNoProgress;
      last_vel_result.status_message = "normalized pose publication rejected regressive motion";
      last_vel_result.joint_velocities = Eigen::VectorXd::Zero(robot_->nv());
      last_vel_result.solution.assign(static_cast<size_t>(robot_->nv()), 0.0);
      have_vel_result = true;
    }
  }
  robot_->update_configuration(q);

  result.q_solution = q;
  result.iterations_used = steps_used;

  const auto &primary = resolved.front();
  primary.task->update(*robot_);
  const Eigen::VectorXd &final_error = primary.task->getError();
  if (final_error.size() == 3) {
    result.position_error = final_error.head<3>().norm();
    result.orientation_error = 0.0;
  } else if (final_error.size() >= 6) {
    result.position_error = final_error.head<3>().norm();
    result.orientation_error = final_error.tail<3>().norm();
  }

  if (primary.kind == PoseTaskKind::kFrame) {
    result.achieved_pose = robot_->get_frame_pose(
        static_cast<FrameTask *>(primary.task.get())->getFrameName());
  } else {
    result.achieved_pose = targets.front().target_pose;
  }

  if (have_vel_result) {
    if (last_vel_result.joint_velocities.size() == robot_->nv()) {
      last_vel_result.solution.assign(last_vel_result.joint_velocities.data(),
                                      last_vel_result.joint_velocities.data() +
                                          last_vel_result.joint_velocities.size());
    }
    auto saved_status = result.status;
    auto saved_msg = std::move(result.status_message);
    static_cast<VelocitySolverResult &>(result) = std::move(last_vel_result);
    if (saved_status == SolverStatus::kInvalidInput && !saved_msg.empty()) {
      result.status = saved_status;
      result.status_message = std::move(saved_msg);
    }
    if (!runtime_config_.enable_auto_task_layout) {
      bool saw_pose = false;
      bool saw_split = false;
      for (const auto &rt : resolved) {
        if (rt.kind != PoseTaskKind::kFrame) {
          continue;
        }
        const auto *frame_task = static_cast<const FrameTask *>(rt.task.get());
        const TaskType type = frame_task->getType();
        saw_pose = saw_pose || type == TaskType::FRAME_POSE;
        saw_split = saw_split || type == TaskType::FRAME_POSITION ||
                                type == TaskType::FRAME_ORIENTATION;
      }
      result.active_task_layout =
          (saw_pose && !saw_split) ? TaskLayout::kMerged : TaskLayout::kSplit;
    }
  } else if (result.status_message.empty()) {
    result.status = SolverStatus::kInvalidInput;
    result.status_message = "no solve step executed in solve_position_step";
  }
  const bool priority_infeasible_failure =
      priority_candidate_rejected && result.status == SolverStatus::kInfeasible;
  if (no_progress_exit && result.status != SolverStatus::kInvalidInput &&
      !(priority_candidate_rejected &&
        result.status == SolverStatus::kNumericalError)) {
    result.status = SolverStatus::kNoProgress;
    result.status_message =
        "solve_position_step exited due to no progress near active bounds/"
        "constraints";
  }
  if (collision_violated_flag_mts) {
    result.status = SolverStatus::kCollisionViolated;
    result.status_message =
        "solve_position_step (multi-target): no step could maintain collision "
        "min_distance; q_solution is the last safe configuration";
  }
  if (collision_constraint_.has_value() && collision_constraint_->enabled &&
      (result.stall_escape_count > 0 ||
       result.collision_rejection_count > 0 ||
       recovery_inside_collision_margin)) {
    // Only the comparison matters here: skip pairs the broadphase certifies
    // farther than the margin instead of an exact scan of every pair.
    if (collision_distance_below(
            q, collision_constraint_->min_distance - kCollisionTolerance)) {
      recovery_inside_collision_margin = true;
    }
  }
  if (recovery_inside_collision_margin &&
      result.status == SolverStatus::kSuccess) {
    result.status = SolverStatus::kNoProgress;
    result.status_message =
        "solve_position_step applied recovery motion inside collision margin";
  }
  if (!rejected_seed_primary && !recovery_inside_collision_margin &&
      !(priority_candidate_rejected &&
        result.status == SolverStatus::kNumericalError) &&
      should_report_position_recovery_success(
          result, current_q,
          stall_config_.dq_stall_eps * std::max(step_dt, 1e-9))) {
    result.status = SolverStatus::kSuccess;
    result.status_message =
        "solve_position_step applied constraint recovery motion";
  }
  // An endpoint rejected earlier by the same nonlinear priority guard is
  // still a priority-safe hold. Only promote that observed rejection when no
  // outer motion was accepted; preserve invalid/collision/numerical failures.
  if (direct_escape_priority_rejected &&
      (result.status == SolverStatus::kSuccess ||
       result.status == SolverStatus::kNoProgress ||
       result.status == SolverStatus::kInfeasible) &&
      pinocchio::difference(robot_->model(), current_q, q).squaredNorm() <=
          kPositionStepMeritMotionThreshold) {
    priority_candidate_rejected = true;
  }
  if (!rejected_seed_primary && priority_candidate_rejected &&
      result.status != SolverStatus::kInvalidInput &&
      result.status != SolverStatus::kNumericalError &&
      result.status != SolverStatus::kCollisionViolated) {
    const bool priority_hold =
        pinocchio::difference(robot_->model(), current_q, q).squaredNorm() <=
        kPositionStepMeritMotionThreshold;
    result.position_step_hold_active = priority_hold;
    result.status = priority_hold ? SolverStatus::kNoProgress
                                  : SolverStatus::kSuccess;
    result.status_message =
        priority_hold
            ? "solve_position_step held current configuration because no "
              "priority-safe candidate passed final constraint validation"
            : "solve_position_step decelerating before priority-safe hold";
  }
  double final_commanded_error = 0.0;
  double final_primary_combined_error =
      std::numeric_limits<double>::quiet_NaN();
  double final_primary_position_error = 0.0;
  double final_primary_orientation_error = 0.0;
  std::vector<double> final_target_merits;
  final_target_merits.reserve(resolved.size());
  std::vector<double> final_target_block_merits;
  final_target_block_merits.reserve(2 * resolved.size());
  for (std::size_t index = 0; index < resolved.size(); ++index) {
    const auto &resolved_target = resolved[index];
    resolved_target.task->update(*robot_);
    TaskType merit_task_type = TaskType::FRAME_POSE;
    if (resolved_target.kind == PoseTaskKind::kFrame) {
      merit_task_type = static_cast<const FrameTask *>(
                            resolved_target.task.get())
                            ->getType();
    }
    const auto block_merits = commanded_frame_block_merits(
        resolved_target.task->getError(), merit_task_type,
        targets[index].position_gain, targets[index].orientation_gain);
    const double target_merit = block_merits[0] + block_merits[1];
    final_commanded_error += target_merit;
    final_target_merits.push_back(target_merit);
    final_target_block_merits.push_back(block_merits[0]);
    final_target_block_merits.push_back(block_merits[1]);
    if (resolved_target.task->isActive() &&
        resolved_target.task->getPriority() ==
            highest_active_target_priority) {
      final_primary_combined_error =
          std::isfinite(final_primary_combined_error)
              ? std::max(final_primary_combined_error, target_merit)
              : target_merit;
      final_primary_position_error =
          std::max(final_primary_position_error, block_merits[0]);
      final_primary_orientation_error =
          std::max(final_primary_orientation_error, block_merits[1]);
    }
  }
  const double candidate_step_norm =
      result.q_solution.size() == current_q.size()
          ? pinocchio::difference(robot_->model(), current_q,
                                  result.q_solution)
                .norm()
          : std::numeric_limits<double>::quiet_NaN();
  int continuity_priority = position_step_weighted_retry_priority_.value_or(
      highest_active_target_priority);
  std::vector<int> active_target_priorities;
  active_target_priorities.reserve(resolved.size());
  for (const auto &resolved_target : resolved) {
    if (resolved_target.task->isActive()) {
      active_target_priorities.push_back(resolved_target.task->getPriority());
    }
  }
  std::sort(active_target_priorities.begin(), active_target_priorities.end());
  active_target_priorities.erase(
      std::unique(active_target_priorities.begin(),
                  active_target_priorities.end()),
      active_target_priorities.end());
  for (int priority : active_target_priorities) {
    if (position_step_weighted_retry_priority_.has_value() &&
        priority != *position_step_weighted_retry_priority_) continue;
    bool priority_unsatisfied = false;
    for (std::size_t index = 0; index < resolved.size(); ++index) {
      if (!resolved[index].task->isActive() ||
          resolved[index].task->getPriority() != priority) {
        continue;
      }
      priority_unsatisfied =
          priority_unsatisfied ||
          (normalized_progress_enabled
              ? std::max(normalized_pose_merit(initial_target_block_merits[2 * index], initial_target_block_merits[2 * index + 1], runtime_config_),
                         normalized_pose_merit(final_target_block_merits[2 * index], final_target_block_merits[2 * index + 1], runtime_config_)) > 0.0
              : std::max(initial_target_merits[index], final_target_merits[index]) >
                    kPositionStepSatisfiedMeritTolerance);
    }
    if (priority_unsatisfied) {
      continuity_priority = priority;
      break;
    }
  }
  double continuity_initial_merit = 0.0;
  double continuity_final_merit = 0.0;
  std::vector<double> continuity_initial_target_merits;
  std::vector<double> continuity_final_target_merits;
  std::vector<double> continuity_initial_block_merits;
  std::vector<double> continuity_final_block_merits;
  continuity_initial_block_merits.reserve(2 * resolved.size());
  continuity_final_block_merits.reserve(2 * resolved.size());
  for (std::size_t index = 0; index < resolved.size(); ++index) {
    if (!resolved[index].task->isActive() ||
        resolved[index].task->getPriority() != continuity_priority) {
      continue;
    }
    continuity_initial_merit += initial_target_merits[index];
    continuity_final_merit += final_target_merits[index];
    continuity_initial_target_merits.push_back(initial_target_merits[index]);
    continuity_final_target_merits.push_back(final_target_merits[index]);
    continuity_initial_block_merits.push_back(
        initial_target_block_merits[2 * index]);
    continuity_initial_block_merits.push_back(
        initial_target_block_merits[2 * index + 1]);
    continuity_final_block_merits.push_back(
        final_target_block_merits[2 * index]);
    continuity_final_block_merits.push_back(
        final_target_block_merits[2 * index + 1]);
  }
  if (normalized_progress_enabled) {
    continuity_initial_merit = 0.0; continuity_final_merit = 0.0;
    continuity_initial_block_merits = normalized_continuity_blocks(continuity_initial_block_merits, runtime_config_);
    continuity_final_block_merits = normalized_continuity_blocks(continuity_final_block_merits, runtime_config_);
    for (size_t i = 0; i < continuity_initial_target_merits.size(); ++i) {
      continuity_initial_target_merits[i] = continuity_initial_block_merits[2 * i];
      continuity_final_target_merits[i] = continuity_final_block_merits[2 * i];
      continuity_initial_merit += continuity_initial_target_merits[i];
      continuity_final_merit += continuity_final_target_merits[i];
    }
  }
  const bool held_non_improving_step =
      !rejected_seed_primary && !priority_candidate_rejected &&
      should_hold_position_step_for_continuity(
          result, current_q, continuity_initial_merit,
          continuity_final_merit, continuity_initial_target_merits,
          continuity_final_target_merits, continuity_initial_block_merits,
          continuity_final_block_merits, continuity_priority,
          candidate_step_norm,
          owns_position_step_continuity, collision_violated_flag_mts,
          step_torso_constraint.has_value() ||
              !build_priority_constraint_specs(step_dt).empty());
  if (held_non_improving_step) {
    const bool target_satisfied =
        continuity_initial_merit <= kPositionStepSatisfiedMeritTolerance;
    Eigen::VectorXd braking_q = current_q;
    const bool braking_to_hold = compute_position_step_continuity_brake(
        current_q, previous_applied_velocity, options, step_dt, braking_q);
    result.position_step_hold_active = !braking_to_hold;
    q = braking_to_hold ? std::move(braking_q) : current_q;
    robot_->update_configuration(q);
    result.q_solution = q;
    primary.task->update(*robot_);
    const Eigen::VectorXd &held_error = primary.task->getError();
    if (held_error.size() == 3) {
      result.position_error = held_error.head<3>().norm();
      result.orientation_error = 0.0;
    } else if (held_error.size() >= 6) {
      result.position_error = held_error.head<3>().norm();
      result.orientation_error = held_error.tail<3>().norm();
    }
    if (primary.kind == PoseTaskKind::kFrame) {
      result.achieved_pose = robot_->get_frame_pose(
          static_cast<FrameTask *>(primary.task.get())->getFrameName());
    } else {
      result.achieved_pose = targets.front().target_pose;
    }
    result.status = braking_to_hold
                        ? SolverStatus::kSuccess
                        : (target_satisfied ? SolverStatus::kSuccess
                                            : SolverStatus::kNoProgress);
    result.status_message =
        braking_to_hold
            ? "solve_position_step decelerating before continuity hold"
            : (target_satisfied
                   ? "solve_position_step held satisfied stationary target at "
                     "the current configuration"
                   : "solve_position_step held current configuration because "
                     "the nominal step did not reduce commanded task error");
    sync_position_result_applied_velocity(result, robot_->model(), current_q,
                                          step_dt);
    last_solution_dq_norm_ = result.joint_velocities.norm();
    if (!braking_to_hold && previous_dq_.size() == robot_->nv()) {
      previous_dq_.setZero();
    }
  }
  if (result.stall_escape_count > 0 || result.collision_rejection_count > 0 ||
      collision_violated_flag_mts || configuration_step_limited) {
    sync_position_result_applied_velocity(result, robot_->model(), current_q,
                                          step_dt);
  }
  if (!rejected_seed_primary && !priority_candidate_rejected && !held_non_improving_step &&
      should_hold_soft_infeasible_position_step(
          result, current_q, initial_primary_combined_error,
          final_primary_combined_error, final_primary_position_error,
          final_primary_orientation_error,
          collision_violated_flag_mts, recovery_inside_collision_margin)) {
    Eigen::VectorXd braking_q = current_q;
    const bool braking_to_hold = compute_position_step_continuity_brake(
        current_q, previous_applied_velocity, options, step_dt, braking_q);
    result.position_step_hold_active = !braking_to_hold;
    q = braking_to_hold ? std::move(braking_q) : current_q;
    robot_->update_configuration(q);
    result.q_solution = q;
    primary.task->update(*robot_);
    const Eigen::VectorXd &held_error = primary.task->getError();
    if (held_error.size() == 3) {
      result.position_error = held_error.head<3>().norm();
      result.orientation_error = 0.0;
    } else if (held_error.size() >= 6) {
      result.position_error = held_error.head<3>().norm();
      result.orientation_error = held_error.tail<3>().norm();
    }
    if (primary.kind == PoseTaskKind::kFrame) {
      result.achieved_pose = robot_->get_frame_pose(
          static_cast<FrameTask *>(primary.task.get())->getFrameName());
    } else {
      result.achieved_pose = targets.front().target_pose;
    }
    result.status = braking_to_hold ? SolverStatus::kSuccess
                                    : SolverStatus::kNoProgress;
    result.status_message = braking_to_hold
                                ? "solve_position_step decelerating before "
                                  "soft-infeasible continuity hold"
                                : "solve_position_step held current configuration "
                                  "because the primary SCALE task was "
                                  "soft-infeasible";
    sync_position_result_applied_velocity(result, robot_->model(), current_q,
                                          step_dt);
    last_solution_dq_norm_ = result.joint_velocities.norm();
    if (!braking_to_hold && previous_dq_.size() == robot_->nv()) {
      previous_dq_.setZero();
    }
  }

  sync_position_result_applied_velocity(result, robot_->model(), current_q,
                                        step_dt);
  const bool com_rows_rejected =
      acceleration_limits_enabled_ && com_constraint_.has_value() &&
      com_constraint_->enabled &&
      (!final_outer_com_constraints_satisfied ||
       !position_step_final_com_acceptable(
           *robot_, dt_, step_dt, current_q, result.q_solution,
           10.0 * std::min(constraint_tolerance_, kOuterComProjectionEpsilon),
           [&]() { return compute_com_constraint(); }));
  const bool seed_corridor_rejected =
      !position_step_seed_corridor_acceptable(result.q_solution);
  if (seed_corridor_rejected || com_rows_rejected) {
    result.q_solution = current_q;
    result.status = SolverStatus::kInfeasible;
    result.status_message = com_rows_rejected
        ? "position command violated its original CoM velocity rows"
        : "position command exceeded its seed corridor";
    result.position_step_hold_active = true;
    result.stall_escape_count = 0;
    sync_position_result_applied_velocity(result, robot_->model(), current_q,
                                          step_dt);
    robot_->update_configuration(current_q);
  }
  if (seed_corridor_rejected || com_rows_rejected ||
      !enforce_final_position_step_centroidal_candidate(
          current_q, options.current_joint_velocity, step_dt, result)) {
    q = current_q;
    primary.task->update(*robot_);
    const Eigen::VectorXd &held_error = primary.task->getError();
    if (held_error.size() == 3) {
      result.position_error = held_error.head<3>().norm();
      result.orientation_error = 0.0;
    } else if (held_error.size() >= 6) {
      result.position_error = held_error.head<3>().norm();
      result.orientation_error = held_error.tail<3>().norm();
    }
    if (primary.kind == PoseTaskKind::kFrame) {
      result.achieved_pose = robot_->get_frame_pose(
          static_cast<FrameTask *>(primary.task.get())->getFrameName());
    } else {
      result.achieved_pose = targets.front().target_pose;
    }
    last_solution_dq_norm_ = 0.0;
  }
  if (rejected_seed_primary) {
    retain_failed_primary_metadata(*rejected_seed_primary, result);
  }
  bool rejected_priority_acceleration_command = false;
  if (priority_candidate_rejected && acceleration_limits_enabled_) {
    const Eigen::VectorXd applied_velocity = pinocchio::difference(
        robot_->model(), current_q, result.q_solution) / step_dt;
    bool acceleration_feasible =
        applied_velocity.size() == robot_->nv() && applied_velocity.allFinite() &&
        previous_applied_velocity.size() == robot_->nv() &&
        previous_applied_velocity.allFinite() &&
        acceleration_limits_.size() == robot_->nv() &&
        acceleration_limits_.allFinite();
    for (int index = 0; acceleration_feasible && index < robot_->nv(); ++index) {
      const double velocity_step =
          acceleration_velocity_step(acceleration_limits_[index], step_dt);
      const double tolerance = acceleration_velocity_comparison_tolerance(
          previous_applied_velocity[index], applied_velocity[index],
          velocity_step);
      acceleration_feasible = std::isfinite(velocity_step) &&
          velocity_step >= 0.0 &&
          std::abs(applied_velocity[index] - previous_applied_velocity[index]) <=
              velocity_step + tolerance;
    }
    if (!acceleration_feasible) {
      // No priority-safe candidate was accepted. The last configuration is
      // diagnostic; its zero difference is not an acceleration-feasible stop.
      rejected_priority_acceleration_command = true;
      q = current_q;
      result.q_solution = current_q;
      if (priority_infeasible_failure) {
        result.status = SolverStatus::kInfeasible;
      } else if (result.status != SolverStatus::kInfeasible) {
        result.status = SolverStatus::kNumericalError;
      }
      result.status_message =
          "no validated acceleration-feasible priority command";
      result.position_step_hold_active = true;
      result.stall_escape_count = 0;
      sync_position_result_applied_velocity(result, robot_->model(), current_q,
                                            step_dt);
      robot_->update_configuration(current_q);
      primary.task->update(*robot_);
      const Eigen::VectorXd &held_error = primary.task->getError();
      if (held_error.size() == 3) {
        result.position_error = held_error.head<3>().norm();
        result.orientation_error = 0.0;
      } else if (held_error.size() >= 6) {
        result.position_error = held_error.head<3>().norm();
        result.orientation_error = held_error.tail<3>().norm();
      }
      if (primary.kind == PoseTaskKind::kFrame) {
        result.achieved_pose = robot_->get_frame_pose(
            static_cast<FrameTask *>(primary.task.get())->getFrameName());
      }
      last_solution_dq_norm_ = 0.0;
    }
  }
  if (acceleration_limits_enabled_) {
    const bool accepted_command =
        !rejected_priority_acceleration_command &&
        result.joint_velocities.size() == robot_->nv() &&
        (result.status == SolverStatus::kSuccess ||
         result.status == SolverStatus::kNoProgress);
    previous_dq_ = accepted_command ? result.joint_velocities
                                   : previous_applied_velocity;
  }

  if (position_ik_debug_) {
    std::cout << "[embodik][IKDebug] final retry gate: status=" << static_cast<int>(result.status)
              << " hold=" << result.position_step_hold_active << " have_velocity=" << have_vel_result
              << " reported_scale=" << (result.task_scales.empty() ? -2.0 : result.task_scales.front())
              << std::endl;
  }
  int maximum_retry_target_priority = std::numeric_limits<int>::min();
  for (const auto &target : resolved)
    if (target.task->isActive()) maximum_retry_target_priority =
        std::max(maximum_retry_target_priority, target.task->getPriority());
  if (auto retry = attempt_best_effort_posture_position_step_retry(
          current_q, options, step_dt, maximum_retry_target_priority, result,
          [&](const PositionStepOptions &retry_options) {
            return solve_position_step(current_q, targets, retry_options);
          }); retry.has_value()) return *retry;

  // Backend success is not an accepted finite command. An explicitly enabled
  // weighted fallback can supply a different realization after nonlinear
  // rejection, even when the nominal linear MIN_ERROR hierarchy succeeded.
  // Restrict this retry to Cartesian MIN_ERROR requests; a strict SCALE request
  // must not acquire a new implicit primary-mode conversion.
  const bool finite_command_rejected =
      result.status == SolverStatus::kCollisionViolated ||
      result.status == SolverStatus::kInfeasible ||
      result.status == SolverStatus::kNumericalError ||
      ((result.status == SolverStatus::kNoProgress ||
        (result.status == SolverStatus::kSuccess && options.per_target_priority_budgets)) &&
       (!result.position_step_hold_active || priority_candidate_rejected ||
        options.per_target_priority_budgets) &&
       result.q_solution.size() == current_q.size() && result.q_solution.allFinite() &&
       (result.q_solution - current_q).norm() <=
           stall_config_.dq_stall_eps * std::max(step_dt, 1e-9));
  const bool cartesian_min_error_only = std::all_of(
      tasks_.begin(), tasks_.end(), [](const auto &task) {
        if (!task || !task->isActive() || task->getWeight() <= 0.0 ||
            task->getType() == TaskType::POSTURE) return true;
        return dynamic_cast<const FrameTask *>(task.get()) != nullptr &&
               task->getSolveMode() == TaskSolveMode::kMinError;
      });
  if (!position_step_weighted_retry_active_ && runtime_config_.weighted_fallback_enabled &&
      finite_command_rejected && cartesian_min_error_only &&
      !acceleration_limits_enabled_ && !has_contact_frames() &&
      !has_active_velocity_centroidal_hard_constraints() &&
      result.q_solution.size() == current_q.size() && result.q_solution.allFinite()) {
    int recovery_priority = highest_active_target_priority;
    if (can_refine_individual_budgets) {
      const auto seed_blocks = target_block_merits_at(current_q);
      for (int priority : active_target_priorities) {
        bool satisfied = true;
        for (std::size_t i = 0; i < resolved.size(); ++i) {
          if (!resolved[i].task->isActive() || resolved[i].task->getPriority() != priority)
            continue;
          const double tolerances[2] = {targets[i].priority_position_tolerance,
                                        targets[i].priority_orientation_tolerance};
          for (int block = 0; block < 2; ++block) {
            const double tolerance =
                std::isfinite(tolerances[block]) && tolerances[block] > 0.0
                    ? tolerances[block] : kPositionStepSatisfiedMeritTolerance;
            satisfied &= seed_blocks[i][block] <= tolerance + 1e-9;
          }
        }
        if (!satisfied) {
          recovery_priority = priority;
          break;
        }
      }
    }
    const auto primary_merit = [&](const Eigen::VectorXd &configuration) {
      const auto blocks = target_block_merits_at(configuration);
      double merit = 0.0;
      for (std::size_t index = 0; index < resolved.size(); ++index)
        if (resolved[index].task->isActive() &&
            resolved[index].task->getPriority() == recovery_priority)
          merit += blocks[index][0] + blocks[index][1];
      return merit;
    };
    const double baseline = primary_merit(current_q);
    if (std::isfinite(baseline) &&
        (result.status != SolverStatus::kSuccess ||
         recovery_priority > highest_active_target_priority) &&
        (result.status != SolverStatus::kNoProgress ||
         !result.position_step_hold_active || priority_candidate_rejected ||
         recovery_priority > highest_active_target_priority) &&
        baseline > std::max(1e-8, options.no_progress_error_tolerance)) {
      const auto snapshot = capture_position_step_mutable_state();
      ScopedPositionStepValueRestore restore_weighted(position_step_weighted_retry_active_);
      position_step_weighted_retry_active_ = true;
      ScopedPositionStepValueRestore restore_recovery_priority(position_step_weighted_retry_priority_);
      if (recovery_priority > highest_active_target_priority)
        position_step_weighted_retry_priority_ = recovery_priority;
      auto retry_options = options;
      retry_options.allow_best_effort_posture_retry = false;
      PositionIKResult retry;
      try {
        retry = solve_position_step(current_q, targets, retry_options);
      } catch (...) {
        restore_position_step_mutable_state(snapshot);
        robot_->update_configuration(current_q);
        throw;
      }
      // A weighted trial can seed different finite-budget correction rows.
      // The final accepted realization may then be nominal. Its validated
      // status and actual task progress, not the final backend label, decide
      // admission; retain that backend's truthful recovery diagnostics.
      const bool accepted =
          (retry.status == SolverStatus::kSuccess || retry.status == SolverStatus::kNoProgress) &&
          retry.q_solution.size() == current_q.size() && retry.q_solution.allFinite() &&
          (retry.q_solution - current_q).norm() >
              stall_config_.dq_stall_eps * std::max(step_dt, 1e-9) &&
          (!position_step_weighted_retry_priority_.has_value() ||
           priority_candidate_acceptable(target_block_merits_at(current_q),
                                         target_block_merits_at(retry.q_solution))) &&
          primary_merit(retry.q_solution) < baseline - 1e-8;
      if (accepted) {
        retry.status_message = "validated finite MIN_ERROR recovery after weighted trial";
        return retry;
      }
      restore_position_step_mutable_state(snapshot);
      robot_->update_configuration(current_q);
    }
  }

  // Nominal SCALE processing can fail final priority or collision guards even
  // when its backend already used MIN_ERROR. An explicit primary-mode retry
  // rebuilds the complete adapter; backend mode/scale labels do not certify it
  // was tried. The helper requires permission, an unchanged command state,
  // requested SCALE tasks, nonzero validated progress and bounded recursion.
  const bool final_execution_rejected =
      (result.position_step_hold_active && result.status == SolverStatus::kNoProgress) ||
      result.status == SolverStatus::kCollisionViolated;
  if (!acceleration_limits_enabled_ && final_execution_rejected && have_vel_result) {
    if (auto retry = attempt_min_error_position_step_retry(
            current_q, options, step_dt, have_vel_result, result, result.q_solution,
            [&resolved](std::vector<std::pair<Task *, TaskSolveMode>> *saved_modes) {
              return flip_primary_scale_tasks_to_min_error(resolved, saved_modes);
            },
            [&]() { return solve_position_step(current_q, targets, options); }, true);
        retry.has_value()) return *retry;
  }

  // In teleop-style loops (max_steps=1), stall handling must accumulate across
  // successive solve_position_step calls based on *applied* motion, not only
  // raw QP status.  This post-step update prevents success/no-progress
  // oscillations from resetting the consecutive stall counter.
  if (stall_handler_enabled()) {
    if (held_non_improving_step) {
      stall_state_.consecutive_stall_steps = 0;
    } else {
      const double applied_step_norm = (result.q_solution - current_q).norm();
      const double applied_step_eps =
          stall_config_.dq_stall_eps * std::max(step_dt, 1e-9);
      if (applied_step_norm < applied_step_eps) {
        stall_state_.consecutive_stall_steps++;
        stall_state_.total_stall_steps++;
      } else {
        stall_state_.consecutive_stall_steps = 0;
      }
    }
  }

  return result;
}

PositionIKResult KinematicsSolver::solve_position_in_tcp(
    const Eigen::VectorXd &seed_q, const Eigen::Matrix4d &relative_target,
    const std::string &frame_name, const PositionIKOptions &options) {

  // Set robot to seed configuration
  robot_->update_configuration(seed_q);

  // Get current TCP pose
  Eigen::Matrix4d current_tcp_pose = robot_->get_frame_pose(frame_name);

  // Calculate target in base frame
  Eigen::Matrix4d target_pose = current_tcp_pose * relative_target;

  // Use regular position IK solver
  return solve_position(seed_q, target_pose, frame_name, options);
}


} // namespace embodik
