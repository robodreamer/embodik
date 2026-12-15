/*
 * Copyright 2025-2026 Andy Park <andypark.purdue@gmail.com>
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <embodik/ik_baseline.hpp>
#include <embodik/types.hpp>
#include <embodik/weighted_advisor.hpp>
#include <pinocchio/spatial/se3.hpp>

namespace nb = nanobind;
namespace eik = embodik;

#ifndef EMBODIK_VERSION
#define EMBODIK_VERSION "unknown"
#endif

// Forward declarations for sub-module bindings
void bind_optimization(nb::module_ &m);
void bind_robot_model(nb::module_ &m);
void bind_tasks(nb::module_ &m);
void bind_kinematics_solver(nb::module_ &m);
void bind_pose_metrics(nb::module_ &m);
void bind_acceleration_solver(nb::module_ &m);
void bind_cartesian_corridor_recovery(nb::module_ &m);

NB_MODULE(_embodik_impl, m) {
  m.doc() = "embodiK: High-performance inverse kinematics with Pinocchio";
  using nb::literals::operator""_a;

  // Enums
  nb::enum_<eik::SolverStatus>(m, "SolverStatus",
                               "Status codes for embodiK baseline")
      .value("SUCCESS", eik::SolverStatus::kSuccess)
      .value("INVALID_INPUT", eik::SolverStatus::kInvalidInput)
      .value("NUMERICAL_ERROR", eik::SolverStatus::kNumericalError)
      .value("SHAPE_MISMATCH", eik::SolverStatus::kShapeMismatch)
      .value("EMPTY_PROBLEM", eik::SolverStatus::kEmptyProblem)
      .value("CONSTRAINT_BOUNDS_MISMATCH",
             eik::SolverStatus::kConstraintBoundsMismatch)
      .value("NON_FINITE_INPUT", eik::SolverStatus::kNonFiniteInput)
      .value("INFEASIBLE", eik::SolverStatus::kInfeasible)
      .value("NO_PROGRESS", eik::SolverStatus::kNoProgress)
      .value("COLLISION_VIOLATED", eik::SolverStatus::kCollisionViolated);

  nb::enum_<eik::CollisionTuningMode>(
      m, "CollisionTuningMode",
      "High-level collision tuning presets for speed/accuracy tradeoffs")
      .value("PRECISE", eik::CollisionTuningMode::kPrecise)
      .value("BALANCED", eik::CollisionTuningMode::kBalanced)
      .value("SPEED", eik::CollisionTuningMode::kSpeed);

  nb::enum_<eik::TaskLayout>(m, "TaskLayout")
      .value("SPLIT", eik::TaskLayout::kSplit)
      .value("MERGED", eik::TaskLayout::kMerged)
      .export_values();

  nb::enum_<eik::SolverRecoveryStage>(m, "SolverRecoveryStage")
      .value("PRIORITIZED", eik::SolverRecoveryStage::kPrioritized)
      .value("WEIGHTED_FALLBACK",
             eik::SolverRecoveryStage::kWeightedFallback)
      .export_values();

  // Types
  nb::class_<eik::BasicSolverConfig>(m, "BasicSolverConfig",
                                     "Basic configuration for solver")
      .def(nb::init<>())
      .def_rw("epsilon", &eik::BasicSolverConfig::epsilon)
      .def_rw("iteration_limit", &eik::BasicSolverConfig::iteration_limit)
      .def_rw("regularization", &eik::BasicSolverConfig::regularization);

  nb::class_<eik::RegularizedInverseConfig>(m, "RegularizedInverseConfig")
      .def(nb::init<>())
      .def_rw("epsilon", &eik::RegularizedInverseConfig::epsilon)
      .def_rw("regularization_factor", &eik::RegularizedInverseConfig::regularization_factor);

  nb::class_<eik::VelocitySolverConfig>(m, "VelocitySolverConfig")
      .def(nb::init<>())
      .def_rw("epsilon", &eik::VelocitySolverConfig::epsilon)
      .def_rw("precision_threshold", &eik::VelocitySolverConfig::precision_threshold)
      .def_rw("iteration_limit", &eik::VelocitySolverConfig::iteration_limit)
      .def_rw("magnitude_limit", &eik::VelocitySolverConfig::magnitude_limit)
      .def_rw("stall_detection_count", &eik::VelocitySolverConfig::stall_detection_count)
      .def_rw("regularization_config", &eik::VelocitySolverConfig::regularization_config)
      .def_rw("refine_partial_scale", &eik::VelocitySolverConfig::refine_partial_scale);

  nb::class_<eik::ObjectiveSolveConfig>(m, "ObjectiveSolveConfig")
      .def(nb::init<>())
      .def_rw("priority", &eik::ObjectiveSolveConfig::priority)
      .def_rw("solve_mode", &eik::ObjectiveSolveConfig::solve_mode)
      .def_rw("allow_min_error_fallback", &eik::ObjectiveSolveConfig::allow_min_error_fallback)
      .def_rw("use_goal_directed_limit_clamp", &eik::ObjectiveSolveConfig::use_goal_directed_limit_clamp);

  nb::class_<eik::VelocityProblemTrace>(m, "VelocityProblemTrace")
      .def(nb::init<>())
      .def_rw("seed_q", &eik::VelocityProblemTrace::seed_q)
      .def_rw("validation_dt", &eik::VelocityProblemTrace::validation_dt)
      .def_rw("constraint_matrix", &eik::VelocityProblemTrace::constraint_matrix)
      .def_rw("constraint_row_families", &eik::VelocityProblemTrace::constraint_row_families)
      .def_rw("lower_bounds", &eik::VelocityProblemTrace::lower_bounds)
      .def_rw("upper_bounds", &eik::VelocityProblemTrace::upper_bounds)
      .def_rw("maximum_softening_factors", &eik::VelocityProblemTrace::maximum_softening_factors)
      .def_rw("objective_goals", &eik::VelocityProblemTrace::objective_goals)
      .def_rw("objective_jacobians", &eik::VelocityProblemTrace::objective_jacobians)
      .def_rw("objective_configs", &eik::VelocityProblemTrace::objective_configs)
      .def_rw("solver_config", &eik::VelocityProblemTrace::solver_config)
      .def_rw("backend_column_scale", &eik::VelocityProblemTrace::backend_column_scale)
      .def_rw("stationary_primary", &eik::VelocityProblemTrace::stationary_primary)
      .def_rw("validate_primary_range", &eik::VelocityProblemTrace::validate_primary_range)
      .def_rw("active_task_names", &eik::VelocityProblemTrace::active_task_names)
      .def_rw("active_task_priorities", &eik::VelocityProblemTrace::active_task_priorities)
      .def_rw("backend_solution", &eik::VelocityProblemTrace::backend_solution)
      .def_rw("backend_status", &eik::VelocityProblemTrace::backend_status)
      .def_rw("backend_status_message", &eik::VelocityProblemTrace::backend_status_message)
      .def_rw("returned_velocity", &eik::VelocityProblemTrace::returned_velocity)
      .def_rw("returned_status", &eik::VelocityProblemTrace::returned_status)
      .def_rw("returned_status_message", &eik::VelocityProblemTrace::returned_status_message);

  nb::class_<eik::PriorityCandidateTrace>(m, "PriorityCandidateTrace")
      .def(nb::init<>())
      .def_rw("before_q", &eik::PriorityCandidateTrace::before_q)
      .def_rw("proposed_q", &eik::PriorityCandidateTrace::proposed_q)
      .def_rw("baseline_block_merits", &eik::PriorityCandidateTrace::baseline_block_merits)
      .def_rw("proposed_block_merits", &eik::PriorityCandidateTrace::proposed_block_merits)
      .def_rw("task_names", &eik::PriorityCandidateTrace::task_names)
      .def_rw("task_priorities", &eik::PriorityCandidateTrace::task_priorities)
      .def_rw("accepted_fraction", &eik::PriorityCandidateTrace::accepted_fraction);

  nb::class_<eik::ContinuityDecisionTrace>(m, "ContinuityDecisionTrace")
      .def(nb::init<>())
      .def_rw("seed_q", &eik::ContinuityDecisionTrace::seed_q)
      .def_rw("candidate_q", &eik::ContinuityDecisionTrace::candidate_q)
      .def_rw("initial_merit", &eik::ContinuityDecisionTrace::initial_merit)
      .def_rw("final_merit", &eik::ContinuityDecisionTrace::final_merit)
      .def_rw("configuration_step_norm", &eik::ContinuityDecisionTrace::configuration_step_norm)
      .def_rw("initial_block_merits", &eik::ContinuityDecisionTrace::initial_block_merits)
      .def_rw("final_block_merits", &eik::ContinuityDecisionTrace::final_block_merits)
      .def_rw("merit_priority", &eik::ContinuityDecisionTrace::merit_priority)
      .def_rw("window_samples_before", &eik::ContinuityDecisionTrace::window_samples_before)
      .def_rw("direction_reversals_before", &eik::ContinuityDecisionTrace::direction_reversals_before)
      .def_rw("was_holding", &eik::ContinuityDecisionTrace::was_holding)
      .def_rw("held", &eik::ContinuityDecisionTrace::held)
      .def_rw("reason", &eik::ContinuityDecisionTrace::reason);

  nb::class_<eik::EscapeCandidateTrace>(m, "EscapeCandidateTrace")
      .def(nb::init<>())
      .def_rw("step_origin", &eik::EscapeCandidateTrace::step_origin)
      .def_rw("escape_origin", &eik::EscapeCandidateTrace::escape_origin)
      .def_rw("command_origin", &eik::EscapeCandidateTrace::command_origin)
      .def_rw("proposed_delta", &eik::EscapeCandidateTrace::proposed_delta)
      .def_rw("integration_dt", &eik::EscapeCandidateTrace::integration_dt)
      .def_rw("candidate_constructed", &eik::EscapeCandidateTrace::candidate_constructed)
      .def_rw("candidate_q", &eik::EscapeCandidateTrace::candidate_q)
      .def_rw("accepted", &eik::EscapeCandidateTrace::accepted)
      .def_rw("first_rejection_family", &eik::EscapeCandidateTrace::first_rejection_family)
      .def_rw("nominal_problem_count", &eik::EscapeCandidateTrace::nominal_problem_count);

  nb::class_<eik::SolverProblemTrace>(m, "SolverProblemTrace")
      .def(nb::init<>())
      .def_rw("velocity_problems", &eik::SolverProblemTrace::velocity_problems)
      .def_rw("priority_candidates", &eik::SolverProblemTrace::priority_candidates)
      .def_rw("continuity_decisions", &eik::SolverProblemTrace::continuity_decisions)
      .def_rw("escape_candidates", &eik::SolverProblemTrace::escape_candidates)
      .def_rw("position_result_q", &eik::SolverProblemTrace::position_result_q)
      .def_rw("position_status", &eik::SolverProblemTrace::position_status)
      .def_rw("position_status_message", &eik::SolverProblemTrace::position_status_message)
      .def_rw("position_hold_active", &eik::SolverProblemTrace::position_hold_active);

  m.def("replay_velocity_problem", [](const eik::VelocityProblemTrace &trace) {
    return eik::solveHierarchicalLinearSystemEigen(
        trace.objective_goals, {}, trace.objective_jacobians,
        trace.constraint_matrix, trace.lower_bounds, trace.upper_bounds,
        trace.solver_config, trace.objective_configs,
        trace.maximum_softening_factors.size() ? &trace.maximum_softening_factors : nullptr,
        eik::detail::HierarchicalLinearSolverExecutionOptions{
            eik::detail::HierarchicalLinearSolverPolicy::kLegacyVelocity,
            0.0, false, &trace.stationary_primary, trace.validate_primary_range});
  }, nb::arg("trace"),
     "Replay the nominal hierarchical backend only, in recorded backend coordinates; "
     "adapter recovery, contact projection and integration are not replayed.");

  nb::class_<eik::JointConfiguration>(m, "JointConfiguration",
                                      "Joint positions container")
      .def(nb::init<>())
      .def_rw("positions", &eik::JointConfiguration::positions);

  nb::class_<eik::SolverResult>(m, "SolverResult", "Result from IK solve step")
      .def_ro("solution", &eik::SolverResult::solution)
      .def_ro("status", &eik::SolverResult::status)
      .def_ro("computation_time_ms", &eik::SolverResult::computation_time_ms)
      .def_ro("iterations", &eik::SolverResult::iterations)
      .def_ro("final_error", &eik::SolverResult::final_error)
      .def_ro("task_scales", &eik::SolverResult::task_scales)
      .def_ro("task_errors", &eik::SolverResult::task_errors)
      .def_ro("task_modes_effective", &eik::SolverResult::task_modes_effective)
      .def_ro("task_used_fallback", &eik::SolverResult::task_used_fallback)
      .def_ro("status_message", &eik::SolverResult::status_message)
      .def_ro("condition_number", &eik::SolverResult::condition_number);

  nb::class_<eik::VelocitySolverResult, eik::SolverResult>(
      m, "VelocitySolverResult", "Extended result for velocity-level solving")
      .def_ro("saturated_joints", &eik::VelocitySolverResult::saturated_joints)
      .def_ro("limits_applied", &eik::VelocitySolverResult::limits_applied)
      .def_prop_ro(
          "joint_velocities",
          [](const eik::VelocitySolverResult &r) { return r.joint_velocities; })
      .def_ro("pinocchio_kinematics_time_ms",
              &eik::VelocitySolverResult::pinocchio_kinematics_time_ms,
              "Time spent in Pinocchio forward kinematics (ms)")
      .def_ro("collision_constraint_time_ms",
              &eik::VelocitySolverResult::collision_constraint_time_ms,
              "Time spent evaluating collision distances/constraints (ms)")
      .def_ro("task_update_time_ms",
              &eik::VelocitySolverResult::task_update_time_ms,
              "Time spent updating tasks (Jacobian computation) (ms)")
      .def_ro("solver_computation_time_ms",
              &eik::VelocitySolverResult::solver_computation_time_ms,
              "Time spent in core solver computation (ms)")
      .def_ro("constraint_setup_time_ms",
              &eik::VelocitySolverResult::constraint_setup_time_ms,
              "Time spent setting up constraint matrices (ms)")
      .def_ro("collision_pairs_considered",
              &eik::VelocitySolverResult::collision_pairs_considered,
              "Number of collision pairs considered this solve")
      .def_ro("collision_exact_distance_queries",
              &eik::VelocitySolverResult::collision_exact_distance_queries,
              "Number of exact collision distance queries this solve")
      .def_ro("collision_bound_culled_pairs",
              &eik::VelocitySolverResult::collision_bound_culled_pairs,
              "Number of pairs culled by conservative bounds this solve")
      .def_ro("collision_budget_exhausted",
              &eik::VelocitySolverResult::collision_budget_exhausted,
              "Whether the collision refinement budget was exhausted")
      .def_ro("collision_sphere_culled_pairs",
              &eik::VelocitySolverResult::collision_sphere_culled_pairs,
              "Number of collision pairs culled by sphere broadphase")
      .def_ro("weighted_advisory_available",
              &eik::VelocitySolverResult::weighted_advisory_available,
              "Whether constrained weighted-advisor diagnostics are available")
      .def_ro("weighted_fallback_used",
              &eik::VelocitySolverResult::weighted_fallback_used,
              "Whether the constrained weighted fallback replaced the "
              "prioritized solver output")
      .def_ro("weighted_advisory_v_norm",
              &eik::VelocitySolverResult::weighted_advisory_v_norm,
              "Norm of the constrained weighted-advisor velocity")
      .def_ro("weighted_advisory_pos_task_error_norm",
              &eik::VelocitySolverResult::weighted_advisory_pos_task_error_norm,
              "Position residual norm from the read-only weighted advisor")
      .def_ro("weighted_advisory_ori_task_error_norm",
              &eik::VelocitySolverResult::weighted_advisory_ori_task_error_norm,
              "Orientation residual norm from the read-only weighted advisor")
      .def_ro("weighted_advisory_condition_number",
              &eik::VelocitySolverResult::weighted_advisory_condition_number,
              "Condition number from the read-only weighted advisor")
      .def_ro("advisor_position_weight_scale_current",
              &eik::VelocitySolverResult::advisor_position_weight_scale_current,
              "Current advisor position-weight scale")
      .def_ro("advisor_scale_adapt_active",
              &eik::VelocitySolverResult::advisor_scale_adapt_active,
              "Whether advisor-scale PI updated this solve")
      .def_ro("active_task_layout",
              &eik::VelocitySolverResult::active_task_layout,
              "Active TaskLayout selected by the optional auto-switcher")
      .def_ro("recovery_stage", &eik::VelocitySolverResult::recovery_stage,
              "Recovery stage that supplied the accepted velocity")
      .def_ro("binding_score", &eik::VelocitySolverResult::binding_score,
              "Binding score used by the optional auto-switcher")
      .def_ro("preferred_lock_attempted",
              &eik::VelocitySolverResult::preferred_lock_attempted)
      .def_ro("preferred_lock_used",
              &eik::VelocitySolverResult::preferred_lock_used)
      .def_ro("preferred_lock_fallback_used",
              &eik::VelocitySolverResult::preferred_lock_fallback_used)
      .def_ro("preferred_lock_candidate_status",
              &eik::VelocitySolverResult::preferred_lock_candidate_status)
      .def_ro("preferred_lock_candidate_position_error",
              &eik::VelocitySolverResult::
                  preferred_lock_candidate_position_error)
      .def_ro("preferred_lock_candidate_orientation_error",
              &eik::VelocitySolverResult::
                  preferred_lock_candidate_orientation_error)
      .def_ro("preferred_lock_candidate_step_norm",
              &eik::VelocitySolverResult::preferred_lock_candidate_step_norm)
      .def_ro("preferred_lock_candidate_time_ms",
              &eik::VelocitySolverResult::preferred_lock_candidate_time_ms);

  nb::class_<eik::VelocityBoxHeadroomPolicy>(
      m, "VelocityBoxHeadroomPolicy",
      "Shared velocity-box minimum-headroom policy")
      .def(nb::init<>())
      .def_rw("enabled", &eik::VelocityBoxHeadroomPolicy::enabled,
              "Enable minimum velocity headroom away from nearby limits")
      .def_rw("fraction", &eik::VelocityBoxHeadroomPolicy::fraction,
              "Fraction in [0, 1] of velocity limit used as minimum headroom")
      .def_rw("activation_margin",
              &eik::VelocityBoxHeadroomPolicy::activation_margin,
              "Position-margin threshold above which headroom can be injected");

  nb::class_<eik::TorsoPoseConstraintOptions>(
      m, "TorsoPoseConstraintOptions",
      "Optional torso orientation tracking and 6D torso pose bounds for "
      "position IK")
      .def(nb::init<>())
      .def_rw("enabled", &eik::TorsoPoseConstraintOptions::enabled,
              "Enable torso secondary objective/constraints")
      .def_rw("frame_name", &eik::TorsoPoseConstraintOptions::frame_name,
              "Torso frame name")
      .def_prop_rw(
          "target_orientation",
          [](const eik::TorsoPoseConstraintOptions &opt) -> nb::object {
            if (opt.target_orientation.has_value()) {
              return nb::cast(opt.target_orientation.value());
            }
            return nb::none();
          },
          [](eik::TorsoPoseConstraintOptions &opt, nb::object obj) {
            if (!obj.is_none()) {
              opt.target_orientation = nb::cast<Eigen::Matrix3d>(obj);
            } else {
              opt.target_orientation.reset();
            }
          },
          "Optional torso target orientation (3x3 rotation matrix). "
          "None => seed torso orientation")
      .def_rw("orientation_mask",
              &eik::TorsoPoseConstraintOptions::orientation_mask,
              "Orientation mask [roll, pitch, yaw] in radians "
              "(1=enabled, 0=disabled)")
      .def_rw("orientation_gain",
              &eik::TorsoPoseConstraintOptions::orientation_gain,
              "Secondary torso orientation objective gain")
      .def_prop_rw(
          "pose_bounds_reference_pose",
          [](const eik::TorsoPoseConstraintOptions &opt) -> nb::object {
            if (opt.pose_bounds_reference_pose.has_value()) {
              return nb::cast(opt.pose_bounds_reference_pose.value());
            }
            return nb::none();
          },
          [](eik::TorsoPoseConstraintOptions &opt, nb::object obj) {
            if (!obj.is_none()) {
              opt.pose_bounds_reference_pose =
                  nb::cast<Eigen::Matrix4d>(obj);
            } else {
              opt.pose_bounds_reference_pose.reset();
            }
          },
          "Optional 4x4 homogeneous torso reference for pose bounds only. "
          "None => use torso frame at seed_q. Fixed for all inner iterations; "
          "use in teleop to anchor bounds to session start (not each tick's seed).")
      .def_prop_rw(
          "pose_lower_bounds",
          [](const eik::TorsoPoseConstraintOptions &opt) -> nb::object {
            if (opt.pose_lower_bounds.has_value()) {
              return nb::cast(opt.pose_lower_bounds.value());
            }
            return nb::none();
          },
          [](eik::TorsoPoseConstraintOptions &opt, nb::object obj) {
            if (!obj.is_none()) {
              opt.pose_lower_bounds = nb::cast<Eigen::VectorXd>(obj);
            } else {
              opt.pose_lower_bounds.reset();
            }
          },
          "Optional 6D lower torso pose bounds vs pose reference (see "
          "pose_bounds_reference_pose). Order/units: "
          "[x,y,z,rx,ry,rz] = [m,m,m,rad,rad,rad]")
      .def_prop_rw(
          "pose_upper_bounds",
          [](const eik::TorsoPoseConstraintOptions &opt) -> nb::object {
            if (opt.pose_upper_bounds.has_value()) {
              return nb::cast(opt.pose_upper_bounds.value());
            }
            return nb::none();
          },
          [](eik::TorsoPoseConstraintOptions &opt, nb::object obj) {
            if (!obj.is_none()) {
              opt.pose_upper_bounds = nb::cast<Eigen::VectorXd>(obj);
            } else {
              opt.pose_upper_bounds.reset();
            }
          },
          "Optional 6D upper torso pose bounds vs pose reference (see "
          "pose_bounds_reference_pose). Order/units: "
          "[x,y,z,rx,ry,rz] = [m,m,m,rad,rad,rad]")
      .def_rw("pose_axis_mask", &eik::TorsoPoseConstraintOptions::pose_axis_mask,
              "6D axis mask for torso pose bounds [x,y,z,rx,ry,rz]")
      .def_rw("velocity_limits",
              &eik::TorsoPoseConstraintOptions::velocity_limits,
              "Per-axis torso pose bound velocity limits (6D). "
              "Units: [m/s,m/s,m/s,rad/s,rad/s,rad/s]")
      .def_rw("acceleration_limits",
              &eik::TorsoPoseConstraintOptions::acceleration_limits,
              "Per-axis torso pose bound acceleration limits (6D). "
              "Units: [m/s^2,m/s^2,m/s^2,rad/s^2,rad/s^2,rad/s^2]")
      .def_rw("velocity_box_headroom",
              &eik::TorsoPoseConstraintOptions::velocity_box_headroom,
              "Shared velocity-box minimum-headroom policy for torso pose "
              "bound rows")
      .def_rw("pose_bound_softening_enabled",
              &eik::TorsoPoseConstraintOptions::pose_bound_softening_enabled,
              "Deprecated alias for velocity_box_headroom.enabled")
      .def_rw("pose_bound_softening_fraction",
              &eik::TorsoPoseConstraintOptions::pose_bound_softening_fraction,
              "Deprecated alias for velocity_box_headroom.fraction");

  nb::class_<eik::PositionIKOptions>(m, "PositionIKOptions",
                                     "Options for position-level IK solving")
      .def(nb::init<>())
      .def_rw("position_tolerance", &eik::PositionIKOptions::position_tolerance)
      .def_rw("orientation_tolerance",
              &eik::PositionIKOptions::orientation_tolerance)
      .def_rw("max_iterations", &eik::PositionIKOptions::max_iterations)
      .def_rw("dt", &eik::PositionIKOptions::dt)
      .def_rw("stagnation_tolerance",
              &eik::PositionIKOptions::stagnation_tolerance,
              "Minimum improvement required per iteration to avoid early "
              "termination")
      .def_rw("stagnation_iterations",
              &eik::PositionIKOptions::stagnation_iterations,
              "Number of consecutive stagnant iterations before aborting")
      .def_rw("classify_stagnation_as_no_progress",
              &eik::PositionIKOptions::classify_stagnation_as_no_progress,
              "Default True. When enabled, stagnation-triggered exits return "
              "NO_PROGRESS instead of INFEASIBLE")
      .def_rw("limit_change_from_seed",
              &eik::PositionIKOptions::limit_change_from_seed,
              "When True, tighten each solve_position iteration so q stays "
              "within seed_q ± velocity_limit*dt")
      .def_prop_rw(
          "nullspace_bias",
          [](const eik::PositionIKOptions &opt) -> nb::object {
            if (opt.nullspace_bias.has_value()) {
              return nb::cast(opt.nullspace_bias.value());
            }
            return nb::none();
          },
          [](eik::PositionIKOptions &opt, nb::object obj) {
            if (!obj.is_none()) {
              opt.nullspace_bias = nb::cast<Eigen::VectorXd>(obj);
            } else {
              opt.nullspace_bias.reset();
            }
          },
          "Target configuration for nullspace control (optional)")
      .def_rw("nullspace_gain", &eik::PositionIKOptions::nullspace_gain,
              "Nullspace task gain/weight")
      .def_rw(
          "nullspace_active_joints",
          &eik::PositionIKOptions::nullspace_active_joints,
          "List of joint indices for nullspace control (empty = all joints)")
      .def_prop_rw(
          "nullspace_joint_weights",
          [](const eik::PositionIKOptions &opt) -> nb::object {
            if (opt.nullspace_joint_weights.has_value()) {
              return nb::cast(opt.nullspace_joint_weights.value());
            }
            return nb::none();
          },
          [](eik::PositionIKOptions &opt, nb::object obj) {
            if (!obj.is_none()) {
              opt.nullspace_joint_weights = nb::cast<Eigen::VectorXd>(obj);
            } else {
              opt.nullspace_joint_weights.reset();
            }
          },
          "Optional per-joint nullspace weights. Size must match nv (all joints) "
          "or len(nullspace_active_joints)")
      .def_rw("torso_constraint", &eik::PositionIKOptions::torso_constraint,
              "Optional torso orientation task and torso pose bounds for "
              "secondary-objective enforcement")
      .def_rw("excluded_joint_indices",
              &eik::PositionIKOptions::excluded_joint_indices,
              "Nv-indices excluded from the temporary frame and nullspace "
              "posture tasks in solve_position (same convention as "
              "Task.set_excluded_joint_indices and "
              "PositionStepOptions.excluded_joint_indices)")
      .def_rw("max_linear_step", &eik::PositionIKOptions::max_linear_step,
              "Maximum linear step per iteration (meters)")
      .def_rw("max_angular_step", &eik::PositionIKOptions::max_angular_step,
              "Maximum angular step per iteration (radians)")
      .def_rw("position_gain", &eik::PositionIKOptions::position_gain,
              "Linear error gain used by position IK")
      .def_rw("orientation_gain", &eik::PositionIKOptions::orientation_gain,
              "Angular error gain used by position IK")
      .def_rw("primary_solve_mode", &eik::PositionIKOptions::primary_solve_mode,
              "Primary end-effector solve mode used by position IK")
      .def_rw("primary_allow_min_error_fallback",
              &eik::PositionIKOptions::primary_allow_min_error_fallback,
              "Allow SCALE primary task to fall back to MIN_ERROR in position IK")
      .def_rw("stall_recovery",
              &eik::PositionIKOptions::stall_recovery,
              "When True, enable automatic stall recovery. Detects consecutive "
              "stalled velocity solves (non-success with near-zero ||dq||) "
              "and temporarily relaxes/restores the effective collision "
              "min_distance. Default False.");

  nb::class_<eik::PositionStepOptions>(
      m, "PositionStepOptions",
      "Options for solve_position_step(): gains, timestep, and optional joint "
      "controls. Field names match PositionIKOptions where applicable "
      "(excluded_joint_indices uses the same nv convention as "
      "PositionIKOptions and Task.set_excluded_joint_indices). SCALE-family "
      "primary targets that are soft-infeasible and only induce self-motion "
      "return NO_PROGRESS with q_solution held at current_q.")
      .def(nb::init<>())
      .def_rw("position_gain", &eik::PositionStepOptions::position_gain,
              "Multiplier on the linear pose error (default 1.0)")
      .def_rw("orientation_gain", &eik::PositionStepOptions::orientation_gain,
              "Multiplier on the angular pose error (default 1.0)")
      .def_rw("max_steps", &eik::PositionStepOptions::max_steps,
              "Number of velocity-IK iterations per call (default 1)")
      .def_rw("record_collision_candidates", &eik::PositionStepOptions::record_collision_candidates,
              "Record nominal collision checks and backoffs in the result; disabled by default")
      .def_rw("per_target_priority_budgets", &eik::PositionStepOptions::per_target_priority_budgets,
              "Protect each explicit per-target merit budget; default false keeps aggregate behavior")
      .def_rw("record_velocity_candidates", &eik::PositionStepOptions::record_velocity_candidates,
              "Record native velocities and nominal integration per step before guards; disabled by default")
      .def_rw("dt", &eik::PositionStepOptions::dt,
              "Integration timestep per step; <=0 uses solver.dt (default -1)")
      .def_rw("current_joint_velocity",
              &eik::PositionStepOptions::current_joint_velocity,
              "Optional caller-owned current generalized velocity (size nv). "
              "Required when velocity-ZMP constraints are enabled; empty "
              "keeps the legacy stateless position-step path.")
      .def_rw("max_linear_speed", &eik::PositionStepOptions::max_linear_speed,
              "Maximum linear speed magnitude in solve_position_step (m/s); <=0 means unlimited")
      .def_rw("max_angular_speed", &eik::PositionStepOptions::max_angular_speed,
              "Maximum angular speed magnitude in solve_position_step (rad/s); <=0 means unlimited")
      .def_rw("max_configuration_step_norm",
              &eik::PositionStepOptions::max_configuration_step_norm,
              "Maximum configuration-space delta for the whole "
              "solve_position_step call; <=0 means unlimited")
      .def_rw("continuity_reference_frame",
              &eik::PositionStepOptions::continuity_reference_frame,
              "Optional frame used to compare targets for stationary "
              "continuity without changing the IK target")
      .def_rw("continuity_command_revision",
              &eik::PositionStepOptions::continuity_command_revision,
              "Optional caller-owned command revision; values >= 0 override "
              "pose-derived continuity identity and must change with the "
              "source command (default -1 disables the override)")
      .def_rw("torso_constraint", &eik::PositionStepOptions::torso_constraint,
              "Optional torso orientation task and torso pose bounds for step IK")
      .def_rw("excluded_joint_indices",
              &eik::PositionStepOptions::excluded_joint_indices,
              "Same role as PositionIKOptions.excluded_joint_indices: merged "
              "into exclusions on the driven pose task(s) and all PostureTasks "
              "for each inner solve_velocity (restored after the step).")
      .def_rw("locked_joint_indices",
              &eik::PositionStepOptions::locked_joint_indices,
              "Nv-indices forced to v=0 inside the velocity QP (bounds + "
              "zeroed Jacobian columns). Preferred for consistent diagnostics. "
              "Out-of-range → InvalidInput.")
      .def_rw("integration_zero_velocity_indices",
              &eik::PositionStepOptions::integration_zero_velocity_indices,
              "Nv-indices zeroed on joint_velocities after each inner "
              "solve_velocity and before integrate (legacy post-QP mask). "
              "Out-of-range → InvalidInput.")
      .def_rw("stall_recovery",
              &eik::PositionStepOptions::stall_recovery,
              "When True, enable automatic stall recovery. Detects consecutive "
              "stalled velocity solves (non-success with near-zero ||dq||) "
              "and temporarily relaxes/restores the effective collision "
              "min_distance. Default False.")
      .def_rw("elastic_band",
              &eik::PositionStepOptions::elastic_band,
              "When True, enable elastic band joint limit expansion. "
              "Temporarily expands joint position limit margins when the "
              "solver is overconstrained by joint limits, keeping more DOFs "
              "active. Uses proven defaults (delta_max=0.05). Default False.")
      .def_rw("limit_change_from_seed",
              &eik::PositionStepOptions::limit_change_from_seed,
              "Bound scalar joint displacement for the whole call by "
              "effective_velocity_cap * outer dt, including adaptive integration. "
              "Multiple/adaptive iterations do not certify arbitrary outer "
              "hard-linear rows or acceleration/contact histories.")
      .def_rw("no_progress_max_steps",
              &eik::PositionStepOptions::no_progress_max_steps,
              "Consecutive low-progress inner steps before returning "
              "NO_PROGRESS (<=0 disables)")
      .def_rw("no_progress_error_tolerance",
              &eik::PositionStepOptions::no_progress_error_tolerance,
              "Threshold on change in combined pose error used by "
              "no-progress detection")
      .def_rw("no_progress_dq_norm_tolerance",
              &eik::PositionStepOptions::no_progress_dq_norm_tolerance,
              "Threshold on ||dq|| used by no-progress detection")
      .def_rw("adaptive_dt", &eik::PositionStepOptions::adaptive_dt,
              "Enable adaptive integration timestep. Scales dt by "
              "(position_error / reference_distance), clamped to [1x, max_scale]. "
              "Improves large-jump convergence without requiring gain tuning.")
      .def_rw("adaptive_dt_max_scale",
              &eik::PositionStepOptions::adaptive_dt_max_scale,
              "Maximum dt multiplier when adaptive_dt=True (default 5.0)")
      .def_rw("adaptive_dt_reference_distance",
              &eik::PositionStepOptions::adaptive_dt_reference_distance,
              "Position error (m) at which dt scale = 1.0 (default 0.05)")
      .def_rw("primary_solve_mode", &eik::PositionStepOptions::primary_solve_mode,
              "Primary pose-task solve mode for active step targets")
      .def_rw("primary_allow_min_error_fallback",
              &eik::PositionStepOptions::primary_allow_min_error_fallback,
              "Re-run solve_position_step once in MIN_ERROR when SCALE collapses "
              "under active constraints")
      .def_rw("bend_epsilon", &eik::PositionStepOptions::bend_epsilon,
              "CERTIFIED_BEND budget (experimental): max regression (m)")
      .def_rw("bend_duration", &eik::PositionStepOptions::bend_duration,
              "CERTIFIED_BEND budget (experimental): max bend duration (s)")
      .def_rw("bend_total_budget",
              &eik::PositionStepOptions::bend_total_budget,
              "CERTIFIED_BEND budget (experimental): regression integral (m*s)")
      .def_rw("bend_horizon", &eik::PositionStepOptions::bend_horizon,
              "CERTIFIED_BEND (experimental): certificate horizon (s)")
      .def_rw("allow_best_effort_posture_retry",
              &eik::PositionStepOptions::allow_best_effort_posture_retry,
              "Retry a rejected unchanged velocity step with lower posture-only "
              "bands in MIN_ERROR, preserving primary targets and physical guards")
      .def_rw("preferred_locked_joint_indices",
              &eik::PositionStepOptions::preferred_locked_joint_indices,
              "Nv-indices to try locked in one extra candidate solve before the "
              "normal step. Accepted when continuity passes and each active "
              "target error is within tolerance or still making progress.")
      .def_rw("preferred_lock_solve_mode",
              &eik::PositionStepOptions::preferred_lock_solve_mode,
              "Primary pose-task solve mode used only by the preferred-lock "
              "candidate")
      .def_rw("preferred_lock_tracking_tolerance",
              &eik::PositionStepOptions::preferred_lock_tracking_tolerance,
              "Maximum active-target position error for accepting the preferred "
              "locked candidate (metres)")
      .def_rw("preferred_lock_orientation_tolerance",
              &eik::PositionStepOptions::preferred_lock_orientation_tolerance,
              "Maximum active-target orientation error for accepting the preferred "
              "locked candidate (radians); <=0 disables this gate")
      .def_rw("preferred_lock_max_step_norm",
              &eik::PositionStepOptions::preferred_lock_max_step_norm,
              "Maximum configuration step norm for accepting the preferred locked "
              "candidate; <=0 disables this gate")
      .def_rw("preferred_lock_min_error_reduction_ratio",
              &eik::PositionStepOptions::preferred_lock_min_error_reduction_ratio,
              "Minimum fractional active-target error reduction for accepting a "
              "preferred locked candidate that is still outside final tracking "
              "tolerance");

  nb::class_<eik::TaskTarget>(
      m, "TaskTarget",
      "Per-task target and gains for multi-task solve_position_step()")
      .def(nb::init<>())
      .def(nb::init<const std::string &, const Eigen::Matrix4d &, double, double>(),
           nb::arg("task_name"), nb::arg("target_pose"),
           nb::arg("position_gain") = 1.0, nb::arg("orientation_gain") = 1.0)
      .def_static(
          "from_se3",
          [](const std::string &task_name, const pinocchio::SE3 &target_pose,
             double position_gain, double orientation_gain) {
            eik::TaskTarget t;
            t.task_name = task_name;
            t.target_pose = target_pose.toHomogeneousMatrix();
            t.position_gain = position_gain;
            t.orientation_gain = orientation_gain;
            return t;
          },
          nb::arg("task_name"), nb::arg("target_pose"),
          nb::arg("position_gain") = 1.0, nb::arg("orientation_gain") = 1.0)
      .def_static(
          "from_se3_pair",
          [](const std::string &task_name,
             const pinocchio::SE3 &target_pose,
             const pinocchio::SE3 &secondary_target_pose,
             double position_gain, double orientation_gain) {
            eik::TaskTarget t;
            t.task_name = task_name;
            t.target_pose = target_pose.toHomogeneousMatrix();
            t.secondary_target_pose =
                secondary_target_pose.toHomogeneousMatrix();
            t.position_gain = position_gain;
            t.orientation_gain = orientation_gain;
            t.has_secondary_target_pose = true;
            return t;
          },
          nb::arg("task_name"), nb::arg("target_pose"),
          nb::arg("secondary_target_pose"),
          nb::arg("position_gain") = 1.0, nb::arg("orientation_gain") = 1.0)
      .def_rw("task_name", &eik::TaskTarget::task_name)
      .def_rw("target_pose", &eik::TaskTarget::target_pose)
      .def_rw("secondary_target_pose",
              &eik::TaskTarget::secondary_target_pose)
      .def_rw("position_gain", &eik::TaskTarget::position_gain)
      .def_rw("orientation_gain", &eik::TaskTarget::orientation_gain)
      .def_rw("has_secondary_target_pose",
              &eik::TaskTarget::has_secondary_target_pose)
      .def_rw(
          "priority_position_tolerance",
          &eik::TaskTarget::priority_position_tolerance,
          "Admissible protected-task position error for an acceleration-aware "
          "finite-step viability row; <=0 keeps only the default final "
          "candidate guard")
      .def_rw(
          "priority_orientation_tolerance",
          &eik::TaskTarget::priority_orientation_tolerance,
          "Admissible protected-task orientation error for an "
          "acceleration-aware finite-step viability row; <=0 keeps only the "
          "default final candidate guard");

  nb::class_<eik::SolveDiagnostics>(
      m, "SolveDiagnostics",
      "Bundled diagnostics copied from a single PositionIKResult.")
      .def_ro("collision_rejection_count",
              &eik::SolveDiagnostics::collision_rejection_count)
      .def_ro("stall_escape_count", &eik::SolveDiagnostics::stall_escape_count)
      .def_ro("condition_number", &eik::SolveDiagnostics::condition_number)
      .def_ro("task_scales", &eik::SolveDiagnostics::task_scales)
      .def_ro("task_used_fallback",
              &eik::SolveDiagnostics::task_used_fallback)
      .def_ro("task_modes_effective",
              &eik::SolveDiagnostics::task_modes_effective)
      .def_ro("any_intervention", &eik::SolveDiagnostics::any_intervention)
      .def_ro("weighted_advisory_available",
              &eik::SolveDiagnostics::weighted_advisory_available)
      .def_ro("weighted_fallback_used",
              &eik::SolveDiagnostics::weighted_fallback_used)
      .def_ro("weighted_advisory_v_norm",
              &eik::SolveDiagnostics::weighted_advisory_v_norm)
      .def_ro("weighted_advisory_pos_task_error_norm",
              &eik::SolveDiagnostics::weighted_advisory_pos_task_error_norm)
      .def_ro("weighted_advisory_ori_task_error_norm",
              &eik::SolveDiagnostics::weighted_advisory_ori_task_error_norm)
      .def_ro("weighted_advisory_condition_number",
              &eik::SolveDiagnostics::weighted_advisory_condition_number)
      .def_ro("advisor_position_weight_scale_current",
              &eik::SolveDiagnostics::advisor_position_weight_scale_current)
      .def_ro("advisor_scale_adapt_active",
              &eik::SolveDiagnostics::advisor_scale_adapt_active)
      .def_ro("active_task_layout", &eik::SolveDiagnostics::active_task_layout)
      .def_ro("recovery_stage", &eik::SolveDiagnostics::recovery_stage)
      .def_ro("binding_score", &eik::SolveDiagnostics::binding_score)
      .def_ro("preferred_lock_attempted",
              &eik::SolveDiagnostics::preferred_lock_attempted)
      .def_ro("preferred_lock_used",
              &eik::SolveDiagnostics::preferred_lock_used)
      .def_ro("preferred_lock_fallback_used",
              &eik::SolveDiagnostics::preferred_lock_fallback_used)
      .def_ro("preferred_lock_candidate_status",
              &eik::SolveDiagnostics::preferred_lock_candidate_status)
      .def_ro("preferred_lock_candidate_position_error",
              &eik::SolveDiagnostics::
                  preferred_lock_candidate_position_error)
      .def_ro("preferred_lock_candidate_orientation_error",
              &eik::SolveDiagnostics::
                  preferred_lock_candidate_orientation_error)
      .def_ro("preferred_lock_candidate_step_norm",
              &eik::SolveDiagnostics::preferred_lock_candidate_step_norm)
      .def_ro("preferred_lock_candidate_time_ms",
              &eik::SolveDiagnostics::preferred_lock_candidate_time_ms);

  nb::class_<eik::SolverRuntimeConfig>(
      m, "SolverRuntimeConfig",
      "Bundled runtime defaults for interactive solver loops.")
      .def(nb::init<>())
      .def_rw("damping", &eik::SolverRuntimeConfig::damping)
      .def_rw("refine_partial_scale", &eik::SolverRuntimeConfig::refine_partial_scale,
              "Opt in to improving feasible partial SCALE rates without relaxing bounds or earlier tasks.")
      .def_rw("position_step_max_steps",
              &eik::SolverRuntimeConfig::position_step_max_steps)
      .def_rw("adaptive_dt", &eik::SolverRuntimeConfig::adaptive_dt)
      .def_rw("adaptive_dt_max_scale",
              &eik::SolverRuntimeConfig::adaptive_dt_max_scale)
      .def_rw("adaptive_dt_reference_distance",
              &eik::SolverRuntimeConfig::adaptive_dt_reference_distance)
      .def_rw("joint_limit_non_worsening_enabled",
              &eik::SolverRuntimeConfig::joint_limit_non_worsening_enabled,
              "Keep active scalar joint-limit slack from decreasing")
      .def_rw("joint_limit_non_worsening_margin",
              &eik::SolverRuntimeConfig::joint_limit_non_worsening_margin,
              "Distance from a finite scalar limit where non-worsening starts")
      .def_rw("weighted_advisor_enabled",
              &eik::SolverRuntimeConfig::weighted_advisor_enabled,
              "Enable constrained weighted-advisor diagnostics without changing "
              "the prioritized solver output")
      .def_rw("weighted_fallback_enabled",
              &eik::SolverRuntimeConfig::weighted_fallback_enabled,
              "Allow a feasible constrained weighted candidate to replace a "
              "non-success prioritized solve")
      .def_rw("advisor_position_weight_scale",
              &eik::SolverRuntimeConfig::advisor_position_weight_scale,
              "Diagnostic advisor-only multiplier for FRAME_POSITION objective "
              "weights")
      .def_rw("advisor_orientation_weight_scale",
              &eik::SolverRuntimeConfig::advisor_orientation_weight_scale,
              "Diagnostic advisor-only multiplier for FRAME_ORIENTATION "
              "objective weights")
      .def_rw("enable_advisor_scale_adapt",
              &eik::SolverRuntimeConfig::enable_advisor_scale_adapt,
              "Enable default-off advisor-scale PI adaptation for experiments")
      .def_rw("advisor_scale_adapt_ki",
              &eik::SolverRuntimeConfig::advisor_scale_adapt_ki)
      .def_rw("advisor_scale_adapt_target_ratio",
              &eik::SolverRuntimeConfig::advisor_scale_adapt_target_ratio)
      .def_rw("advisor_scale_min", &eik::SolverRuntimeConfig::advisor_scale_min)
      .def_rw("advisor_scale_max", &eik::SolverRuntimeConfig::advisor_scale_max)
      .def_rw("advisor_scale_epoch_s",
              &eik::SolverRuntimeConfig::advisor_scale_epoch_s)

      .def_rw("normalized_pose_recovery_enabled",
              &eik::SolverRuntimeConfig::normalized_pose_recovery_enabled,
              "Enable experimental normalized pose recovery (default off)")
      .def_rw("normalized_pose_recovery_reference",
              &eik::SolverRuntimeConfig::normalized_pose_recovery_reference)
      .def_rw("normalized_pose_position_tolerance",
              &eik::SolverRuntimeConfig::normalized_pose_position_tolerance)
      .def_rw("normalized_pose_orientation_tolerance",
              &eik::SolverRuntimeConfig::normalized_pose_orientation_tolerance)
      .def_rw("enable_auto_task_layout",
              &eik::SolverRuntimeConfig::enable_auto_task_layout,
              "Enable opt-in stateful PoseTaskGroup merged/split layout "
              "switching at solve boundaries")
      .def_rw("auto_layout_binding_threshold_high",
              &eik::SolverRuntimeConfig::auto_layout_binding_threshold_high)
      .def_rw("auto_layout_binding_threshold_low",
              &eik::SolverRuntimeConfig::auto_layout_binding_threshold_low)
      .def_rw("auto_layout_cooldown_ticks",
              &eik::SolverRuntimeConfig::auto_layout_cooldown_ticks);

  nb::class_<eik::PositionStepVelocityCandidate>(m, "PositionStepVelocityCandidate")
      .def_ro("step_index", &eik::PositionStepVelocityCandidate::step_index)
      .def_ro("integration_dt", &eik::PositionStepVelocityCandidate::integration_dt)
      .def_ro("reference_q", &eik::PositionStepVelocityCandidate::reference_q)
      .def_ro("solver_velocity", &eik::PositionStepVelocityCandidate::solver_velocity)
      .def_ro("integrated_velocity", &eik::PositionStepVelocityCandidate::integrated_velocity)
      .def_ro("candidate_q", &eik::PositionStepVelocityCandidate::candidate_q)
      .def_ro("task_scales", &eik::PositionStepVelocityCandidate::task_scales);

  nb::class_<eik::PositionStepCollisionCandidate>(m, "PositionStepCollisionCandidate")
      .def_ro("stage", &eik::PositionStepCollisionCandidate::stage)
      .def_ro("reference_q", &eik::PositionStepCollisionCandidate::reference_q)
      .def_ro("candidate_q", &eik::PositionStepCollisionCandidate::candidate_q)
      .def_ro("reference_margins", &eik::PositionStepCollisionCandidate::reference_margins)
      .def_ro("candidate_margins", &eik::PositionStepCollisionCandidate::candidate_margins)
      .def_ro("reference_min_distance", &eik::PositionStepCollisionCandidate::reference_min_distance)
      .def_ro("candidate_min_distance", &eik::PositionStepCollisionCandidate::candidate_min_distance)
      .def_ro("global_distance_threshold", &eik::PositionStepCollisionCandidate::global_distance_threshold)
      .def_ro("floor_acceptable", &eik::PositionStepCollisionCandidate::floor_acceptable);
  nb::class_<eik::PositionIKResult, eik::VelocitySolverResult>(
      m, "PositionIKResult", "Result from position-level IK solving")
      .def_ro("q_solution", &eik::PositionIKResult::q_solution)
      .def_ro("collision_candidates", &eik::PositionIKResult::collision_candidates)
      .def_ro("velocity_candidates", &eik::PositionIKResult::velocity_candidates)
      .def_prop_ro(
          "achieved_pose",
          [](const eik::PositionIKResult &r) { return r.achieved_pose; })
      .def_ro("position_error", &eik::PositionIKResult::position_error)
      .def_ro("orientation_error", &eik::PositionIKResult::orientation_error)
      .def_ro("iterations_used", &eik::PositionIKResult::iterations_used)
      .def_ro("position_error_trace",
              &eik::PositionIKResult::position_error_trace)
      .def_ro("orientation_error_trace",
              &eik::PositionIKResult::orientation_error_trace)
      .def_ro("collision_rejection_count",
              &eik::PositionIKResult::collision_rejection_count)
      .def_ro("stall_escape_count",
              &eik::PositionIKResult::stall_escape_count)
      .def_ro("position_step_hold_active",
              &eik::PositionIKResult::position_step_hold_active)
      .def_ro("certified_bend_enabled",
              &eik::PositionIKResult::certified_bend_enabled)
      .def_ro("certified_bend_active",
              &eik::PositionIKResult::certified_bend_active)
      .def_ro("certified_bend_delta",
              &eik::PositionIKResult::certified_bend_delta)
      .def_ro("certified_bend_certificate_ok",
              &eik::PositionIKResult::certified_bend_certificate_ok)
      .def_ro("certified_bend_aborted",
              &eik::PositionIKResult::certified_bend_aborted)
      .def_ro("certified_bend_abort_reason",
              &eik::PositionIKResult::certified_bend_abort_reason)
      .def_ro("certified_bend_candidates_evaluated",
              &eik::PositionIKResult::certified_bend_candidates_evaluated)
      .def_ro("certified_bend_selected_plan",
              &eik::PositionIKResult::certified_bend_selected_plan)
      .def_ro("certified_bend_rollout_steps",
              &eik::PositionIKResult::certified_bend_rollout_steps)
      .def_ro("certified_bend_budget_used",
              &eik::PositionIKResult::certified_bend_budget_used)
      .def_ro("certified_bend_search_pending",
              &eik::PositionIKResult::certified_bend_search_pending)
      .def_ro("certified_bend_search_time_ms",
              &eik::PositionIKResult::certified_bend_search_time_ms)
      .def_ro("certified_bend_selected_family",
              &eik::PositionIKResult::certified_bend_selected_family)
      .def_ro("certified_bend_cone_used",
              &eik::PositionIKResult::certified_bend_cone_used)
      .def_ro("certified_bend_recurrence_count",
              &eik::PositionIKResult::certified_bend_recurrence_count)
      .def_ro("certified_bend_recurrence_fired",
              &eik::PositionIKResult::certified_bend_recurrence_fired)
      .def_ro("certified_bend_all_rejected_alarm",
              &eik::PositionIKResult::certified_bend_all_rejected_alarm)
      .def_ro("certified_bend_alarm_tested",
              &eik::PositionIKResult::certified_bend_alarm_tested)
      .def_prop_ro(
          "diagnostics",
          [](const eik::PositionIKResult &r) {
            eik::SolveDiagnostics d;
            d.collision_rejection_count = r.collision_rejection_count;
            d.stall_escape_count = r.stall_escape_count;
            d.condition_number = r.condition_number;
            d.task_scales = r.task_scales;
            d.task_used_fallback = r.task_used_fallback;
            d.task_modes_effective = r.task_modes_effective;
            d.any_intervention = (r.collision_rejection_count > 0) ||
                                 (r.stall_escape_count > 0) ||
                                 r.preferred_lock_used ||
                                 r.preferred_lock_fallback_used;
            d.weighted_advisory_available = r.weighted_advisory_available;
            d.weighted_fallback_used = r.weighted_fallback_used;
            d.weighted_advisory_v_norm = r.weighted_advisory_v_norm;
            d.weighted_advisory_pos_task_error_norm =
                r.weighted_advisory_pos_task_error_norm;
            d.weighted_advisory_ori_task_error_norm =
                r.weighted_advisory_ori_task_error_norm;
            d.weighted_advisory_condition_number =
                r.weighted_advisory_condition_number;
            d.advisor_position_weight_scale_current =
                r.advisor_position_weight_scale_current;
            d.advisor_scale_adapt_active = r.advisor_scale_adapt_active;
            d.active_task_layout = r.active_task_layout;
            d.recovery_stage = r.recovery_stage;
            d.binding_score = r.binding_score;
            d.preferred_lock_attempted = r.preferred_lock_attempted;
            d.preferred_lock_used = r.preferred_lock_used;
            d.preferred_lock_fallback_used = r.preferred_lock_fallback_used;
            d.preferred_lock_candidate_status =
                r.preferred_lock_candidate_status;
            d.preferred_lock_candidate_position_error =
                r.preferred_lock_candidate_position_error;
            d.preferred_lock_candidate_orientation_error =
                r.preferred_lock_candidate_orientation_error;
            d.preferred_lock_candidate_step_norm =
                r.preferred_lock_candidate_step_norm;
            d.preferred_lock_candidate_time_ms =
                r.preferred_lock_candidate_time_ms;
            return d;
          });

  m.def("pose_error_norm", &eik::calculateConfigurationDistance, "current"_a,
        "target"_a,
        R"pbdoc(
          Compute L2 norm between two pose vectors.
          Returns inf for invalid inputs.
          )pbdoc");

  // No additional velocity IK bindings defined

  // Eigen-first overloads (preferred)
  m.def(
      "computeMultiObjectiveVelocitySolutionEigen",
      [](const std::vector<Eigen::VectorXd> &goals,
         const std::vector<Eigen::MatrixXd> &jacobians,
         const Eigen::MatrixXd &C, const Eigen::VectorXd &lower_limits,
         const Eigen::VectorXd &upper_limits, double solver_tolerance,
         double solver_tight_tolerance, unsigned int max_iters,
         double norm_threshold, unsigned int max_zero_scale_iters,
         double sr_tolerance, double sr_damping, bool refine_partial_scale) {
        eik::VelocitySolverConfig p;
        p.epsilon = solver_tolerance;
        p.precision_threshold = solver_tight_tolerance;
        p.iteration_limit = max_iters;
        p.magnitude_limit = norm_threshold;
        p.stall_detection_count = max_zero_scale_iters;
        p.regularization_config.epsilon = sr_tolerance;
        p.regularization_config.regularization_factor = sr_damping;
        p.refine_partial_scale = refine_partial_scale;
        return eik::computeMultiObjectiveVelocitySolutionEigen(
            goals, jacobians, C, lower_limits, upper_limits, p);
      },
      "goals"_a, "jacobians"_a, "C"_a, "lower_limits"_a, "upper_limits"_a,
      "solver_tolerance"_a = 1e-6, "solver_tight_tolerance"_a = 1e-10,
      "max_iters"_a = 20, "norm_threshold"_a = 1e10,
      "max_zero_scale_iters"_a = 2, "sr_tolerance"_a = 1e-6,
      "sr_damping"_a = 1e-1, "refine_partial_scale"_a = false,
      R"pbdoc(
          Full multi-task velocity IK using Eigen types. Preferred API.
          )pbdoc");

  m.def(
      "computeConstrainedWeightedVelocitySolutionEigen",
      [](const std::vector<Eigen::VectorXd> &goals,
         const std::vector<Eigen::MatrixXd> &jacobians,
         const Eigen::MatrixXd &C, const Eigen::VectorXd &lower_limits,
         const Eigen::VectorXd &upper_limits,
         const std::vector<double> &objective_weights,
         double solver_tolerance, double solver_tight_tolerance,
         unsigned int max_iters, double norm_threshold,
         unsigned int max_zero_scale_iters, double sr_tolerance,
         double sr_damping,
         const std::optional<Eigen::VectorXd> &initial_solution) {
        eik::VelocitySolverConfig p;
        p.epsilon = solver_tolerance;
        p.precision_threshold = solver_tight_tolerance;
        p.iteration_limit = max_iters;
        p.magnitude_limit = norm_threshold;
        p.stall_detection_count = max_zero_scale_iters;
        p.regularization_config.epsilon = sr_tolerance;
        p.regularization_config.regularization_factor = sr_damping;
        return eik::computeConstrainedWeightedVelocitySolutionEigen(
            goals, jacobians, C, lower_limits, upper_limits, objective_weights,
            p, {}, initial_solution ? &*initial_solution : nullptr);
      },
      "goals"_a, "jacobians"_a, "C"_a, "lower_limits"_a, "upper_limits"_a,
      "objective_weights"_a = std::vector<double>{},
      "solver_tolerance"_a = 1e-6, "solver_tight_tolerance"_a = 1e-10,
      "max_iters"_a = 20, "norm_threshold"_a = 1e10,
      "max_zero_scale_iters"_a = 2, "sr_tolerance"_a = 1e-6,
      "sr_damping"_a = 1e-1,
      "initial_solution"_a = nb::none(),
      R"pbdoc(
          Constrained weighted velocity IK. Stacks all objectives with
          sqrt(weight) row scaling and solves one hard-constrained MIN_ERROR
          objective against C/lower/upper.
          Optional initial_solution must be finite and satisfy the current
          hard constraints. It seeds primal optimization, not the result.
          )pbdoc");

  // Module metadata
  m.attr("__version__") = EMBODIK_VERSION;
  m.attr("DEFAULT_REGULARIZATION") = eik::BasicSolverConfig{}.regularization;

  bind_optimization(m);

  // Bind robot model with Pinocchio integration
  bind_robot_model(m);

  // Bind task framework
  bind_tasks(m);

  // Bind high-level kinematics solver
  bind_kinematics_solver(m);

  // Bind pose metrics free functions
  bind_pose_metrics(m);

  // Bind acceleration-level solver
  bind_acceleration_solver(m);
  bind_cartesian_corridor_recovery(m);
}
