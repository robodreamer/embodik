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

#pragma once

#include <cstddef>
#include <cstdint>
#include <Eigen/Core>
#include <optional>
#include <string>
#include <vector>

namespace embodik {

enum class TaskSolveMode {
  kScale = 0,
  kMinError = 1,
  /// SCALE with automatic elastic band joint limit expansion.
  /// Behaves identically to kScale in the SNS solver, but automatically
  /// enables the elastic band mechanism that temporarily expands joint
  /// limit margins when the solver is overconstrained by joint limits.
  /// This keeps more DOFs active, preventing premature task scale collapse.
  /// Uses proven defaults: delta_max=0.05, expand_rate=0.01, decay_rate=0.2.
  kScaleElastic = 2,
  /// EXPERIMENTAL. SCALE with certified, budgeted regression of the task's
  /// position error (see docs/certified_bend.md). Each velocity solve is
  /// exactly SCALE; solve_position_step() may temporarily retarget the task
  /// along a rolled-out detour when the task stalls and a short-horizon
  /// rollout certifies that the detour pays back within the task's budget
  /// (bend_epsilon, bend_duration, bend_total_budget, bend_horizon). Hard
  /// limits, collision floors and CoM/support constraints are never relaxed.
  /// Zero budgets reduce exactly to kScale. CPU kinematics solver only; the
  /// acceleration solver rejects this mode.
  kCertifiedBend = 3,
};

/// EXPERIMENTAL. Candidate detours rolled out by a CERTIFIED_BEND search
/// (see docs/certified_bend_portfolio.md).
enum class CertifiedBendCandidateSet {
  /// The radial set (away-from-goal direction and the world axes); the
  /// behaviour before the portfolio existed.
  kDefault = 0,
  /// radial + contact-cone + contact-normal (v2a) peel/slide/punch plans,
  /// no hand-back filter.
  kPortfolio = 1,
};

enum class CollisionTuningMode {
  kPrecise = 0,
  kBalanced = 1,
  kSpeed = 2,
};

enum class TaskLayout {
  kSplit = 0,
  kMerged = 1,
};

enum class SolverRecoveryStage {
  kPrioritized = 0,
  kWeightedFallback = 1,
};

enum class ContactType {
  kPointContact, // 3 rows (linear velocity/acceleration only)
  kRigidContact, // 6 rows (full spatial velocity/acceleration)
};

enum class SolverStatus {
  kSuccess = 0,
  kInvalidInput = 1,
  kNumericalError = 2,
  kShapeMismatch = 3,
  kEmptyProblem = 4,
  kConstraintBoundsMismatch = 5,
  kNonFiniteInput = 6,
  kInfeasible = 7,
  kNoProgress = 8,
  // Returned by solve_position_step when the input q was collision-safe but no
  // integration step (including backoffs) could maintain min_distance.
  // q_solution is set to the input q (safe position held).
  kCollisionViolated = 9
};

struct BasicSolverConfig {
  double epsilon = 1e-6;
  unsigned int iteration_limit = 20; // Reserved for future multi-step solvers
  double regularization = 1e-1;      // Tikhonov regularization parameter
};

struct JointConfiguration {
  std::vector<double> positions;
};

struct SolverResult {
  std::vector<double> solution; // dq or q depending on solver
  SolverStatus status = SolverStatus::kInvalidInput;
  double computation_time_ms = 0.0;
  unsigned int iterations = 0;
  double final_error = 0.0;        // ||J dq - v|| for velocity IK
  std::vector<double> task_scales; // for full velocity IK
  std::vector<double> task_errors; // Individual task errors
  std::vector<TaskSolveMode>
      task_modes_effective; // Effective mode used per task
  std::vector<bool> task_used_fallback; // True when SCALE fell back to MIN_ERROR
  std::string status_message;      // Human-readable diagnostic for failures
  double condition_number = 1.0;   // Worst-case Jacobian condition number
};

// Extended result for velocity-level solving
struct VelocitySolverResult : public SolverResult {
  std::vector<int> saturated_joints; // Indices of joints at velocity limits
  bool limits_applied = false;       // Whether limits were enforced
  Eigen::VectorXd
      joint_velocities; // Convenience access to solution as VectorXd

  // Performance breakdown (for debugging)
  double pinocchio_kinematics_time_ms = 0.0; // Forward kinematics time
  double collision_constraint_time_ms =
      0.0;                                 // Collision distance/constraint time
  double task_update_time_ms = 0.0;        // Task update (Jacobian) time
  double solver_computation_time_ms = 0.0; // Actual solver time (from backend)
  double constraint_setup_time_ms = 0.0;   // Constraint matrix setup time

  // Collision query instrumentation counters
  std::uint64_t collision_pairs_considered = 0;
  std::uint64_t collision_exact_distance_queries = 0;
  std::uint64_t collision_bound_culled_pairs = 0;
  bool collision_budget_exhausted = false;
  std::uint64_t collision_sphere_culled_pairs = 0;

  /// Read-only weighted-advisor diagnostics. These fields are populated only
  /// when SolverRuntimeConfig::weighted_advisor_enabled is true. The advisor
  /// never overwrites the prioritized solver output unless the separate
  /// weighted_fallback_enabled runtime flag is enabled.
  bool weighted_advisory_available = false;
  bool weighted_fallback_used = false;
  double weighted_advisory_v_norm = std::numeric_limits<double>::quiet_NaN();
  double weighted_advisory_pos_task_error_norm =
      std::numeric_limits<double>::quiet_NaN();
  double weighted_advisory_ori_task_error_norm =
      std::numeric_limits<double>::quiet_NaN();
  double weighted_advisory_condition_number =
      std::numeric_limits<double>::quiet_NaN();
  /// Advisor position-weight scale used for this solve. When PI adaptation is
  /// disabled, this mirrors SolverRuntimeConfig::advisor_position_weight_scale.
  double advisor_position_weight_scale_current = 1.0;
  /// True when the advisor-scale PI controller updated its internal state on
  /// this solve.
  bool advisor_scale_adapt_active = false;

  /// Active pose-task layout used by the solve.
  TaskLayout active_task_layout = TaskLayout::kSplit;
  /// Recovery stage that supplied the accepted velocity. This is separate from
  /// task layout: weighted fallback solves the active layout's constrained
  /// stacked objective; it is not a pose-task layout.
  SolverRecoveryStage recovery_stage = SolverRecoveryStage::kPrioritized;
  /// Bounded binding score from the previous constrained velocity solve used by
  /// the optional stateful layout switcher. Zero when the switcher is disabled
  /// or has not yet seen a prior solve.
  double binding_score = 0.0;

  // Preferred-lock candidate diagnostics.
  bool preferred_lock_attempted = false;
  bool preferred_lock_used = false;
  bool preferred_lock_fallback_used = false;
  SolverStatus preferred_lock_candidate_status = SolverStatus::kInvalidInput;
  double preferred_lock_candidate_position_error =
      std::numeric_limits<double>::quiet_NaN();
  double preferred_lock_candidate_orientation_error =
      std::numeric_limits<double>::quiet_NaN();
  double preferred_lock_candidate_step_norm =
      std::numeric_limits<double>::quiet_NaN();
  double preferred_lock_candidate_time_ms = 0.0;
};

// Configuration for regularized matrix inversion
struct RegularizedInverseConfig {
  double epsilon = 1e-6; // Numerical tolerance threshold
  double regularization_factor =
      1e-1; // Regularization coefficient for stability
};

struct VelocitySolverConfig {
  double epsilon = 1e-6;
  double precision_threshold = 1e-10;
  unsigned int iteration_limit = 20;
  double magnitude_limit = 1e10;
  unsigned int stall_detection_count = 2;
  RegularizedInverseConfig regularization_config{};
  // Optional active-set improvement of a feasible partial SCALE realization.
  bool refine_partial_scale = false;
};

struct ObjectiveSolveConfig {
  int priority = 0;
  TaskSolveMode solve_mode = TaskSolveMode::kScale;
  bool allow_min_error_fallback = true;
  bool use_goal_directed_limit_clamp = false;
};

/// Optional numerical observations; never executable commands or policy inputs.
struct LinearSolveDiagnostics {
  std::string phase_one_status = "not_run";
  Eigen::VectorXd phase_one_witness;
  bool direct_min_error_attempted = false;
  bool direct_min_error_succeeded = false;
  std::string direct_min_error_message;
  std::string termination_reason;
};

/// Optional snapshot of one nominal hierarchical backend call. Matrices are in
/// backend coordinates; physical velocity = backend_column_scale * solution.
/// Later adapter recovery, contact projection and integration are not replayed.
struct VelocityProblemTrace {
  Eigen::VectorXd seed_q;
  double validation_dt = 0.0;
  Eigen::MatrixXd constraint_matrix;
  /// Source family for each assembled row (diagnostic metadata only).
  std::vector<std::string> constraint_row_families;
  Eigen::VectorXd lower_bounds;
  Eigen::VectorXd upper_bounds;
  Eigen::VectorXd maximum_softening_factors;
  std::vector<Eigen::VectorXd> objective_goals;
  std::vector<Eigen::MatrixXd> objective_jacobians;
  std::vector<ObjectiveSolveConfig> objective_configs;
  VelocitySolverConfig solver_config;
  Eigen::VectorXd backend_column_scale;
  Eigen::MatrixXd stationary_primary;
  bool validate_primary_range = true;
  std::vector<std::string> active_task_names;
  std::vector<int> active_task_priorities;
  Eigen::VectorXd backend_solution;
  SolverStatus backend_status = SolverStatus::kInvalidInput;
  std::string backend_status_message;
  Eigen::VectorXd returned_velocity;
  SolverStatus returned_status = SolverStatus::kInvalidInput;
  std::string returned_status_message;
};

struct PriorityCandidateTrace {
  Eigen::VectorXd before_q;
  Eigen::VectorXd proposed_q;
  std::vector<Eigen::Vector2d> baseline_block_merits;
  std::vector<Eigen::Vector2d> proposed_block_merits;
  std::vector<std::string> task_names;
  std::vector<int> task_priorities;
  double accepted_fraction = 0.0;
};

struct ContinuityDecisionTrace {
  Eigen::VectorXd seed_q;
  Eigen::VectorXd candidate_q;
  double initial_merit = 0.0;
  double final_merit = 0.0;
  double configuration_step_norm = 0.0;
  std::vector<double> initial_block_merits;
  std::vector<double> final_block_merits;
  int merit_priority = 0;
  int window_samples_before = 0;
  int direction_reversals_before = 0;
  bool was_holding = false;
  bool held = false;
  std::string reason;
};

/// Observation of the common physical escape-candidate validator. Acceptance
/// here does not include later task-budget, merit or publication checks.
struct EscapeCandidateTrace {
  Eigen::VectorXd step_origin;
  Eigen::VectorXd escape_origin;
  Eigen::VectorXd command_origin;
  Eigen::VectorXd proposed_delta;
  double integration_dt = 0.0;
  bool candidate_constructed = false;
  Eigen::VectorXd candidate_q;
  bool accepted = false;
  std::string first_rejection_family;
  /// Number of nominal problems observed at entry, not a problem identifier.
  std::size_t nominal_problem_count = 0;
};

/// Snapshot of the most recent public position-step or velocity request.
struct SolverProblemTrace {
  std::vector<VelocityProblemTrace> velocity_problems;
  std::vector<PriorityCandidateTrace> priority_candidates;
  std::vector<ContinuityDecisionTrace> continuity_decisions;
  std::vector<EscapeCandidateTrace> escape_candidates;
  Eigen::VectorXd position_result_q;
  SolverStatus position_status = SolverStatus::kInvalidInput;
  std::string position_status_message;
  bool position_hold_active = false;
};

/**
 * @brief Exact collision-geometry names that identify one unordered pair.
 *
 * Pair direction is intentionally ignored when definitions are compiled.
 * Link-name and substring expansion are compatibility policies owned by the
 * solver adapter, not by this shared physical definition.
 */
struct CollisionGeometryPair {
  std::string geometry_a;
  std::string geometry_b;
};

/** @brief Live clearance metadata, without a geometric distance query. */
struct CollisionPairFloor {
  std::string geometry_a;
  std::string geometry_b;
  double minimum_distance = 0.0;
  std::optional<double> persistent_floor_m;
};

/** @brief Fresh signed distance and configured clearance for one active pair. */
struct CollisionPairDistance {
  std::string geometry_a;
  std::string geometry_b;
  double distance = 0.0;
  double minimum_distance = 0.0;
  /// Initialized persistent recovery floor; absent if disabled or unseeded.
  std::optional<double> persistent_floor_m;
};

/**
 * @brief Exact unordered geometry pair with an immutable clearance override.
 *
 * This is physical configuration data. Link-name expansion, deferred
 * activation, and recovery history remain solver-adapter policy.
 */
struct CollisionPairMinimumDistance {
  CollisionGeometryPair pair;
  double min_distance = 0.0;
};

/**
 * @brief Collision geometry shared across solver derivative orders.
 *
 * The definition is immutable input data after configuration. Query caches,
 * active-row selection, derivative-order policy, and recovery state remain
 * solver-owned.
 */
struct CollisionConstraintDefinition {
  // Default clearance for every selected pair without an explicit override.
  double min_distance = 0.05;
  std::vector<CollisionGeometryPair> include_pairs;
  std::vector<CollisionGeometryPair> exclude_pairs;
  // Exact-name overrides. Each unordered pair may appear at most once.
  std::vector<CollisionPairMinimumDistance> pair_minimum_distances;
};

/**
 * @brief Support-polygon geometry shared across solver derivative orders.
 *
 * The polygon is expressed in frame_name XY coordinates. Canonical convex-hull
 * construction, margin application, and derivative-order policy remain
 * solver-owned.
 */
struct ComSupportPolygonConstraintDefinition {
  Eigen::MatrixXd support_polygon;
  double margin = 0.0;
  std::string frame_name = "world";
  double proximity_fraction = 0.0;
};

// Optional torso tracking/constraint configuration for position IK.
struct VelocityBoxHeadroomPolicy {
  // Enable minimum velocity headroom away from nearby limits.
  bool enabled = false;
  // Fraction in [0, 1] of velocity_limit used as minimum headroom.
  double fraction = 0.10;
  // Margin threshold (same units as position margins) above which headroom can
  // be injected. Prevents pushing toward an already-active limit.
  double activation_margin = 0.01;
};

struct TorsoPoseConstraintOptions {
  bool enabled = false;
  std::string frame_name;
  // If unset, target orientation is captured from the seed configuration.
  std::optional<Eigen::Matrix3d> target_orientation;
  // Default "upright" behavior: constrain roll/pitch, leave yaw free.
  // Rotation components are in radians.
  Eigen::Vector3d orientation_mask = Eigen::Vector3d(1.0, 1.0, 0.0);
  double orientation_gain = 1.0;

  // Optional 6D torso pose bounds relative to a fixed torso reference pose:
  // [x, y, z, rx, ry, rz] where translation is meters and rotation is radians.
  // Set both lower and upper to enable.
  //
  // Reference pose for these bounds (world frame, same convention as
  // RobotModel::get_frame_pose):
  // - If pose_bounds_reference_pose is set (4x4 homogeneous), bounds are
  //   measured vs that transform (held fixed for the whole solve_position
  //   call; does not move with internal IK iterations).
  // - If unset, the reference is the torso frame pose at the seed
  //   configuration passed into solve_position (also fixed for all inner
  //   iterations, but recenters each outer call if seed_q changes).
  std::optional<Eigen::Matrix4d> pose_bounds_reference_pose;
  std::optional<Eigen::VectorXd> pose_lower_bounds;
  std::optional<Eigen::VectorXd> pose_upper_bounds;
  // 6D mask for bounds rows (1 = constrained, 0 = unconstrained).
  Eigen::VectorXd pose_axis_mask = Eigen::VectorXd::Ones(6);
  // Per-axis velocity/acceleration limits used for box constraints.
  // velocity_limits units: [m/s, m/s, m/s, rad/s, rad/s, rad/s]
  // acceleration_limits units: [m/s^2, m/s^2, m/s^2, rad/s^2, rad/s^2, rad/s^2]
  Eigen::VectorXd velocity_limits = Eigen::VectorXd::Constant(6, 0.5);
  Eigen::VectorXd acceleration_limits = Eigen::VectorXd::Constant(6, 1.0);
  // Shared velocity-box headroom policy for torso pose-bound rows.
  VelocityBoxHeadroomPolicy velocity_box_headroom;

  // Deprecated alias fields retained for backward compatibility.
  // These map to velocity_box_headroom.enabled/fraction in solve_position().
  // New code should use velocity_box_headroom.
  bool pose_bound_softening_enabled = false;
  double pose_bound_softening_fraction = 0.10;
};

/**
 * @brief Geometry shared by velocity- and acceleration-level relative-pose rows.
 *
 * Coordinates use T_ab = T_a^{-1} * T_b and are ordered as
 * [translation expressed in frame_a, log3(T_ab.rotation())]. Derivative-order
 * shaping and lifecycle remain solver-owned.
 */
struct RelativePoseConstraintDefinition {
  std::string frame_a;
  std::string frame_b;
  Eigen::Matrix<double, 6, 1> lower_bounds =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 1> upper_bounds =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 1> axis_mask =
      Eigen::Matrix<double, 6, 1>::Ones();
};

/**
 * @brief Geometry shared by velocity- and acceleration-level tight point rows.
 *
 * The constrained point is the named frame origin expressed in world
 * coordinates. Derivative-order policy is intentionally owned by each solver.
 */
struct TightPointConstraintDefinition {
  std::string frame_name;
  Eigen::Vector3d target_point = Eigen::Vector3d::Zero();
  double position_epsilon = 1e-5;
  Eigen::Vector3d axis_mask = Eigen::Vector3d::Ones();
};

/**
 * @brief Geometry shared by velocity- and acceleration-level tight frame rows.
 *
 * Coordinates use [world translation, log3(target_rotation^T * rotation)].
 * Derivative-order policy remains solver-owned.
 */
struct TightFramePoseConstraintDefinition {
  std::string frame_name;
  Eigen::Matrix4d target_pose = Eigen::Matrix4d::Identity();
  double position_epsilon = 1e-5;
  double orientation_epsilon = 1e-4;
  Eigen::Matrix<double, 6, 1> axis_mask =
      Eigen::Matrix<double, 6, 1>::Ones();
};

/**
 * @brief Fixed-reference torso pose bound geometry.
 *
 * Coordinates use:
 *   [world translation - reference translation,
 *    log3(reference_R^T * frame_R)]
 *
 * reference_pose is optional at the definition layer so callers can represent
 * incomplete input, but acceleration solvers require it to be set explicitly.
 */
struct TorsoPoseBoundDefinition {
  std::string frame_name;
  std::optional<Eigen::Matrix4d> reference_pose;
  Eigen::Matrix<double, 6, 1> lower_bounds =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 1> upper_bounds =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 1> axis_mask =
      Eigen::Matrix<double, 6, 1>::Ones();
};

// Position IK options
struct PositionIKOptions {
  double position_tolerance = 1e-3;    // Position error tolerance (meters)
  double orientation_tolerance = 1e-3; // Orientation error tolerance (radians)
  int max_iterations = 100;            // Maximum iterations
  double dt = 0.01;                    // Integration timestep
  double stagnation_tolerance =
      1e-6;                      // Minimum improvement required per iteration
  int stagnation_iterations = 5; // Max stagnant iterations before abort
  // Stagnation classification:
  // by default, stagnation exits are reported as kNoProgress instead of kInfeasible.
  // Disable only for backward-compatible status semantics.
  bool classify_stagnation_as_no_progress = true;
  // Optional seed-referenced bound tightening:
  // each iteration constrains dq to remain within seed_q ± v_limit*dt.
  bool limit_change_from_seed = false;

  // Nullspace control
  std::optional<Eigen::VectorXd>
      nullspace_bias;          // Target configuration for nullspace
  double nullspace_gain = 0.1; // Nullspace task gain/weight
  std::vector<int> nullspace_active_joints; // Empty = all joints active
  // Optional per-joint weights for nullspace bias. Size must match nv when
  // nullspace_active_joints is empty, else size must match active-joint count.
  std::optional<Eigen::VectorXd> nullspace_joint_weights;
  // Secondary torso objective and optional torso pose bounds.
  TorsoPoseConstraintOptions torso_constraint;

  // Step size limits (for stability)
  double max_linear_step = 0.3;  // Max meters per iteration
  double max_angular_step = 0.3; // Max radians per iteration
  double position_gain = 1.0;
  double orientation_gain = 1.0;

  // Primary EE objective solve behavior
  TaskSolveMode primary_solve_mode = TaskSolveMode::kScale;
  bool primary_allow_min_error_fallback = false;

  // Optional joint exclusions (e.g., lock torso joints in position IK).
  // Same nv-index convention as PositionStepOptions::excluded_joint_indices.
  std::vector<int> excluded_joint_indices;

  /// When true, automatically enable the solver's stall handler for this
  /// call. The handler counts consecutive stalled velocity solves (non-success
  /// with near-zero ||dq||) and temporarily relaxes/restores the effective
  /// collision min_distance. The nominal min_distance is read from the
  /// current collision constraint config. Default false (opt-in).
  bool stall_recovery = false;

  /// When true, enable elastic band joint limit expansion.
  /// Default false (opt-in).
  bool elastic_band = false;
};

// Options for solve_position_step() — lightweight struct for interactive loops.
// Field names mirror PositionIKOptions where applicable (same nv index
// convention as Task::set_excluded_joint_indices).
struct PositionStepOptions {
  double position_gain = 1.0;    // Multiplier on the linear error → velocity
  double orientation_gain = 1.0; // Multiplier on the angular error → velocity
  int max_steps = 1;             // Number of velocity-IK iterations
  /// Capture nominal collision checks and their backoff candidates for diagnosis.
  /// Disabled by default; records are sampled configurations, not swept volumes.
  bool record_collision_candidates = false;
  /// Capture the native velocity and nominal integrated configuration per step.
  /// These records precede candidate acceptance/backoff guards.
  bool record_velocity_candidates = false;
  /// Enforce each explicitly configured TaskTarget merit budget separately.
  /// Default false retains the same-priority aggregate merit contract.
  bool per_target_priority_budgets = false;
  double dt = -1.0;              // Integration timestep per step (≤0 → solver.dt)
  /// Optional caller-owned current generalized velocity (size nv). Required
  /// when a velocity-ZMP constraint is active so solve_position_step can form
  /// the physical finite-difference momentum rate without hidden solver state.
  /// Empty keeps the legacy position-step path for constraints that do not
  /// require explicit velocity state.
  Eigen::VectorXd current_joint_velocity;
  // Optional task-space speed caps (0 or negative = unlimited).
  double max_linear_speed = 0.0;  // m/s cap on ||v_linear||
  double max_angular_speed = 0.0; // rad/s cap on ||v_angular||
  /// Optional configuration-space cap for the whole solve_position_step call.
  /// When >0, q_solution is constrained so
  /// ||difference(current_q, q_solution)|| <= max_configuration_step_norm,
  /// regardless of solve mode or max_steps. This bounds the outer control tick
  /// while preserving the caller's selected hierarchy/fallback semantics.
  double max_configuration_step_norm = 0.0;
  /// Optional frame used only when comparing successive targets for stationary
  /// continuity. World-frame pose tasks are expressed in this frame before
  /// target-change detection; relative-frame tasks are already invariant and
  /// remain unchanged. This does not alter the target passed to IK.
  std::string continuity_reference_frame;
  /// Optional caller-owned command identity for stationary continuity.
  /// Values >= 0 override pose-derived target-change detection: the caller
  /// must increment the revision whenever the source command changes. This is
  /// useful when world-frame targets are re-derived from a moving or
  /// asynchronously sampled reference frame. The default -1 keeps automatic
  /// geometry-based detection.
  std::int64_t continuity_command_revision = -1;
  // Optional torso orientation task and torso pose bounds. Bounds are enforced
  // in solve_position_step via additional inequality rows, consistent with
  // solve_position semantics.
  TorsoPoseConstraintOptions torso_constraint;
  /// Same intent as PositionIKOptions::excluded_joint_indices: treat these
  /// nv-indices as inactive in solve_position_step without mutating registered
  /// task exclusion lists. Internally this maps to zero-velocity locks during
  /// each inner solve_velocity() call. Empty = no effect.
  std::vector<int> excluded_joint_indices;
  /// Enforce v_i = 0 in the velocity QP for these nv-indices (tight bounds +
  /// zero Jacobian columns on all objectives and inequality Jacobians). Empty =
  /// no effect. **Warning:** this alters the stacked QP (not equivalent to
  /// post-QP velocity masking) and can reroute motion onto other joints; for
  /// interactive ``solve_position_step`` loops, prefer
  /// ``integration_zero_velocity_indices`` unless you need reported
  /// ``joint_velocities`` to match the integrated step. Any index outside [0,
  /// nv) yields kInvalidInput at solve_position_step entry.
  std::vector<int> locked_joint_indices;
  /// After each inner solve_velocity(), set joint_velocities[i]=0 for these
  /// nv-indices before pinocchio::integrate (legacy “zero dq then integrate”).
  /// The QP may still assign non-zero velocity there. If an index is also in
  /// locked_joint_indices, the QP already yields zero; this pass is redundant.
  /// **Typical choice** for teleop / marker IK: use this field alone (leave
  /// ``locked_joint_indices`` empty) to match legacy mask-then-integrate
  /// behavior. Any index outside [0, nv) yields kInvalidInput at entry.
  std::vector<int> integration_zero_velocity_indices;
  /// When true, enable the solver's stall handler. The handler counts
  /// consecutive stalled velocity solves (non-success with near-zero ||dq||)
  /// and temporarily relaxes/restores the effective collision min_distance.
  /// The handler is enabled once and persists across successive
  /// solve_position_step calls so that stall counts accumulate correctly in
  /// outer loops (e.g. teleop ticks with max_steps=1). Call
  /// disable_stall_handler() explicitly to tear it down.
  /// Default false (opt-in).
  bool stall_recovery = false;
  /// When true, enable the elastic band joint limit expansion mechanism.
  /// The handler temporarily expands joint position limit margins when the
  /// solver is overconstrained by joint limits, keeping more DOFs active.
  /// The handler is enabled once and persists across successive
  /// solve_position_step calls. Uses proven defaults (delta_max=0.05).
  /// Default false (opt-in).
  bool elastic_band = false;
  // Bound scalar (nq=nv=1) joint displacement for the whole call to
  // initial_current_q ± effective_velocity_cap * outer dt, including adaptive
  // inner integration. Multiple/adaptive iterations do not certify arbitrary
  // outer hard-linear rows or acceleration/contact histories.
  bool limit_change_from_seed = false;
  // Optional early exit when progress is below threshold for consecutive steps.
  // Set <=0 to disable (default).
  int no_progress_max_steps = 0;
  double no_progress_error_tolerance = 1e-8;
  double no_progress_dq_norm_tolerance = 1e-8;
  // Adaptive dt: scale the integration timestep proportional to current
  // position error so large target jumps converge faster without tuning gains.
  //   effective_dt = clamp(dt * (pos_error / reference_distance), dt, dt * max_scale)
  // Keeps snappy far-from-target response while reverting to base dt near target.
  // Only active when adaptive_dt=true and adaptive_dt_reference_distance > 0.
  bool adaptive_dt = false;
  double adaptive_dt_max_scale = 5.0;            // Max multiplier on base dt
  double adaptive_dt_reference_distance = 0.05;  // Distance (m) where scale = 1.0
  /// Primary pose-task solve behavior for targets in this step (mirrors
  /// PositionIKOptions::primary_solve_mode). Applied to each active step target
  /// task at entry; does not mutate unrelated registered tasks.
  TaskSolveMode primary_solve_mode = TaskSolveMode::kScale;
  /// When true, multi-target solve_position_step re-runs once from the entry
  /// configuration with priority-0 SCALE/SCALE_ELASTIC pose tasks temporarily
  /// switched to MIN_ERROR if the primary attempt stalls with primary task
  /// scale collapse or NUMERICAL_ERROR under active collision/CoM constraints.
  /// Mirrors PositionIKOptions::primary_allow_min_error_fallback semantics.
  bool primary_allow_min_error_fallback = false;
  /// EXPERIMENTAL certified-bend budget copied onto each active step target
  /// task when primary_solve_mode == kCertifiedBend (same pattern as
  /// primary_solve_mode). Units: bend_epsilon in metres of position-error
  /// regression, bend_duration and bend_horizon in seconds, bend_total_budget
  /// in metre-seconds (integral of the regression). Zero budgets reduce
  /// exactly to SCALE.
  double bend_epsilon = 0.0;
  double bend_duration = 0.0;
  double bend_total_budget = 0.0;
  double bend_horizon = 1.0;
  /// Retry stalled or rejected, unchanged ordinary velocity commands once with strictly
  /// lower posture-only bands temporarily using MIN_ERROR. Primary targets,
  /// priorities and physical constraints are unchanged. Disabled by default.
  bool allow_best_effort_posture_retry = false;
  /// Try one extra solve with these nv-indices hard locked before the normal
  /// solve. The locked candidate is accepted when it is continuous and each
  /// active-target error component is either inside tolerance or still making
  /// meaningful progress; otherwise the normal solve runs from the original
  /// current_q. Candidate and fallback are each evaluated as one integration
  /// step so a lock-policy handoff cannot hide a multi-step jump inside one
  /// outer control tick. Empty = no extra solve.
  std::vector<int> preferred_locked_joint_indices;
  /// Primary pose-task solve mode used only by the preferred-lock candidate.
  TaskSolveMode preferred_lock_solve_mode = TaskSolveMode::kMinError;
  /// Maximum active-target position error allowed for the preferred-lock
  /// candidate (metres).
  double preferred_lock_tracking_tolerance = 0.035;
  /// Maximum active-target orientation error allowed for the preferred-lock
  /// candidate (radians). Set <=0 to disable this orientation gate.
  double preferred_lock_orientation_tolerance = 0.25;
  /// Maximum configuration step norm allowed for the preferred-lock candidate.
  /// Set <=0 to disable this continuity gate.
  double preferred_lock_max_step_norm = 0.35;
  /// Minimum fractional reduction required for each over-tolerance active-target
  /// error component before accepting a preferred-lock candidate that is still
  /// outside the final tracking tolerance.
  double preferred_lock_min_error_reduction_ratio = 0.02;
};

// Per-task target for multi-task solve_position_step().
struct TaskTarget {
  std::string task_name;
  Eigen::Matrix4d target_pose = Eigen::Matrix4d::Identity();
  double position_gain = 1.0;
  double orientation_gain = 1.0;
  Eigen::Matrix4d secondary_target_pose = Eigen::Matrix4d::Identity();
  bool has_secondary_target_pose = false;
  /// Admissible position error for acceleration-aware finite-step protection
  /// of a higher-priority task. Values <= 0 retain the default final-candidate
  /// guard without adding a viability row.
  double priority_position_tolerance = -1.0;
  /// Admissible orientation error for acceleration-aware finite-step
  /// protection of a higher-priority task. Values <= 0 retain the default
  /// final-candidate guard without adding a viability row.
  double priority_orientation_tolerance = -1.0;
};

struct PositionStepCollisionCandidate {
  std::string stage;
  Eigen::VectorXd reference_q;
  Eigen::VectorXd candidate_q;
  std::vector<double> reference_margins;
  std::vector<double> candidate_margins;
  double reference_min_distance = 0.0;
  double candidate_min_distance = 0.0;
  double global_distance_threshold = 0.0;
  bool floor_acceptable = false;
};

struct PositionStepVelocityCandidate {
  int step_index = 0;
  double integration_dt = 0.0;
  Eigen::VectorXd reference_q;
  Eigen::VectorXd solver_velocity;
  Eigen::VectorXd integrated_velocity;
  Eigen::VectorXd candidate_q;
  std::vector<double> task_scales;
};

// Position IK result
struct PositionIKResult : public VelocitySolverResult {
  std::vector<PositionStepCollisionCandidate> collision_candidates;
  std::vector<PositionStepVelocityCandidate> velocity_candidates;
  Eigen::VectorXd q_solution;               // Final joint configuration
  Eigen::Matrix4d achieved_pose;            // Final achieved pose
  double position_error = 0.0;              // Final position error
  double orientation_error = 0.0;           // Final orientation error
  int iterations_used = 0;                  // Number of iterations used
  std::vector<double> position_error_trace; // Per-iteration position error
  std::vector<double>
      orientation_error_trace; // Per-iteration orientation error

  /// Number of integration steps rejected because they would have created
  /// or deepened collision penetration.
  int collision_rejection_count = 0;
  /// Number of steps where a Jacobian-based escape nudge was applied to
  /// move the configuration out of collision penetration during a stall.
  int stall_escape_count = 0;
  /// True when solve_position_step intentionally returned the unchanged input
  /// configuration because a stationary or soft-infeasible command exhausted
  /// useful progress. Callers may accept this non-success result as a hold.
  bool position_step_hold_active = false;

  /// EXPERIMENTAL certified-bend diagnostics (names mirror elastic_band_*).
  /// True when a CERTIFIED_BEND target with a nonzero budget was handled.
  bool certified_bend_enabled = false;
  /// True when this step executed toward a committed bend waypoint.
  bool certified_bend_active = false;
  /// Position-error regression above the bend anchor after this step (m).
  double certified_bend_delta = 0.0;
  /// True on the step where a candidate bend was certified and committed.
  bool certified_bend_certificate_ok = false;
  /// True when the runtime monitor aborted the bend on this step.
  bool certified_bend_aborted = false;
  /// Reason for the abort ("epsilon", "duration", "budget"), else empty.
  std::string certified_bend_abort_reason;
  /// Candidate rollouts evaluated on this step (0 when no search ran).
  int certified_bend_candidates_evaluated = 0;
  /// Index of the best-scoring candidate plan of this step's search, -1 if none.
  int certified_bend_selected_plan = -1;
  /// Rollout steps spent by this step's search over all candidates.
  int certified_bend_rollout_steps = 0;
  /// Integral regression budget consumed toward the current goal (m*s).
  double certified_bend_budget_used = 0.0;
  /// True while an asynchronous certificate is still running on workers.
  bool certified_bend_search_pending = false;
  /// Wall time spent launching, joining and committing certificates (ms).
  double certified_bend_search_time_ms = 0.0;
  /// EXPERIMENTAL portfolio / detector / alarm diagnostics
  /// (docs/certified_bend_portfolio.md). Family of the committed plan on the
  /// commit step ("radial", "cone" or "v2a"; empty otherwise).
  std::string certified_bend_selected_family;
  /// The contact-cone gate fired in the search decided on this step.
  bool certified_bend_cone_used = false;
  /// Recurrence detector: recurrences counted toward the current goal.
  int certified_bend_recurrence_count = 0;
  /// Recurrence detector fired toward the current goal (latched until the
  /// goal changes). Intended as a trigger for a future escalation layer.
  bool certified_bend_recurrence_fired = false;
  /// LOG-ONLY alarm: on the commit step, every tested certified candidate
  /// failed the hand-back test. Never changes the committed plan.
  bool certified_bend_all_rejected_alarm = false;
  /// Candidates hand-back-tested for the alarm on this step (0 when off).
  int certified_bend_alarm_tested = 0;
};

/// Lightweight, derived bundle of diagnostics from a PositionIKResult.
///
/// Exposed in Python as ``PositionIKResult.diagnostics`` so wrappers can read
/// one object instead of scattered top-level fields. The struct holds copies,
/// not references, and does not add solver state.
struct SolveDiagnostics {
  /// Mirrors PositionIKResult::collision_rejection_count.
  int collision_rejection_count = 0;
  /// Mirrors PositionIKResult::stall_escape_count.
  int stall_escape_count = 0;
  /// Mirrors SolverResult::condition_number.
  double condition_number = 1.0;
  /// Mirrors SolverResult::task_scales.
  std::vector<double> task_scales;
  /// Mirrors SolverResult::task_used_fallback.
  std::vector<bool> task_used_fallback;
  /// Mirrors SolverResult::task_modes_effective.
  std::vector<TaskSolveMode> task_modes_effective;
  /// True when an existing intervention counter indicates a non-nominal solve.
  bool any_intervention = false;
  /// Mirrors VelocitySolverResult::weighted_advisory_available.
  bool weighted_advisory_available = false;
  /// Mirrors VelocitySolverResult::weighted_fallback_used.
  bool weighted_fallback_used = false;
  /// Mirrors VelocitySolverResult::weighted_advisory_v_norm.
  double weighted_advisory_v_norm = std::numeric_limits<double>::quiet_NaN();
  /// Mirrors VelocitySolverResult::weighted_advisory_pos_task_error_norm.
  double weighted_advisory_pos_task_error_norm =
      std::numeric_limits<double>::quiet_NaN();
  /// Mirrors VelocitySolverResult::weighted_advisory_ori_task_error_norm.
  double weighted_advisory_ori_task_error_norm =
      std::numeric_limits<double>::quiet_NaN();
  /// Mirrors VelocitySolverResult::weighted_advisory_condition_number.
  double weighted_advisory_condition_number =
      std::numeric_limits<double>::quiet_NaN();
  /// Mirrors VelocitySolverResult::advisor_position_weight_scale_current.
  double advisor_position_weight_scale_current = 1.0;
  /// Mirrors VelocitySolverResult::advisor_scale_adapt_active.
  bool advisor_scale_adapt_active = false;
  /// Mirrors VelocitySolverResult::active_task_layout.
  TaskLayout active_task_layout = TaskLayout::kSplit;
  /// Mirrors VelocitySolverResult::recovery_stage.
  SolverRecoveryStage recovery_stage = SolverRecoveryStage::kPrioritized;
  /// Mirrors VelocitySolverResult::binding_score.
  double binding_score = 0.0;
  /// Mirrors VelocitySolverResult preferred-lock candidate diagnostics.
  bool preferred_lock_attempted = false;
  bool preferred_lock_used = false;
  bool preferred_lock_fallback_used = false;
  SolverStatus preferred_lock_candidate_status = SolverStatus::kInvalidInput;
  double preferred_lock_candidate_position_error =
      std::numeric_limits<double>::quiet_NaN();
  double preferred_lock_candidate_orientation_error =
      std::numeric_limits<double>::quiet_NaN();
  double preferred_lock_candidate_step_norm =
      std::numeric_limits<double>::quiet_NaN();
  double preferred_lock_candidate_time_ms = 0.0;
};

/// Bundled runtime defaults for interactive solve loops.
///
/// Purely additive: existing setters and per-call PositionStepOptions remain
/// authoritative. KinematicsSolver::configure_runtime() stamps ``damping`` onto
/// the solver and stores the position-step fields so callers can materialize
/// fresh options through make_position_step_options().
struct SolverRuntimeConfig {
  /// Singular-value damping for the regularized pseudoinverse.
  double damping = 0.1;
  /// Opt in to improving feasible partial SCALE rates under the same bounds.
  bool refine_partial_scale = false;
  /// Default PositionStepOptions::max_steps value.
  int position_step_max_steps = 1;
  /// Default PositionStepOptions::adaptive_dt value.
  bool adaptive_dt = false;
  /// Default PositionStepOptions::adaptive_dt_max_scale value.
  double adaptive_dt_max_scale = 5.0;
  /// Default PositionStepOptions::adaptive_dt_reference_distance value.
  double adaptive_dt_reference_distance = 0.05;
  /// Enforce first-order non-worsening of scalar joint-limit slack once a
  /// finite limit enters joint_limit_non_worsening_margin. Default off.
  bool joint_limit_non_worsening_enabled = false;
  /// Activation distance from either finite scalar joint limit.
  double joint_limit_non_worsening_margin = 0.04;
  /// Enable read-only constrained weighted-advisor diagnostics. When true, each
  /// velocity solve also computes a weighted stacked MIN_ERROR candidate under
  /// the same hard constraints. The prioritized SNS output remains
  /// authoritative unless weighted_fallback_enabled also accepts the candidate.
  bool weighted_advisor_enabled = false;
  /// Allow the constrained weighted candidate to replace a non-success
  /// prioritized solve when the candidate satisfies the hard constraints.
  /// Default true; the candidate is computed lazily only after a non-success
  /// prioritized solve unless weighted_advisor_enabled is also true.
  bool weighted_fallback_enabled = true;
  /// Opt-in experimental pose recovery using tolerance-normalized error.
  bool normalized_pose_recovery_enabled = false;
  double normalized_pose_position_tolerance = 0.005;
  double normalized_pose_orientation_tolerance = 0.01;
  /// Experimental pose-solution guide; never replaces the current configuration.
  Eigen::VectorXd normalized_pose_recovery_reference;
  /// Multiplicative weight scale for FRAME_POSITION objectives in the
  /// diagnostic advisor only. Non-finite or negative values are treated as 1.0.
  double advisor_position_weight_scale = 1.0;
  /// Multiplicative weight scale for FRAME_ORIENTATION objectives in the
  /// diagnostic advisor only. Non-finite or negative values are treated as 1.0.
  double advisor_orientation_weight_scale = 1.0;
  /// Enable default-off advisor-scale PI adaptation for experiments. The
  /// adapted value affects only constrained weighted-advisor/fallback row
  /// weights; it never changes prioritized task targets or hard constraints.
  bool enable_advisor_scale_adapt = false;
  /// Integral gain for advisor-scale adaptation. Positive error means the
  /// weighted advisor's position residual ratio is above target, so the
  /// position weight is increased.
  double advisor_scale_adapt_ki = 0.25;
  /// Target residual ratio: pos_error / (pos_error + ori_error).
  double advisor_scale_adapt_target_ratio = 0.5;
  /// Lower bound for the adapted advisor position-weight scale.
  double advisor_scale_min = 0.25;
  /// Upper bound for the adapted advisor position-weight scale.
  double advisor_scale_max = 8.0;
  /// Minimum accumulated solver time between advisor-scale PI updates.
  double advisor_scale_epoch_s = 0.1;
  /// Enable opt-in stateful PoseTaskGroup layout switching. Auto-switch groups
  /// own both a merged FRAME_POSE task and split FRAME_POSITION/FRAME_ORIENTATION
  /// tasks; the solver toggles active tasks only at solve boundaries based on
  /// the previous constrained solve's binding score.
  bool enable_auto_task_layout = false;
  /// Switch from merged to split when binding_score exceeds this value.
  double auto_layout_binding_threshold_high = 0.30;
  /// Switch back from split to merged after cooldown_ticks consecutive scores
  /// below this value.
  double auto_layout_binding_threshold_low = 0.15;
  /// Hysteresis count for returning from split to merged.
  int auto_layout_cooldown_ticks = 20;
};

} // namespace embodik
