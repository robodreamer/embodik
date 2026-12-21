/**
 * @file kinematics_solver_bindings.cpp
 * @brief Python bindings for KinematicsSolver
 */

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <embodik/kinematics_solver.hpp>
#include <embodik/robot_model.hpp>
#include <embodik/tasks.hpp>

namespace nb = nanobind;
using namespace embodik;

namespace {

nb::list certified_bend_plans_to_python(
    const std::vector<certified_bend::CandidatePlan> &plans) {
  nb::list out;
  for (const auto &plan : plans) {
    nb::list waypoints;
    for (const auto &w : plan.waypoints) {
      waypoints.append(Eigen::Vector3d(w));
    }
    out.append(nb::make_tuple(certified_bend::candidate_family_name(plan.family),
                              waypoints));
  }
  return out;
}

void bind_certified_bend_portfolio(nb::module_ &m) {
  nb::module_ cb = m.def_submodule(
      "certified_bend_portfolio",
      "Pure helpers behind the CERTIFIED_BEND portfolio port (for tests and "
      "analysis). Plans are (family, [waypoints]) tuples.");
  cb.def(
      "radial_plans",
      [](const Eigen::Vector3d &p, const Eigen::Vector3d &goal, double anchor,
         double epsilon) {
        return certified_bend_plans_to_python(
            certified_bend::radial_plans(p, goal, anchor, epsilon));
      },
      nb::arg("position"), nb::arg("goal"), nb::arg("anchor"), nb::arg("epsilon"));
  cb.def(
      "v2a_plans",
      [](const Eigen::Vector3d &p, const Eigen::Vector3d &goal,
         const Eigen::Vector3d &n) {
        return certified_bend_plans_to_python(certified_bend::v2a_plans(p, goal, n));
      },
      nb::arg("position"), nb::arg("goal"), nb::arg("n_obs"));
  cb.def("tangent_basis", &certified_bend::tangent_basis, nb::arg("n"), nb::arg("ug"));
  cb.def("nnls", &certified_bend::nnls, nb::arg("A"), nb::arg("b"),
         nb::arg("max_iterations") = 300);
  cb.def(
      "project_direction",
      [](const Eigen::MatrixXd &C, const Eigen::MatrixXd &J, const Eigen::Vector3d &v,
         double mu) {
        const auto r = certified_bend::project_direction(C, J, v, mu);
        return nb::make_tuple(Eigen::VectorXd(r.qdot), Eigen::VectorXd(r.duals));
      },
      nb::arg("C"), nb::arg("J"), nb::arg("v"), nb::arg("mu") = 1e-3);
  cb.def("feasible_direction", &certified_bend::feasible_direction, nb::arg("C"),
         nb::arg("J"), nb::arg("u"));
  cb.def(
      "hull_min_norm",
      [](const Eigen::MatrixXd &C) {
        const auto r = certified_bend::hull_min_norm(C);
        return nb::make_tuple(r.tstar, r.peel);
      },
      nb::arg("C"));
  cb.def(
      "cone_arc",
      [](const Eigen::MatrixXd &C, const Eigen::MatrixXd &J, const Eigen::Vector3d &vp,
         const Eigen::Vector3d &ug, int samples) {
        const auto r = certified_bend::cone_arc(C, J, vp, ug, samples);
        const char *kind = r.kind == certified_bend::ConeArc::Kind::kArc    ? "arc"
                           : r.kind == certified_bend::ConeArc::Kind::kFull ? "full"
                                                                            : "none";
        return nb::make_tuple(kind, Eigen::Vector3d(r.r1), Eigen::Vector3d(r.r2),
                              Eigen::Vector3d(r.e1), Eigen::Vector3d(r.e2));
      },
      nb::arg("C"), nb::arg("J"), nb::arg("vp"), nb::arg("ug"), nb::arg("samples") = 24);
  cb.def(
      "portfolio_plans",
      [](const Eigen::Vector3d &p, const Eigen::Vector3d &goal, double anchor,
         double epsilon, const Eigen::MatrixXd &rows, int distinct_keys,
         const Eigen::MatrixXd &frame_jacobian, const Eigen::Vector3d &contact_normal) {
        certified_bend::ContactAnalysis contacts;
        contacts.rows = rows;
        contacts.distinct_keys = distinct_keys;
        contacts.frame_jacobian = frame_jacobian;
        contacts.contact_normal = contact_normal;
        contacts.has_contact = true;
        certified_bend::PortfolioInfo info;
        auto plans = certified_bend::portfolio_plans(p, goal, anchor, epsilon,
                                                     contacts, &info);
        nb::dict d;
        d["cone_used"] = info.cone_used;
        d["radial"] = info.radial;
        d["cone"] = info.cone;
        d["v2a"] = info.v2a;
        return nb::make_tuple(certified_bend_plans_to_python(plans), d);
      },
      nb::arg("position"), nb::arg("goal"), nb::arg("anchor"), nb::arg("epsilon"),
      nb::arg("rows"), nb::arg("distinct_keys"), nb::arg("frame_jacobian"),
      nb::arg("contact_normal"));
  nb::class_<certified_bend::RecurrenceDetector>(cb, "RecurrenceDetector")
      .def(nb::init<int, int, int, std::size_t>(), nb::arg("window_ticks") = 25,
           nb::arg("k") = 2, nb::arg("lookback") = 50, nb::arg("max_history") = 8192)
      .def("sample", &certified_bend::RecurrenceDetector::sample, nb::arg("idx"),
           nb::arg("code"),
           "Record tick idx (consecutive from 0) with its row code (-2 = not "
           "sampled, -1 = none). Returns the firing tick once fired.")
      .def("register_attempt", &certified_bend::RecurrenceDetector::register_attempt,
           nb::arg("idx_attempt"), nb::arg("idx_end"))
      .def("row_before", &certified_bend::RecurrenceDetector::row_before, nb::arg("idx"))
      .def_prop_ro("count", &certified_bend::RecurrenceDetector::count)
      .def_prop_ro("fired", &certified_bend::RecurrenceDetector::fired)
      .def_prop_ro("pending", &certified_bend::RecurrenceDetector::pending)
      .def_prop_ro("window_ticks", &certified_bend::RecurrenceDetector::window_ticks)
      .def_prop_ro("k", &certified_bend::RecurrenceDetector::k);
  nb::class_<certified_bend::HandbackRule>(cb, "HandbackRule")
      .def(nb::init<>())
      .def_rw("horizon_ticks", &certified_bend::HandbackRule::horizon_ticks)
      .def_rw("window_ticks", &certified_bend::HandbackRule::window_ticks)
      .def_rw("min_windows", &certified_bend::HandbackRule::min_windows)
      .def_rw("sample_every", &certified_bend::HandbackRule::sample_every)
      .def_rw("tail_ticks", &certified_bend::HandbackRule::tail_ticks);
  nb::class_<certified_bend::HandbackWindows>(cb, "HandbackWindows")
      .def(nb::init<const certified_bend::HandbackRule &>(), nb::arg("rule"))
      .def("observe", &certified_bend::HandbackWindows::observe, nb::arg("t"),
           nb::arg("stall_row_bound"))
      .def("goal_reached", &certified_bend::HandbackWindows::goal_reached)
      .def_prop_ro("rejected", &certified_bend::HandbackWindows::rejected)
      .def_prop_ro("bound_windows", &certified_bend::HandbackWindows::bound_windows);
}

} // namespace

void bind_kinematics_solver(nb::module_ &m) {
  bind_certified_bend_portfolio(m);
  nb::enum_<CertifiedBendCandidateSet>(m, "CertifiedBendCandidateSet")
      .value("DEFAULT", CertifiedBendCandidateSet::kDefault)
      .value("PORTFOLIO", CertifiedBendCandidateSet::kPortfolio);
  const auto solve_position_step_single =
      static_cast<PositionIKResult (KinematicsSolver::*)(
          const Eigen::VectorXd &, const Eigen::Matrix4d &,
          const std::string &, const PositionStepOptions &)>(
          &KinematicsSolver::solve_position_step);
  const auto solve_position_step_multi =
      static_cast<PositionIKResult (KinematicsSolver::*)(
          const Eigen::VectorXd &, const std::vector<TaskTarget> &,
          const PositionStepOptions &)>(&KinematicsSolver::solve_position_step);

  nb::class_<CollisionPairFloor>(m, "CollisionPairFloor")
      .def_ro("geometry_a", &CollisionPairFloor::geometry_a)
      .def_ro("geometry_b", &CollisionPairFloor::geometry_b)
      .def_ro("minimum_distance", &CollisionPairFloor::minimum_distance)
      .def_ro("persistent_floor_m", &CollisionPairFloor::persistent_floor_m);

  nb::class_<CollisionPairDistance>(m, "CollisionPairDistance")
      .def_ro("geometry_a", &CollisionPairDistance::geometry_a)
      .def_ro("geometry_b", &CollisionPairDistance::geometry_b)
      .def_ro("distance", &CollisionPairDistance::distance)
      .def_ro("minimum_distance", &CollisionPairDistance::minimum_distance)
      .def_ro("persistent_floor_m", &CollisionPairDistance::persistent_floor_m);

  nb::class_<KinematicsSolver::CollisionDebugInfo>(m, "CollisionDebugInfo")
      .def_prop_ro("object_a",
                   [](const KinematicsSolver::CollisionDebugInfo &self) {
                     return self.object_a;
                   })
      .def_prop_ro("object_b",
                   [](const KinematicsSolver::CollisionDebugInfo &self) {
                     return self.object_b;
                   })
      .def_prop_ro("point_a_world",
                   [](const KinematicsSolver::CollisionDebugInfo &self) {
                     return self.point_a_world;
                   })
      .def_prop_ro("point_b_world",
                   [](const KinematicsSolver::CollisionDebugInfo &self) {
                     return self.point_b_world;
                   })
      .def_prop_ro("distance",
                   [](const KinematicsSolver::CollisionDebugInfo &self) {
                     return self.distance;
                   });

  nb::enum_<ContactType>(m, "ContactType")
      .value("POINT_CONTACT", ContactType::kPointContact)
      .value("RIGID_CONTACT", ContactType::kRigidContact);

  nb::class_<KinematicsSolver>(
      m, "KinematicsSolver",
      "High-level kinematics solver providing simple API for IK problems")
      .def(nb::init<std::shared_ptr<RobotModel>>(), nb::arg("robot"),
           "Create a kinematics solver for the given robot model")

      // Task management
      .def("add_frame_task", &KinematicsSolver::add_frame_task, nb::arg("name"),
           nb::arg("frame_name"), nb::arg("task_type") = TaskType::FRAME_POSE,
           "Add a frame tracking task")

      .def("add_com_task", &KinematicsSolver::add_com_task, nb::arg("name"),
           "Add a center of mass tracking task")

      .def("add_centroidal_momentum_task",
           &KinematicsSolver::add_centroidal_momentum_task, nb::arg("name"),
           "Add an absolute centroidal momentum tracking task")

      .def(
          "add_posture_task",
          [](KinematicsSolver &self, const std::string &name) {
            return self.add_posture_task(name);
          },
          nb::arg("name"), "Add a posture regularization task for all joints")

      .def(
          "add_posture_task",
          [](KinematicsSolver &self, const std::string &name,
             const std::vector<int> &controlled_joints) {
            return self.add_posture_task(name, controlled_joints);
          },
          nb::arg("name"), nb::arg("controlled_joints"),
          "Add a posture regularization task for specific joints")

      .def("add_manipulability_task",
           &KinematicsSolver::add_manipulability_task, nb::arg("name"),
           nb::arg("frame_name"),
           nb::arg("frame_task_type") = TaskType::FRAME_POSITION,
           "Add a regularized frame manipulability gradient task")

      .def("add_joint_limit_avoidance_task",
           &KinematicsSolver::add_joint_limit_avoidance_task, nb::arg("name"),
           nb::arg("controlled_joint_indices") = std::vector<int>{},
           "Add a smooth joint-limit avoidance task")

      .def("add_joint_task", &KinematicsSolver::add_joint_task, nb::arg("name"),
           nb::arg("joint_name"), nb::arg("target_value") = 0.0,
           "Add a single joint tracking task")

      .def("add_relative_frame_task",
           &KinematicsSolver::add_relative_frame_task, nb::arg("name"),
           nb::arg("frame_a"), nb::arg("frame_b"),
           "Add a relative frame task (tracks T_a^{-1} * T_b)")

      .def("add_absolute_frame_task",
           &KinematicsSolver::add_absolute_frame_task, nb::arg("name"),
           nb::arg("frame_a"), nb::arg("frame_b"),
           nb::arg("alpha") = 0.5,
           "Add an absolute frame task (weighted average of two frames)")

      .def("add_pose_task_group", &KinematicsSolver::add_pose_task_group,
           nb::arg("name"), nb::arg("tcp_frame"),
           nb::arg("base_priority") = 0,
           nb::arg("rotation_priority_offset") = 1,
           nb::arg("merged_pose") = false,
           nb::arg("auto_switch") = false,
           "Add a pose task group adapter backed by regular frame tasks")

      .def("pose_task_group", &KinematicsSolver::pose_task_group,
           nb::arg("name"), "Get a pose task group by name")

      .def(
          "configure_relative_pose_constraint",
          [](KinematicsSolver &self, const std::string &frame_a,
             const std::string &frame_b, const Eigen::VectorXd &lower_bounds,
             const Eigen::VectorXd &upper_bounds,
             const Eigen::VectorXd &axis_mask) {
            self.configure_relative_pose_constraint(frame_a, frame_b,
                                                    lower_bounds, upper_bounds,
                                                    axis_mask);
          },
          nb::arg("frame_a"), nb::arg("frame_b"), nb::arg("lower_bounds"),
          nb::arg("upper_bounds"),
          nb::arg("axis_mask") = Eigen::VectorXd(),
          "Configure a relative pose inequality constraint.\n\n"
          "Constrains each masked axis of T_a^{-1} * T_b to stay within\n"
          "the given bounds. Uses relative Jacobian as QP inequality rows.\n\n"
          "Args:\n"
          "  frame_a: Reference frame name\n"
          "  frame_b: Target frame name\n"
          "  lower_bounds: 6D lower bounds (pos xyz + ori xyz)\n"
          "  upper_bounds: 6D upper bounds (pos xyz + ori xyz)\n"
          "  axis_mask: 6D mask (1=constrained, 0=free). Empty = all.")

      .def("clear_relative_pose_constraint",
           &KinematicsSolver::clear_relative_pose_constraint,
           "Disable relative pose constraint")

      .def("remove_task", &KinematicsSolver::remove_task, nb::arg("name"),
           "Remove a task by name")

      .def("clear_tasks", &KinematicsSolver::clear_tasks, "Remove all tasks")
      .def("clear_all_target_velocities",
           &KinematicsSolver::clear_all_target_velocities,
           "Clear direct target velocities on all registered tasks.")

      .def("set_collision_trajectory_floor_anchor", &KinematicsSolver::set_collision_trajectory_floor_anchor,
           nb::arg("q"), nb::arg("tolerance") = 1e-9,
           "Anchor original named-pair floors until explicitly cleared; velocity-only position stepping")
      .def("clear_collision_trajectory_floor_anchor", &KinematicsSolver::clear_collision_trajectory_floor_anchor)
      .def("has_collision_trajectory_floor_anchor", &KinematicsSolver::has_collision_trajectory_floor_anchor)
      .def("get_collision_trajectory_floor_tolerance", &KinematicsSolver::get_collision_trajectory_floor_tolerance)
      .def("enable_problem_tracing", &KinematicsSolver::enable_problem_tracing,
           nb::arg("enabled") = true,
           "Enable diagnostic snapshots of nominal backend calls and priority checks; off by default")
      .def("get_last_problem_trace", &KinematicsSolver::get_last_problem_trace,
           "Return an owned snapshot for the latest velocity or position-step request")
      .def("get_task", &KinematicsSolver::get_task, nb::arg("name"),
           "Get a task by name")

      // Solving
      .def("solve_velocity", &KinematicsSolver::solve_velocity,
           nb::arg("current_q") = Eigen::VectorXd(),
           nb::arg("apply_limits") = true,
           nb::arg("stall_recovery") = false,
           nb::call_guard<nb::gil_scoped_release>(),
           "Solve for joint velocities without integration. Returns velocities "
           "and identifies saturated joints. When stall_recovery=True, "
           "enables automatic stall detection and collision-margin relaxation "
           "/ restoration. The handler stays active across calls so stall "
           "counts accumulate correctly in user loops.")
      .def("solve_velocity_with_state",
           &KinematicsSolver::solve_velocity_with_state, nb::arg("current_q"),
           nb::arg("current_dq"), nb::arg("apply_limits") = true,
           nb::arg("stall_recovery") = false,
           nb::call_guard<nb::gil_scoped_release>(),
           "Solve velocity IK with explicit current joint velocity state. "
           "Required when velocity-ZMP constraints are enabled.")
      .def(
          "solve_velocity_dq",
          [](KinematicsSolver &self, const Eigen::VectorXd &current_q,
             bool apply_limits, bool stall_recovery) {
            auto r = self.solve_velocity(current_q, apply_limits,
                                         stall_recovery);
            return r.joint_velocities;
          },
          nb::arg("current_q") = Eigen::VectorXd(),
          nb::arg("apply_limits") = true,
          nb::arg("stall_recovery") = false,
          "Solve for joint velocities and return only dq as a NumPy array. "
          "When stall_recovery=True, enables automatic stall handler.")

      // Configuration
      .def("enable_velocity_limits", &KinematicsSolver::enable_velocity_limits,
           nb::arg("enable"), "Enable or disable velocity limit constraints")

      .def("set_joint_velocity_limit",
           &KinematicsSolver::set_joint_velocity_limit, nb::arg("nv_idx"),
           nb::arg("limit"),
           "Override one joint's velocity limit (nv index); throttles that joint "
           "so the solver recruits other DOFs to keep tracking")

      .def("clear_joint_velocity_limit_overrides",
           &KinematicsSolver::clear_joint_velocity_limit_overrides,
           "Clear all per-joint velocity-limit overrides")

      .def("set_joint_metric_weights",
           &KinematicsSolver::set_joint_metric_weights, nb::arg("weights"),
           "Soft per-joint joint-space metric (size nv): higher weight => that "
           "joint contributes less to the achieved task motion (weighted "
           "least-norm). All-ones is a no-op. Torso-vs-arm contribution knob.")

      .def("clear_joint_metric_weights",
           &KinematicsSolver::clear_joint_metric_weights,
           "Clear the joint-space metric (restore unweighted solve)")

      .def("enable_position_limits", &KinematicsSolver::enable_position_limits,
           nb::arg("enable"), "Enable or disable position limit constraints")

      .def("enable_acceleration_limits",
           &KinematicsSolver::enable_acceleration_limits, nb::arg("enable"),
           "Enable or disable inter-tick acceleration limit constraints")

      .def("get_acceleration_limits_enabled",
           &KinematicsSolver::get_acceleration_limits_enabled,
           "Return whether inter-tick acceleration limits are enabled")

      .def("set_acceleration_limits",
           &KinematicsSolver::set_acceleration_limits, nb::arg("limits"),
           "Set per-joint acceleration limits (rad/s^2)")

      .def("set_previous_joint_velocities",
           &KinematicsSolver::set_previous_joint_velocities,
           nb::arg("velocities"),
           "Synchronize acceleration state to the joint velocity applied by "
           "the outer controller")

      .def("get_previous_joint_velocities",
           &KinematicsSolver::get_previous_joint_velocities,
           "Return the joint velocity used as the acceleration reference")

      .def("set_base_position_bounds",
           &KinematicsSolver::set_base_position_bounds, nb::arg("lower"),
           nb::arg("upper"), "Set floating-base position bounds (3D)")

      .def("set_base_orientation_bounds",
           &KinematicsSolver::set_base_orientation_bounds, nb::arg("lower"),
           nb::arg("upper"),
           "Set floating-base orientation bounds (3D, in velocity space)")

      .def("clear_base_bounds", &KinematicsSolver::clear_base_bounds,
           "Clear floating-base bounds (use unlimited bounds)")

      .def("configure_centroidal_momentum_bounds",
           &KinematicsSolver::configure_centroidal_momentum_bounds,
           nb::arg("lower_h"), nb::arg("upper_h"),
           nb::arg("axis_mask") = Eigen::VectorXd(),
           "Configure hard selected-axis bounds on Ag(q) @ dq_command")
      .def("clear_centroidal_momentum_bounds",
           &KinematicsSolver::clear_centroidal_momentum_bounds,
           "Disable hard centroidal momentum bounds")
      .def(
          "get_centroidal_momentum_bounds",
          [](const KinematicsSolver &self) {
            return nb::make_tuple(
                self.get_centroidal_momentum_bounds_lower(),
                self.get_centroidal_momentum_bounds_upper(),
                self.get_centroidal_momentum_bounds_axis_mask());
          },
          "Return (lower_h, upper_h, axis_mask) for configured hard "
          "centroidal momentum bounds")
      .def("configure_capture_point_constraint",
           &KinematicsSolver::configure_capture_point_constraint,
           nb::arg("support_polygon"), nb::arg("margin") = 0.0,
           nb::arg("frame_name") = "world", nb::arg("height") = -1.0,
           nb::arg("omega") = -1.0, nb::arg("gravity_z") = -9.81,
           "Configure capture-point support-polygon constraint on commanded "
           "CoM velocity. The support frame must be world or structurally "
           "root-fixed.")
      .def("clear_capture_point_constraint",
           &KinematicsSolver::clear_capture_point_constraint,
           "Disable capture-point constraint")
      .def("configure_velocity_zmp_constraint",
           &KinematicsSolver::configure_velocity_zmp_constraint,
           nb::arg("support_polygon"), nb::arg("margin") = 0.0,
           nb::arg("frame_name") = "world", nb::arg("fz_min") = 1.0,
           nb::arg("gravity_z") = -9.81,
           "Configure physical finite-difference velocity-ZMP support rows. "
           "Subsequent solves must use solve_velocity_with_state() with "
           "explicit current_dq.")
      .def("clear_velocity_zmp_constraint",
           &KinematicsSolver::clear_velocity_zmp_constraint,
           "Disable velocity-ZMP constraint")
      .def(
          "evaluate_capture_point_constraint",
          [](KinematicsSolver &self, const Eigen::VectorXd &q,
             const Eigen::VectorXd &dq) {
            auto debug = self.evaluate_capture_point_constraint(q, dq);
            nb::dict out;
            out["status"] = debug.status;
            out["message"] = debug.message;
            out["point"] = debug.point;
            out["slacks"] = debug.slacks;
            out["force_z"] = debug.force_z;
            return out;
          },
          nb::arg("current_q"), nb::arg("dq_command"),
          "Evaluate capture-point constraint debug data without mutating "
          "solver state")
      .def(
          "evaluate_velocity_zmp_constraint",
          [](KinematicsSolver &self, const Eigen::VectorXd &q,
             const Eigen::VectorXd &current_dq,
             const Eigen::VectorXd &dq_command) {
            auto debug =
                self.evaluate_velocity_zmp_constraint(q, current_dq, dq_command);
            nb::dict out;
            out["status"] = debug.status;
            out["message"] = debug.message;
            out["point"] = debug.point;
            out["slacks"] = debug.slacks;
            out["force_z"] = debug.force_z;
            return out;
          },
          nb::arg("current_q"), nb::arg("current_dq"), nb::arg("dq_command"),
          "Evaluate velocity-ZMP debug data without mutating solver state")

      // Position IK methods
      .def("solve_position", &KinematicsSolver::solve_position,
           nb::arg("seed_q"), nb::arg("target_pose"), nb::arg("frame_name"),
           nb::arg("options") = PositionIKOptions(),
           nb::call_guard<nb::gil_scoped_release>(),
           "Solve position-level IK to reach target pose. With "
           "options.classify_stagnation_as_no_progress=True, stagnation exits "
           "return SolverStatus.NO_PROGRESS.")

      .def("solve_position_step", solve_position_step_single,
           nb::arg("current_q"), nb::arg("target_pose"),
           nb::arg("frame_task_name"),
           nb::arg("options") = PositionStepOptions(),
           nb::call_guard<nb::gil_scoped_release>(),
           "Stepping position IK using the solver's registered tasks. "
           "Sets the target pose on the named FrameTask, computes pose "
           "error internally, scales it by position_gain / "
           "orientation_gain, calls solve_velocity() up to max_steps "
           "times, integrating after each step. The task weight is left "
           "untouched. Unlike solve_position(), this does not create "
           "temporary tasks. The recovery state machine (stuck detection, "
           "collision homotopy, etc.) is automatically exercised. Optional "
           "no-progress detection can return SolverStatus.NO_PROGRESS. If a "
           "SCALE-family primary task is soft-infeasible, keeps a large "
           "residual, and only produces self-motion, the step returns "
           "SolverStatus.NO_PROGRESS with q_solution held at current_q. "
           "Preferred-lock candidate/fallback policy handoffs are evaluated "
           "as a single integration step from the entry configuration.")
      .def(
          "solve_position_step",
          [](KinematicsSolver &self, const Eigen::VectorXd &current_q,
             const pinocchio::SE3 &target_pose,
             const std::string &frame_task_name,
             const PositionStepOptions &options) {
            return self.solve_position_step(current_q,
                                            target_pose.toHomogeneousMatrix(),
                                            frame_task_name, options);
          },
          nb::arg("current_q"), nb::arg("target_pose"),
          nb::arg("frame_task_name"),
          nb::arg("options") = PositionStepOptions(),
          nb::call_guard<nb::gil_scoped_release>(),
          "Stepping position IK overload that accepts SE3/Rt directly. "
          "Equivalent to passing target_pose.homogeneous().")
      .def("solve_position_step", solve_position_step_multi,
           nb::arg("current_q"), nb::arg("targets"),
           nb::arg("options") = PositionStepOptions(),
           nb::call_guard<nb::gil_scoped_release>(),
           "Stepping position IK for multiple registered pose tasks. "
           "Each TaskTarget carries task_name, target_pose, and per-task "
           "position/orientation gains. For each step, all task target "
           "velocities are computed from pose errors, then solve_velocity() "
           "is called once to preserve coordinated multi-task behavior. If "
           "the primary SCALE-family target is soft-infeasible, keeps a large "
           "residual, and only produces self-motion, the step returns "
           "SolverStatus.NO_PROGRESS with q_solution held at current_q. "
           "Preferred-lock candidate/fallback policy handoffs are evaluated "
           "as a single integration step from the entry configuration.")

      .def("solve_position_in_tcp", &KinematicsSolver::solve_position_in_tcp,
           nb::arg("seed_q"), nb::arg("relative_target"), nb::arg("frame_name"),
           nb::arg("options") = PositionIKOptions(),
           nb::call_guard<nb::gil_scoped_release>(),
           "Solve position-level IK with target relative to TCP frame")

      .def_prop_rw("dt", &KinematicsSolver::get_dt, &KinematicsSolver::set_dt,
                   "Time step for velocity integration")

      .def("set_tolerance", &KinematicsSolver::set_tolerance,
           nb::arg("tolerance"),
           "Set singular-value damping threshold for the regularized "
           "pseudoinverse (default 0.1).")
      .def("set_regularization_epsilon",
           &KinematicsSolver::set_regularization_epsilon, nb::arg("epsilon"),
           "Alias of set_tolerance(): set singular-value damping threshold "
           "for the regularized pseudoinverse.")
      .def("set_constraint_tolerance",
           &KinematicsSolver::set_constraint_tolerance, nb::arg("epsilon"),
           "Set constraint violation deadband and COD pseudoinverse "
           "relative threshold (VelocitySolverConfig.epsilon).")

      .def("enable_timing_breakdown",
           &KinematicsSolver::enable_timing_breakdown, nb::arg("enable"),
           "Enable/disable detailed timing breakdown fields in "
           "VelocitySolverResult")

      .def("set_max_iterations", &KinematicsSolver::set_max_iterations,
           nb::arg("max_iter"), "Set maximum solver iterations")

      .def("set_damping", &KinematicsSolver::set_damping, nb::arg("damping"),
           "Set singularity robust damping factor")
      .def("configure_runtime", &KinematicsSolver::configure_runtime,
           nb::arg("config"),
           "Apply bundled runtime defaults. Stamps damping immediately and "
           "stores position-step defaults for make_position_step_options().")
      .def("reset_adaptive_state", &KinematicsSolver::reset_adaptive_state,
           "Reset default-off stateful runtime adapters without changing the "
           "stored runtime configuration.")
      .def(
          "runtime_config",
          [](const KinematicsSolver &self) { return self.runtime_config(); },
          "Return the last-applied runtime defaults.")
      .def("make_position_step_options",
           &KinematicsSolver::make_position_step_options,
           "Return fresh PositionStepOptions populated from runtime defaults.")
      .def("set_limit_recovery_gain",
           &KinematicsSolver::set_limit_recovery_gain, nb::arg("gain"),
           "Set joint limit recovery gain in [0, 1]")
      .def("set_limit_recovery_hysteresis",
           &KinematicsSolver::set_limit_recovery_hysteresis,
           nb::arg("enter_epsilon"), nb::arg("exit_epsilon"),
           "Set enter/exit hysteresis epsilons for joint-limit recovery.")
      .def("set_limit_exit_release_margin",
           &KinematicsSolver::set_limit_exit_release_margin, nb::arg("margin"),
           "Set release margin that relaxes tiny post-limit recovery forcing.")
      .def("enable_saturation_exit_behavior",
           &KinematicsSolver::enable_saturation_exit_behavior, nb::arg("enable"),
           "Enable velocity-box softening near limits (disabled by default).")
      .def("saturation_exit_behavior_enabled",
           &KinematicsSolver::saturation_exit_behavior_enabled,
           "Return whether saturation-exit softening is enabled.")
      .def("set_solver_recovery_enabled",
           &KinematicsSolver::set_solver_recovery_enabled, nb::arg("enable"),
           "Deprecated no-op. Recovery state machine has been removed.")
      .def("solver_recovery_enabled",
           &KinematicsSolver::solver_recovery_enabled,
           "Deprecated no-op. Always returns False.")
      .def("enable_position_ik_debug",
           &KinematicsSolver::enable_position_ik_debug, nb::arg("enable"),
           "Enable verbose logging for position IK iterations")

      .def(
          "configure_collision_constraint",
          [](KinematicsSolver &self, double min_distance,
             const std::vector<std::pair<std::string, std::string>>
                 &include_pairs,
             const std::vector<std::pair<std::string, std::string>>
                 &exclude_pairs,
             bool nearest_points_all_pairs,
             int max_constraints) {
            self.configure_collision_constraint(min_distance, include_pairs,
                                                exclude_pairs,
                                                nearest_points_all_pairs,
                                                max_constraints);
          },
          nb::arg("min_distance"),
          nb::arg("include_pairs") =
              std::vector<std::pair<std::string, std::string>>{},
          nb::arg("exclude_pairs") =
              std::vector<std::pair<std::string, std::string>>{},
          nb::arg("nearest_points_all_pairs") = true,
          nb::arg("max_constraints") = 1,
          "Enable collision avoidance with optional include/exclude geometry "
          "pair filters.\n\n"
          "Args:\n"
          "  min_distance: Minimum separation distance to enforce (metres).\n"
          "  include_pairs: List of (geom_a, geom_b) tuples to consider "
          "(empty = all).\n"
          "  exclude_pairs: List of (geom_a, geom_b) tuples to ignore.\n"
          "  nearest_points_all_pairs: If False, compute nearest points only "
          "for the selected pair.\n"
          "  max_constraints: Nominal QP collision-row budget. Each row "
          "protects one of the closest pairs independently. Penetrating pairs "
          "and pairs at a non-worsening recovery floor remain active even when "
          "that exceeds the budget. Defaults to 1. Values of 3-5 are "
          "recommended for complex robots with multiple tight-clearance "
          "regions (e.g. base/leg and arm/torso simultaneously).")

      .def(
          "add_collision_constraint",
          [](KinematicsSolver &self,
             const std::vector<std::pair<std::string, std::string>> &link_pairs,
             double min_distance) {
            self.add_collision_constraint(link_pairs, min_distance);
          },
          nb::arg("link_pairs"), nb::arg("min_distance") = 0.05,
          "Convenience helper to enable collision avoidance using a specific "
          "set of link pairs.")

      .def("set_collision_min_distance",
           &KinematicsSolver::set_collision_min_distance,
           nb::arg("min_distance"),
           "Update only the min_distance of an already-configured collision "
           "constraint without rebuilding pair masks. Returns True if "
           "updated, False if no constraint exists.")
      .def("get_collision_min_distance",
           &KinematicsSolver::get_collision_min_distance,
           "Read the current collision min_distance. Returns -1 if no "
           "collision constraint is active.")
      .def("set_proximity_gated_collision_activation_enabled",
           &KinematicsSolver::set_proximity_gated_collision_activation_enabled,
           nb::arg("enabled"),
           "Enable/disable proximity-gated collision-row activation without "
           "changing multiplier or margin values.")
      .def("get_proximity_gated_collision_activation_enabled",
           &KinematicsSolver::get_proximity_gated_collision_activation_enabled,
           "Get whether proximity-gated collision-row activation is enabled.")
      .def("set_collision_constraint_activation_multiplier",
           &KinematicsSolver::set_collision_constraint_activation_multiplier,
           nb::arg("multiplier"),
           "Set proximity-gated collision-row activation multiplier.\n\n"
           "Effective activation margin is multiplier * min_distance.\n"
           "Values <= 0 disable gating and preserve legacy row-emission "
           "behavior.")
      .def("get_collision_constraint_activation_multiplier",
           &KinematicsSolver::get_collision_constraint_activation_multiplier,
           "Get collision-row activation multiplier.")
      .def("get_collision_constraint_activation_margin",
           &KinematicsSolver::get_collision_constraint_activation_margin,
           "Get effective collision-row activation margin in meters.")
      .def("clear_collision_constraint",
           &KinematicsSolver::clear_collision_constraint,
           "Disable collision avoidance constraint.")
      .def("set_collision_pair_min_distance",
           &KinematicsSolver::set_collision_pair_min_distance,
           nb::arg("link_a"), nb::arg("link_b"), nb::arg("min_distance"),
           nb::arg("activate_when_clear") = true,
           "Set a custom minimum distance for all collision geometry pairs whose\n"
           "parent frame name contains link_a and link_b respectively.\n\n"
           "activate_when_clear=True (default): the override is pending until the\n"
           "pair first achieves the desired clearance during a solve, then latches\n"
           "on permanently. Safe to call from any starting configuration.\n\n"
           "activate_when_clear=False: override takes effect immediately (use when\n"
           "the robot is already above the threshold and you need instant effect).\n\n"
           "Call after configure_collision_constraint().")
      .def("clear_collision_pair_min_distance",
           &KinematicsSolver::clear_collision_pair_min_distance,
           nb::arg("link_a"), nb::arg("link_b"),
           "Remove per-pair min_distance overrides for link_a/link_b geometry pairs.\n"
           "Affected pairs revert to the global min_distance.")
      .def("get_collision_pair_min_distance_overrides",
           &KinematicsSolver::get_collision_pair_min_distance_overrides,
           "Return list of (pair_key, min_distance) tuples for all active per-pair overrides.")
      // ---- Tunable collision boundary parameters (for sweep / autoresearch) ----
      .def("set_collision_repulsion_deadband",
           &KinematicsSolver::set_collision_repulsion_deadband, nb::arg("metres"),
           "Width (m) of the explicit no-approach band above the effective "
           "collision target. Default 0; the construction reserve still limits "
           "approach near the boundary. Violated clearances retain recovery.")
      .def("get_collision_repulsion_deadband",
           &KinematicsSolver::get_collision_repulsion_deadband)
      .def("set_collision_recovery_scale",
           &KinematicsSolver::set_collision_recovery_scale, nb::arg("scale"),
           "Fraction of desired recovery velocity applied inside min_distance.  Default 0.2.")
      .def("get_collision_recovery_scale",
           &KinematicsSolver::get_collision_recovery_scale)
      .def("set_non_worsening_collision_floor_enabled",
           &KinematicsSolver::set_non_worsening_collision_floor_enabled, nb::arg("enable"),
           "Enable the per-pair structural collision recovery floor.  "
           "Pairs first seen below nominal clearance recover toward the configured "
           "structural floor; that persistent floor does not ratchet upward as clearance improves.  "
           "Off by default on a new solver; the bimanual teleop app opts in.")
      .def("get_non_worsening_collision_floor_enabled",
           &KinematicsSolver::get_non_worsening_collision_floor_enabled)
      .def("initialize_collision_recovery_floors",
           &KinematicsSolver::initialize_collision_recovery_floors,
           nb::arg("q_start"),
           "Initialize unseeded recovery floors to min(startup signed distance, "
           "active pair minimum) for every allowed runtime-active pair. Requires "
           "enabled collision avoidance and non-worsening recovery, no existing "
           "floors, trajectory anchor or pending overrides. Preserves q/dq and "
           "nominal margins; failures leave floors unchanged. Call before the "
           "first solve and freeze policy/catalog when retaining this context. "
           "Native floating-point tolerances remain unchanged; this is not a "
           "continuous collision certificate.")
      .def("set_collision_structural_floor",
           &KinematicsSolver::set_collision_structural_floor, nb::arg("metres"),
           "Minimum clearance (m) maintained for structurally-close pairs when the "
           "non-worsening floor is enabled. Default 0.005 m.")
      .def("get_collision_structural_floor",
           &KinematicsSolver::get_collision_structural_floor,
           "Return the structural collision recovery floor distance (m).")
      .def("set_collision_max_separation_speed_nonpenetrating",
           &KinematicsSolver::set_collision_max_separation_speed_nonpenetrating, nb::arg("mps"),
           "Max separation speed (m/s) for non-penetrating recovery.  Default 0.15 m/s.")
      .def("get_collision_max_separation_speed_nonpenetrating",
           &KinematicsSolver::get_collision_max_separation_speed_nonpenetrating)
      .def("enable_collision_pair_cache",
           &KinematicsSolver::enable_collision_pair_cache,
           nb::arg("enable"),
           nb::arg("full_refresh_interval") = 20,
           nb::arg("candidate_distance_margin") = 0.03,
           nb::arg("max_cached_candidates") = 128,
           "Enable conservative collision pair candidate caching.\n\n"
           "When enabled, collision distance queries are evaluated on cached\n"
           "active/near-active candidate pairs between periodic full scans.\n"
           "This is intended for teleop loops where active pairs evolve\n"
           "smoothly over time.\n\n"
           "Args:\n"
           "  enable: Enable/disable candidate caching.\n"
           "  full_refresh_interval: Steps between mandatory full pair scans.\n"
           "  candidate_distance_margin: Extra margin (m) above min_distance\n"
           "    for retaining near-active pairs in the candidate cache.\n"
           "  max_cached_candidates: Cap on cached pair indices.")
      .def("set_collision_refinement_time_budget_us",
           &KinematicsSolver::set_collision_refinement_time_budget_us,
           nb::arg("budget_us"),
           "Set optional exact collision refinement budget per solve in "
           "microseconds. Values <= 0 disable budgeting.")
      .def("get_collision_refinement_time_budget_us",
           &KinematicsSolver::get_collision_refinement_time_budget_us,
           "Get exact collision refinement budget per solve (microseconds).")
      .def("set_collision_tuning_mode",
           &KinematicsSolver::set_collision_tuning_mode,
           nb::arg("mode"),
           "Apply high-level collision tuning preset.\n\n"
           "Modes:\n"
           "  PRECISE  - full exact checks (highest accuracy, highest cost)\n"
           "  BALANCED - conservative cache cadence without time budget\n"
           "  SPEED    - fastest teleop-oriented path")
      .def("get_collision_tuning_mode",
           &KinematicsSolver::get_collision_tuning_mode,
           "Get the active high-level collision tuning preset.")
      .def("enable_sphere_broadphase",
           &KinematicsSolver::enable_sphere_broadphase,
           nb::arg("enable"),
           "Enable sphere-based broadphase culling for collision queries.\n\n"
           "When enabled, cheap sphere-sphere distance bounds skip expensive\n"
           "GJK/EPA calls for pairs whose bounding spheres are far apart.\n"
           "Spheres are auto-computed from collision geometry AABBs.")
      .def("sphere_broadphase_enabled",
           &KinematicsSolver::sphere_broadphase_enabled,
           "Whether sphere broadphase culling is enabled.")

      // Stall handler
      .def("enable_stall_handler",
           &KinematicsSolver::enable_stall_handler,
           nb::arg("nominal_min_distance"),
           "Enable the automatic stall handler. Detects consecutive stalled "
           "velocity solves (non-success with near-zero ||dq||) and applies "
           "collision margin relaxation/restoration to break out of stalls.")
      .def("disable_stall_handler",
           &KinematicsSolver::disable_stall_handler,
           "Disable the stall handler and restore nominal parameters.")
      .def("stall_handler_enabled",
           &KinematicsSolver::stall_handler_enabled,
           "Return True if the stall handler is enabled.")
      .def("configure_stall_handler",
           &KinematicsSolver::configure_stall_handler,
           nb::arg("stall_threshold") = 5,
           nb::arg("restore_rate") = 0.005,
           nb::arg("floor_fraction") = 0.3,
           "Configure stall handler tuning parameters.")
      .def("stall_handler_is_relaxed",
           &KinematicsSolver::stall_handler_is_relaxed,
           "Return True if collision margin is currently relaxed.")
      .def("stall_handler_current_min_distance",
           &KinematicsSolver::stall_handler_current_min_distance,
           "Return the current effective collision min_distance.")
      .def("stall_handler_consecutive_stall_steps",
           &KinematicsSolver::stall_handler_consecutive_stall_steps,
           "Return the number of consecutive stall steps.")
      .def("stall_handler_threshold",
           &KinematicsSolver::stall_handler_threshold,
           "Return the current stall threshold.")
      .def("stall_handler_restore_rate",
           &KinematicsSolver::stall_handler_restore_rate,
           "Return the current stall-handler restore rate.")
      .def("stall_handler_floor_fraction",
           &KinematicsSolver::stall_handler_floor_fraction,
           "Return the current stall-handler floor fraction.")

      // Elastic band joint limit expansion
      .def("enable_elastic_band",
           &KinematicsSolver::enable_elastic_band,
           nb::arg("delta_max") = 0.05,
           "Enable elastic band joint limit expansion for limit-dominated "
           "stalls. Temporarily expands joint limit margins to keep more DOFs "
           "active in the SNS solver.")
      .def("disable_elastic_band",
           &KinematicsSolver::disable_elastic_band,
           "Disable elastic band and reset expansion state.")
      .def("elastic_band_enabled",
           &KinematicsSolver::elastic_band_enabled,
           "Return True if elastic band is enabled.")
      .def("configure_elastic_band",
           &KinematicsSolver::configure_elastic_band,
           nb::arg("delta_max") = 0.05,
           nb::arg("expand_rate") = 0.01,
           nb::arg("decay_rate") = 0.2,
           nb::arg("stall_threshold") = 3,
           nb::arg("expand_only_saturated") = true,
           "Configure elastic band tuning parameters.")
      .def("elastic_band_max_delta",
           &KinematicsSolver::elastic_band_max_delta,
           "Return the maximum delta currently active across all joints.")
      .def("elastic_band_deltas",
           &KinematicsSolver::elastic_band_deltas,
           "Return per-joint delta vector (size == nv).")
      .def("elastic_band_is_expanded",
           &KinematicsSolver::elastic_band_is_expanded,
           "Return True if any joint has nonzero expansion.")

      // Certified bend (EXPERIMENTAL; see docs/certified_bend.md)
      .def("certified_bend_enabled", &KinematicsSolver::certified_bend_enabled,
           "Return True if a task requests CERTIFIED_BEND with a nonzero "
           "budget.")
      .def("certified_bend_max_delta",
           &KinematicsSolver::certified_bend_max_delta,
           "Return the active bend's position-error regression above its "
           "anchor (m); 0 when no bend is active.")
      .def("certified_bend_is_expanded",
           &KinematicsSolver::certified_bend_is_expanded,
           "Return True while a committed bend is executing.")
      .def("certified_bend_budget_used",
           &KinematicsSolver::certified_bend_budget_used,
           "Return the regression integral consumed toward the current goal "
           "(m*s).")
      .def("reset_certified_bend", &KinematicsSolver::reset_certified_bend,
           "Clear certified-bend state and consumed budget.")
      .def("configure_certified_bend", &KinematicsSolver::configure_certified_bend,
           nb::arg("rollout_dt_scale") = 1.0, nb::arg("commit_delay_ticks") = 0,
           nb::arg("early_stop") = false, nb::arg("parallel") = true,
           nb::arg("max_candidates") = 0, nb::arg("rollout_stall_recovery") = true, nb::arg("nonblocking_commit") = false,
           "Tune the certificate: coarser rollout dt, asynchronous commit "
           "delay (with workers), early stop, threaded workers, candidate cap.")
      .def("set_certified_bend_accept_first",
           &KinematicsSolver::set_certified_bend_accept_first, nb::arg("enable"),
           "Heuristic: the first rollout reaching the goal band ends the "
           "search (default off).")
      .def("set_certified_bend_plan_priority",
           &KinematicsSolver::set_certified_bend_plan_priority,
           nb::arg("indices"),
           "Candidate plan indices rolled out first (after the direct "
           "continuation). Changes only the run order, not the selection.")
      .def("set_certified_bend_pruning",
           &KinematicsSolver::set_certified_bend_pruning, nb::arg("enable"),
           "Exact branch-and-bound on the certificate search (default on): "
           "stop rollouts that can no longer be selected. Same result, less "
           "work.")
      .def("set_certified_bend_workers",
           &KinematicsSolver::set_certified_bend_workers, nb::arg("workers"),
           "Solvers (built like this one) that run certificate rollouts "
           "concurrently; none means sequential rollouts on this solver.")
      .def("certified_bend_worker_count",
           &KinematicsSolver::certified_bend_worker_count)
      .def("set_certified_bend_candidate_set",
           &KinematicsSolver::set_certified_bend_candidate_set, nb::arg("candidate_set"),
           "DEFAULT keeps the radial candidates; PORTFOLIO adds the contact "
           "cone and v2a peel/slide/punch plans (no hand-back filter).")
      .def("certified_bend_candidate_set",
           &KinematicsSolver::certified_bend_candidate_set)
      .def("set_certified_bend_portfolio_near_distance",
           &KinematicsSolver::set_certified_bend_portfolio_near_distance,
           nb::arg("near"),
           "Collision rows within min_distance + near (m) enter the contact "
           "cone (default 0.12).")
      .def("configure_certified_bend_recurrence",
           &KinematicsSolver::configure_certified_bend_recurrence,
           nb::arg("enable"), nb::arg("k") = 2, nb::arg("window") = 0.5,
           nb::arg("sample_every") = 5, nb::arg("engage_margin") = 0.02,
           "Recurrence detector (observation only): fires once the row bound "
           "before a bend attempt re-binds K times within window seconds.")
      .def("certified_bend_recurrence_fired",
           &KinematicsSolver::certified_bend_recurrence_fired)
      .def("certified_bend_recurrence_count",
           &KinematicsSolver::certified_bend_recurrence_count)
      .def("configure_certified_bend_all_rejected_alarm",
           &KinematicsSolver::configure_certified_bend_all_rejected_alarm,
           nb::arg("enable"), nb::arg("horizon") = 1.0, nb::arg("max_tested") = 8,
           nb::arg("window") = 0.5, nb::arg("min_windows") = 2, nb::arg("tail") = 2.0,
           nb::arg("sample_every") = 5, nb::arg("engage_margin") = 0.02,
           "LOG-ONLY all-rejected alarm: hand-back test of the certified "
           "candidates, reported in telemetry; never changes the control.")
      .def("certified_bend_alarm_count", &KinematicsSolver::certified_bend_alarm_count)
      .def("interrupt_certified_bend", &KinematicsSolver::interrupt_certified_bend,
           "Cancel a pending search and drop the active bend, keeping the "
           "consumed budget (used by an escalation layer at commit).")

      // CoM support-polygon constraint
      .def(
          "configure_com_constraint",
          [](KinematicsSolver &self, const Eigen::MatrixXd &vertices_xy,
             double margin, const std::string &frame_name, double com_vel_max,
             double com_acc_max, bool use_acceleration_limits,
             double proximity_fraction) {
            self.configure_com_constraint(vertices_xy, margin, frame_name,
                                          com_vel_max, com_acc_max,
                                          use_acceleration_limits,
                                          proximity_fraction);
          },
          nb::arg("support_polygon"), nb::arg("margin") = 0.0,
          nb::arg("frame_name") = "world", nb::arg("com_vel_max") = 0.4,
          nb::arg("com_acc_max") = 0.1,
          nb::arg("use_acceleration_limits") = true,
          nb::arg("proximity_fraction") = 0.0,
          "Configure a CoM support-polygon inequality constraint.\n\n"
          "Keeps the 2D projection of the center of mass inside the given\n"
          "convex polygon. Velocity and acceleration limits are applied to\n"
          "smoothly saturate CoM velocity near the polygon boundary,\n"
          "bounding tipping energy.\n\n"
          "Args:\n"
          "  support_polygon: Nx2 or Nx3 array of polygon vertices in the\n"
          "    XY plane of frame_name (Z column is ignored if Nx3).\n"
          "  margin: Fractional inward shrink in [0, 1]. Applied as margin *\n"
          "    char_size (mean distance centroid→vertices). Matches feasibility check.\n"
          "  frame_name: Frame in which vertices are expressed.\n"
          "  com_vel_max: Maximum CoM velocity (m/s).\n"
          "  com_acc_max: Maximum CoM acceleration (m/s²).\n"
          "  use_acceleration_limits: If True, clamp approach velocity by\n"
          "    sqrt(2 * com_acc_max * margin) near boundary.\n"
          "  proximity_fraction: Fraction of the polygon inradius used as\n"
          "    the per-row activation distance.  A half-plane row is only\n"
          "    added to the QP when the CoM slack for that row is less than\n"
          "    proximity_fraction * inradius.  The inradius (minimum\n"
          "    perpendicular distance from centroid to any edge) is computed\n"
          "    automatically from the vertices.  Set to 0 (default) to\n"
          "    disable proximity filtering and always include every row.\n"
          "    Use get_com_proximity_threshold() to read back the computed\n"
          "    threshold in metres.")
      .def("get_com_proximity_threshold",
           &KinematicsSolver::get_com_proximity_threshold,
           "Return the proximity threshold (m) computed by the last call to\n"
           "configure_com_constraint().  Equals proximity_fraction * inradius\n"
           "where the inradius is the minimum perpendicular distance from the\n"
           "polygon centroid to any edge.  Returns 0 if no constraint is set.")

      .def("clear_com_constraint", &KinematicsSolver::clear_com_constraint,
           "Disable CoM support-polygon constraint.")

      .def("set_linear_position_constraints",
           &KinematicsSolver::set_linear_position_constraints, nb::arg("C"),
           nb::arg("lower_bounds"), nb::arg("upper_bounds"),
           "Set lower <= C @ q <= upper for fixed-base additive scalar joints. "
           "Rebuilt at every inner state and integration horizon. Outside seeds "
           "may recover without worsening any violated row. No acceleration or contacts.")
      .def("clear_linear_position_constraints", &KinematicsSolver::clear_linear_position_constraints)
      .def("get_linear_position_constraint_rows", &KinematicsSolver::get_linear_position_constraint_rows)
      .def("set_linear_velocity_constraints",
           &KinematicsSolver::set_linear_velocity_constraints, nb::arg("C"),
           nb::arg("lower_bounds"), nb::arg("upper_bounds"),
           "Replace user-defined linear velocity constraints.\n\n"
           "Enforces lower_bounds <= C @ dq <= upper_bounds.")
      .def("append_linear_velocity_constraints",
           &KinematicsSolver::append_linear_velocity_constraints, nb::arg("C"),
           nb::arg("lower_bounds"), nb::arg("upper_bounds"),
           "Append user-defined linear velocity constraints.")
      .def("clear_linear_velocity_constraints",
           &KinematicsSolver::clear_linear_velocity_constraints,
           "Clear all user-defined linear velocity constraints.")
      .def("get_linear_velocity_constraint_rows",
           &KinematicsSolver::get_linear_velocity_constraint_rows,
           "Return active user-defined linear constraint row count.")
      .def(
          "add_contact_frame",
          [](KinematicsSolver &self, const std::string &frame_name,
             ContactType contact_type) {
            self.add_contact_frame(frame_name, contact_type);
          },
          nb::arg("frame_name"),
          nb::arg("contact_type") = ContactType::kRigidContact,
          "Add a contact frame for contact-root Jacobian projection.\n\n"
          "POINT_CONTACT constrains linear velocity only (3 rows).\n"
          "RIGID_CONTACT constrains full spatial velocity (6 rows).")
      .def(
          "configure_contact_frames",
          [](KinematicsSolver &self,
             const std::vector<std::string> &frame_names,
             ContactType contact_type) {
            self.configure_contact_frames(frame_names, contact_type);
          },
          nb::arg("frame_names"),
          nb::arg("contact_type") = ContactType::kRigidContact,
          "Clear and configure multiple contact frames with a shared contact type.")
      .def("clear_contact_frames", &KinematicsSolver::clear_contact_frames,
           "Disable contact-root Jacobian projection.")
      .def("has_contact_frames", &KinematicsSolver::has_contact_frames,
           "Return true if contact-root projection is active.")
      .def(
          "add_tight_frame_pose_constraint",
          [](KinematicsSolver &self, const std::string &frame_name,
             const Eigen::Matrix4d &target_pose, double position_epsilon,
             double orientation_epsilon, const Eigen::VectorXd &axis_mask) {
            self.add_tight_frame_pose_constraint(frame_name, target_pose,
                                                 position_epsilon,
                                                 orientation_epsilon, axis_mask);
          },
          nb::arg("frame_name"), nb::arg("target_pose"),
          nb::arg("position_epsilon") = 1e-5,
          nb::arg("orientation_epsilon") = 1e-4,
          nb::arg("axis_mask") = Eigen::VectorXd(),
          "Add a tight 6D frame pose epsilon-box constraint.")
      .def("clear_tight_frame_pose_constraints",
           &KinematicsSolver::clear_tight_frame_pose_constraints,
           "Clear all tight frame pose constraints.")
      .def(
          "add_tight_point_constraint",
          [](KinematicsSolver &self, const std::string &frame_name,
             const Eigen::Vector3d &target_point, double position_epsilon,
             const Eigen::Vector3d &axis_mask) {
            self.add_tight_point_constraint(frame_name, target_point,
                                            position_epsilon, axis_mask);
          },
          nb::arg("frame_name"), nb::arg("target_point"),
          nb::arg("position_epsilon") = 1e-5,
          nb::arg("axis_mask") = Eigen::Vector3d::Ones(),
          "Add a tight 3D point epsilon-box constraint.")
      .def("clear_tight_point_constraints",
           &KinematicsSolver::clear_tight_point_constraints,
           "Clear all tight point constraints.")

      .def("get_last_collision_debug",
           &KinematicsSolver::get_last_collision_debug,
           "Retrieve debug information for the closest active collision pair "
           "after the last solve, if available. When max_constraints > 1, "
           "use get_last_collision_debug_list() for all active pairs.")

      .def("get_last_collision_debug_list",
           &KinematicsSolver::get_last_collision_debug_list,
           "Retrieve debug information for all active collision constraint "
           "pairs after the last solve (one entry per constraint row). "
           "Safety-critical rows can exceed the nominal max_constraints "
           "budget. Returns an empty list when no collision constraint is "
           "configured or no solve has been performed.")

      .def("evaluate_collision_debug",
           &KinematicsSolver::evaluate_collision_debug,
           nb::arg("current_q") = Eigen::VectorXd(),
           "Evaluate collisions at the provided configuration and return debug "
           "info (side-effect free).")

      .def("evaluate_post_step_collision_distance",
           &KinematicsSolver::evaluate_post_step_collision_distance,
           nb::arg("current_q"),
           "Evaluate the scalar collision distance used by post-step safety "
           "checks. Prefers cached / targeted collision data before falling "
           "back to a global scan.")

      .def("get_last_post_step_collision_exact_distance_queries",
           &KinematicsSolver::
               get_last_post_step_collision_exact_distance_queries,
           "Return exact post-step collision queries from the latest outer "
           "position step.")

      .def("get_last_post_step_collision_motion_bound_culled_pairs",
           &KinematicsSolver::
               get_last_post_step_collision_motion_bound_culled_pairs,
           "Return post-step pair checks certified by cached rigid-body "
           "motion bounds in the latest outer position step.")

      .def("get_collision_pair_floors", &KinematicsSolver::get_collision_pair_floors,
           "Live clearance metadata for every allowed active pair, in the same "
           "order as evaluate_collision_pair_distances. No FK, distance queries, "
           "floor initialization or state mutation. Returns None without enabled "
           "policy, geometry, or active pairs. Does not validate collision safety.")
      .def("evaluate_collision_pair_distances",
           &KinematicsSolver::evaluate_collision_pair_distances, nb::arg("q"),
           nb::call_guard<nb::gil_scoped_release>(),
           "Fresh exact distances and configured clearances for every allowed "
           "active pair. Requires finite full nq and preserves robot state. "
           "Returns None without enabled policy, geometry, or active pairs; "
           "nonfinite distance results raise. Independent of row budgets.")
      .def("evaluate_min_collision_distance",
           &KinematicsSolver::evaluate_min_collision_distance,
           nb::arg("current_q") = Eigen::VectorXd(),
           nb::call_guard<nb::gil_scoped_release>(),
           "Evaluate minimum collision distance at the given configuration. "
           "If current_q is empty, uses the current configuration.")

      .def("get_active_collision_pairs",
           &KinematicsSolver::get_active_collision_pairs,
           "Return the list of collision pairs currently considered by the "
           "solver.")

      .def(
          "calculate_velocity_box_constraint",
          &KinematicsSolver::calculate_velocity_box_constraint,
          nb::arg("position_margin_lower"), nb::arg("position_margin_upper"),
          nb::arg("velocity_limit"), nb::arg("acceleration_limit"),
          nb::arg("dt"), nb::arg("min_velocity_headroom") = -1.0,
          nb::arg("headroom_activation_margin") = 0.01,
          "Compute velocity bounds from position/velocity/acceleration limits.")

      // Properties
      .def_prop_ro("robot", &KinematicsSolver::robot, "Get the robot model")

      .def_prop_ro("tasks", &KinematicsSolver::tasks, "Get all tasks")

      .def("__repr__", [](const KinematicsSolver &self) {
        return "KinematicsSolver(tasks=" + std::to_string(self.tasks().size()) +
               ")";
      });
}
