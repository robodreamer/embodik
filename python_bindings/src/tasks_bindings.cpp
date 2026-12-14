/**
 * @file tasks_bindings.cpp
 * @brief Python bindings for embodiK tasks
 */

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <embodik/dual_arm_ects.hpp>
#include <embodik/pose_task_group.hpp>
#include <embodik/robot_model.hpp>
#include <embodik/tasks.hpp>

namespace nb = nanobind;
using namespace embodik;

void bind_tasks(nb::module_ &m) {
  // TaskType enum
  nb::enum_<TaskType>(m, "TaskType")
      .value("FRAME_POSITION", TaskType::FRAME_POSITION)
      .value("FRAME_ORIENTATION", TaskType::FRAME_ORIENTATION)
      .value("FRAME_POSE", TaskType::FRAME_POSE)
      .value("COM", TaskType::COM)
      .value("CENTROIDAL_MOMENTUM", TaskType::CENTROIDAL_MOMENTUM)
      .value("POSTURE", TaskType::POSTURE)
      .value("JOINT", TaskType::JOINT);

  nb::enum_<TaskSolveMode>(m, "TaskSolveMode")
      .value("SCALE", TaskSolveMode::kScale)
      .value("MIN_ERROR", TaskSolveMode::kMinError)
      .value("SCALE_ELASTIC", TaskSolveMode::kScaleElastic)
      .value("CERTIFIED_BEND", TaskSolveMode::kCertifiedBend);

  // Base Task class (abstract, so we don't expose constructor)
  nb::class_<Task>(m, "Task")
      .def("update", &Task::update, nb::arg("model"),
           "Update task computations based on current robot state")
      .def("get_error", &Task::getError,
           "Get task error vector (desired - current)")
      .def("get_jacobian", &Task::getJacobian, "Get task Jacobian matrix")
      .def("get_velocity", &Task::getVelocity,
           "Get task velocity (typically -gain * error)")
      .def("set_target_velocity", &Task::setTargetVelocity, nb::arg("velocity"),
           "Set target velocity directly")
      .def("clear_target_velocity", &Task::clearTargetVelocity,
           "Clear target velocity (revert to error-based velocity)")
      .def("get_dimension", &Task::getDimension, "Get task dimension")
      .def("get_type", &Task::getType, "Get task type")
      .def_prop_ro("name", &Task::getName, "Task name")
      .def_prop_rw("priority", &Task::getPriority, &Task::setPriority,
                   "Task priority (0 = highest). Honored by velocity IK and "
                   "position-step solves.")
      .def_prop_rw(
          "weight", &Task::getWeight, &Task::setWeight,
          "Task weight/gain - velocity-IK path only.\n\n"
          "Multiplies get_error() when the solver reads get_velocity() and no "
          "direct target velocity is set. This is the branch used by "
          "solve_velocity() and iterative solve_position().\n\n"
          "solve_position_step() writes target velocities directly from "
          "TaskTarget position_gain/orientation_gain, so Task.weight is not "
          "the right attenuation knob there. For position-step solves, set "
          "task.active = False, omit that task's TaskTarget for the tick, or "
          "scale the TaskTarget gains.")
      .def_prop_rw("active", &Task::isActive, &Task::setActive,
                   "Whether task is active")
      .def_prop_rw("solve_mode", &Task::getSolveMode, &Task::setSolveMode,
                   "Task solve mode (SCALE or MIN_ERROR)")
      .def_prop_rw("bend_epsilon", &Task::getBendEpsilon, &Task::setBendEpsilon,
                   "CERTIFIED_BEND (experimental): max position-error "
                   "regression above the stall anchor (m); 0 disables bending")
      .def_prop_rw("bend_duration", &Task::getBendDuration,
                   &Task::setBendDuration,
                   "CERTIFIED_BEND (experimental): max time a bend may stay "
                   "above the anchor (s); 0 disables bending")
      .def_prop_rw("bend_total_budget", &Task::getBendTotalBudget,
                   &Task::setBendTotalBudget,
                   "CERTIFIED_BEND (experimental): regression integral budget "
                   "per goal (m*s); 0 disables bending")
      .def_prop_rw("bend_horizon", &Task::getBendHorizon, &Task::setBendHorizon,
                   "CERTIFIED_BEND (experimental): certificate rollout "
                   "horizon (s)")
      .def_prop_rw("allow_min_error_fallback", &Task::getAllowMinErrorFallback,
                   &Task::setAllowMinErrorFallback,
                   "Allow SCALE mode to fallback to MIN_ERROR when scale collapses")
      .def_prop_ro("last_effective_mode", &Task::getLastEffectiveMode,
                   "Effective mode used by the last solve")
      .def_prop_ro("used_min_error_fallback", &Task::getUsedMinErrorFallback,
                   "Whether fallback was used in the last solve")
      .def("set_excluded_joint_indices", &Task::set_excluded_joint_indices,
           nb::arg("excluded_indices"),
           "Set excluded joint indices (velocity space indices to exclude from "
           "Jacobian)")
      .def("clear_excluded_joint_indices", &Task::clear_excluded_joint_indices,
           "Clear excluded joint indices")
      .def("get_excluded_joint_indices", &Task::get_excluded_joint_indices,
           "Get excluded joint indices");

  // FrameTask
  nb::class_<FrameTask, Task>(m, "FrameTask")
      .def(nb::init<const std::string &, std::shared_ptr<RobotModel>,
                    const std::string &, TaskType, int, double>(),
           nb::arg("name"), nb::arg("model"), nb::arg("frame_name"),
           nb::arg("task_type") = TaskType::FRAME_POSE, nb::arg("priority") = 0,
           nb::arg("weight") = 1.0, "Create a frame tracking task")
      .def("set_target_position", &FrameTask::setTargetPosition,
           nb::arg("position"), "Set desired position")
      .def("set_target_orientation", &FrameTask::setTargetOrientation,
           nb::arg("rotation"), "Set desired orientation as rotation matrix")
      .def("set_target_pose", &FrameTask::setTargetPose, nb::arg("position"),
           nb::arg("rotation"), "Set desired pose (position + orientation)")
      .def("set_target_position_velocity",
           &FrameTask::setTargetPositionVelocity, nb::arg("velocity"),
           "Set target linear velocity (3D)")
      .def("set_target_angular_velocity", &FrameTask::setTargetAngularVelocity,
           nb::arg("omega"), "Set target angular velocity (3D)")
      .def("set_target_velocity", &FrameTask::setTargetVelocity,
           nb::arg("velocity"), "Set full spatial velocity (linear + angular)")
      .def("set_position_mask", &FrameTask::setPositionMask, nb::arg("mask"),
           "Set position mask (which axes to control)")
      .def("set_orientation_mask", &FrameTask::setOrientationMask,
           nb::arg("mask"), "Set orientation mask (which axes to control)")
      .def_prop_ro("current_position", &FrameTask::getCurrentPosition,
                   "Current frame position")
      .def_prop_ro("current_orientation", &FrameTask::getCurrentOrientation,
                   "Current frame orientation");

  nb::class_<PoseTaskGroup>(
      m, "PoseTaskGroup",
      "Adapter around split position/orientation or merged pose frame tasks")
      .def_prop_ro("name", [](const PoseTaskGroup &self) { return self.name(); })
      .def_prop_ro("tcp_frame",
                   [](const PoseTaskGroup &self) { return self.tcp_frame(); })
      .def_prop_ro("base_priority", &PoseTaskGroup::base_priority)
      .def_prop_ro("rotation_priority_offset",
                   &PoseTaskGroup::rotation_priority_offset)
      .def_prop_ro("merged_pose", &PoseTaskGroup::merged_pose)
      .def_prop_ro("auto_switch", &PoseTaskGroup::auto_switch)
      .def_prop_ro("current_layout", &PoseTaskGroup::current_layout)
      .def_prop_ro("position_task", &PoseTaskGroup::position_task)
      .def_prop_ro("orientation_task", &PoseTaskGroup::orientation_task)
      .def_prop_ro("merged_task", &PoseTaskGroup::merged_task)
      .def_prop_ro("last_target", &PoseTaskGroup::last_target)
      .def_prop_ro("last_position_gain", &PoseTaskGroup::last_position_gain)
      .def_prop_ro("last_rotation_gain", &PoseTaskGroup::last_rotation_gain)
      .def_prop_ro("target_set", &PoseTaskGroup::target_set)
      .def("set_active", &PoseTaskGroup::set_active, nb::arg("active"),
           "Set active on all underlying tasks")
      .def("set_solve_mode", &PoseTaskGroup::set_solve_mode, nb::arg("mode"),
           "Set solve mode on all underlying tasks")
      .def("set_allow_min_error_fallback",
           &PoseTaskGroup::set_allow_min_error_fallback, nb::arg("allow"),
           "Set min-error fallback allowance on all underlying tasks")
      .def("set_target", &PoseTaskGroup::set_target, nb::arg("target_pose"),
           nb::arg("position_gain"), nb::arg("rotation_gain"),
           "Store the target pose and gains for task_targets()")
      .def("task_targets", &PoseTaskGroup::task_targets,
           "Return TaskTarget descriptors for solve_position_step()");

  // COMTask
  nb::class_<COMTask, Task>(m, "COMTask")
      .def(nb::init<const std::string &, std::shared_ptr<RobotModel>, int,
                    double>(),
           nb::arg("name"), nb::arg("model"), nb::arg("priority") = 0,
           nb::arg("weight") = 1.0, "Create a center of mass tracking task")
      .def("set_target_position", &COMTask::setTargetPosition,
           nb::arg("position"), "Set desired COM position")
      .def("set_position_mask", &COMTask::setPositionMask, nb::arg("mask"),
           "Set position mask (which axes to control)")
      .def_prop_ro("current_position", &COMTask::getCurrentPosition,
                   "Current COM position");

  nb::class_<CentroidalMomentumTask, Task>(m, "CentroidalMomentumTask")
      .def(nb::init<const std::string &, std::shared_ptr<RobotModel>, int,
                    double>(),
           nb::arg("name"), nb::arg("model"), nb::arg("priority") = 0,
           nb::arg("weight") = 1.0,
           "Create an absolute centroidal momentum tracking task")
      .def("set_target_momentum", &CentroidalMomentumTask::setTargetMomentum,
           nb::arg("momentum"),
           "Set target centroidal momentum [linear; angular]")
      .def("set_axis_mask", &CentroidalMomentumTask::setAxisMask,
           nb::arg("mask"),
           "Set selected momentum axes [linear; angular], nonzero = selected")
      .def_prop_ro("target_momentum",
                   &CentroidalMomentumTask::getTargetMomentum)
      .def_prop_ro("axis_mask", &CentroidalMomentumTask::getAxisMask);

  // PostureTask
  nb::class_<PostureTask, Task>(m, "PostureTask")
      .def(nb::init<const std::string &, std::shared_ptr<RobotModel>, int,
                    double>(),
           nb::arg("name"), nb::arg("model"), nb::arg("priority") = 10,
           nb::arg("weight") = 0.1,
           "Create a posture regularization task for all joints")
      .def(nb::init<const std::string &, std::shared_ptr<RobotModel>,
                    const std::vector<int> &, int, double>(),
           nb::arg("name"), nb::arg("model"),
           nb::arg("controlled_joint_indices"), nb::arg("priority") = 10,
           nb::arg("weight") = 0.1,
           "Create a posture regularization task for specific joints")
      .def("set_target_configuration", &PostureTask::setTargetConfiguration,
           nb::arg("q_target"), "Set target joint configuration")
      .def("set_reference_configuration",
           &PostureTask::setReferenceConfiguration, nb::arg("q_reference"),
           "Update a moving regularization reference without declaring a new "
           "posture command")
      .def("set_controlled_joint_targets",
           &PostureTask::setControlledJointTargets, nb::arg("target_values"),
           "Set target values for controlled joints only")
      .def("set_joint_mask", &PostureTask::setJointMask, nb::arg("mask"),
           "Set joint mask (which joints to control)")
      .def("set_controlled_joint_indices",
           &PostureTask::setControlledJointIndices, nb::arg("indices"),
           "Set controlled joint indices")
      .def("set_joint_weights", &PostureTask::setJointWeights,
           nb::arg("weights"), "Set per-joint weights")
      .def("set_controlled_joint_weights",
           &PostureTask::setControlledJointWeights, nb::arg("weights"),
           "Set weights for controlled joints only")
      .def_prop_ro("controlled_joint_indices",
                   &PostureTask::getControlledJointIndices,
                   "Get controlled joint indices");

  nb::class_<ManipulabilityTask, Task>(m, "ManipulabilityTask")
      .def(nb::init<const std::string &, std::shared_ptr<RobotModel>,
                    const std::string &, TaskType, int, double>(),
           nb::arg("name"), nb::arg("model"), nb::arg("frame_name"),
           nb::arg("frame_task_type") = TaskType::FRAME_POSITION,
           nb::arg("priority") = 10, nb::arg("weight") = 1.0,
           "Create a regularized frame manipulability gradient task")
      .def("set_controlled_joint_indices",
           &ManipulabilityTask::setControlledJointIndices, nb::arg("indices"),
           "Set controlled velocity-space joint indices")
      .def("set_regularization", &ManipulabilityTask::setRegularization,
           nb::arg("regularization"),
           "Set the positive log-determinant regularization epsilon")
      .def("set_joint_limit_penalty",
           &ManipulabilityTask::setJointLimitPenalty, nb::arg("penalty"),
           nb::arg("epsilon") = 0.04,
           "Penalize normalized proximity to controlled scalar joint limits")
      .def_prop_ro("frame_name", &ManipulabilityTask::getFrameName)
      .def_prop_ro("frame_task_type", &ManipulabilityTask::getFrameTaskType)
      .def_prop_ro("score", &ManipulabilityTask::getScore)
      .def_prop_ro("regularization", &ManipulabilityTask::getRegularization)
      .def_prop_ro("joint_limit_penalty",
                   &ManipulabilityTask::getJointLimitPenalty)
      .def_prop_ro("joint_limit_epsilon",
                   &ManipulabilityTask::getJointLimitEpsilon)
      .def_prop_ro("controlled_joint_indices",
                   &ManipulabilityTask::getControlledJointIndices);

  nb::class_<JointLimitAvoidanceTask, Task>(m, "JointLimitAvoidanceTask")
      .def(nb::init<const std::string &, std::shared_ptr<RobotModel>,
                    const std::vector<int> &, int, double>(),
           nb::arg("name"), nb::arg("model"),
           nb::arg("controlled_joint_indices") = std::vector<int>{},
           nb::arg("priority") = 10, nb::arg("weight") = 0.01,
           "Create a smooth joint-limit avoidance task")
      .def("set_controlled_joint_indices",
           &JointLimitAvoidanceTask::setControlledJointIndices,
           nb::arg("indices"), "Set controlled velocity-space indices")
      .def("set_activation_margin",
           &JointLimitAvoidanceTask::setActivationMargin,
           nb::arg("activation_margin"),
           "Set the smooth activation margin in joint configuration units")
      .def_prop_ro("activation_margin",
                   &JointLimitAvoidanceTask::getActivationMargin)
      .def_prop_ro("controlled_joint_indices",
                   &JointLimitAvoidanceTask::getControlledJointIndices);

  // JointTask
  nb::class_<JointTask, Task>(m, "JointTask")
      .def(nb::init<const std::string &, std::shared_ptr<RobotModel>,
                    const std::string &, double, int, double>(),
           nb::arg("name"), nb::arg("model"), nb::arg("joint_name"),
           nb::arg("target_value") = 0.0, nb::arg("priority") = 0,
           nb::arg("weight") = 1.0,
           "Create a single joint tracking task by name")
      .def(nb::init<const std::string &, std::shared_ptr<RobotModel>, int,
                    double, int, double>(),
           nb::arg("name"), nb::arg("model"), nb::arg("joint_index"),
           nb::arg("target_value") = 0.0, nb::arg("priority") = 0,
           nb::arg("weight") = 1.0,
           "Create a single joint tracking task by index")
      .def("set_target_value", &JointTask::setTargetValue, nb::arg("value"),
           "Set target joint value");

  // MultiJointTask
  nb::class_<MultiJointTask, Task>(m, "MultiJointTask")
      .def(nb::init<const std::string &, std::shared_ptr<RobotModel>,
                    const std::vector<int> &, const Eigen::VectorXd &, int,
                    double>(),
           nb::arg("name"), nb::arg("model"), nb::arg("joint_indices"),
           nb::arg("target_values") = Eigen::VectorXd(),
           nb::arg("priority") = 0, nb::arg("weight") = 1.0,
           "Create a multi-joint tracking task by indices")
      .def(nb::init<const std::string &, std::shared_ptr<RobotModel>,
                    const std::vector<std::string> &, const Eigen::VectorXd &,
                    int, double>(),
           nb::arg("name"), nb::arg("model"), nb::arg("joint_names"),
           nb::arg("target_values") = Eigen::VectorXd(),
           nb::arg("priority") = 0, nb::arg("weight") = 1.0,
           "Create a multi-joint tracking task by names")
      .def("set_target_values", &MultiJointTask::setTargetValues,
           nb::arg("values"), "Set target values for all controlled joints")
      .def("set_target_value", &MultiJointTask::setTargetValue, nb::arg("idx"),
           nb::arg("value"), "Set target value for a specific controlled joint")
      .def("set_joint_weights", &MultiJointTask::setJointWeights,
           nb::arg("weights"), "Set per-joint weights")
      .def_prop_ro("joint_indices", &MultiJointTask::getJointIndices,
                   "Get controlled joint indices")
      .def_prop_ro("target_values", &MultiJointTask::getTargetValues,
                   "Get target values");

  // RelativeFrameTask
  nb::class_<RelativeFrameTask, Task>(m, "RelativeFrameTask")
      .def(nb::init<const std::string &, std::shared_ptr<RobotModel>,
                    const std::string &, const std::string &, int, double>(),
           nb::arg("name"), nb::arg("model"), nb::arg("frame_a"),
           nb::arg("frame_b"), nb::arg("priority") = 0,
           nb::arg("weight") = 1.0,
           "Create a relative frame task (tracks T_a^{-1} * T_b)")
      .def("set_target_pose", &RelativeFrameTask::setTargetPose,
           nb::arg("position"), nb::arg("rotation"),
           "Set target relative pose (position + orientation)")
      .def("set_position_mask", &RelativeFrameTask::setPositionMask,
           nb::arg("mask"), "Set position mask (1=controlled, 0=free)")
      .def("set_orientation_mask", &RelativeFrameTask::setOrientationMask,
           nb::arg("mask"), "Set orientation mask (1=controlled, 0=free)")
      .def("capture_current_as_target",
           &RelativeFrameTask::captureCurrentAsTarget,
           "Capture current relative pose as target")
      .def_prop_ro("current_position", &RelativeFrameTask::getCurrentPosition,
                   "Current relative position")
      .def_prop_ro("current_orientation",
                   &RelativeFrameTask::getCurrentOrientation,
                   "Current relative orientation")
      .def_prop_ro("frame_a", &RelativeFrameTask::getFrameA, "Frame A name")
      .def_prop_ro("frame_b", &RelativeFrameTask::getFrameB, "Frame B name");

  // AbsoluteFrameTask
  nb::class_<AbsoluteFrameTask, Task>(m, "AbsoluteFrameTask")
      .def(nb::init<const std::string &, std::shared_ptr<RobotModel>,
                    const std::string &, const std::string &, double, int,
                    double>(),
           nb::arg("name"), nb::arg("model"), nb::arg("frame_a"),
           nb::arg("frame_b"), nb::arg("alpha") = 0.5,
           nb::arg("priority") = 0, nb::arg("weight") = 1.0,
           "Create an absolute frame task (weighted average of two frames)")
      .def("set_target_pose", &AbsoluteFrameTask::setTargetPose,
           nb::arg("position"), nb::arg("rotation"),
           "Set target absolute pose (position + orientation)")
      .def("set_alpha", &AbsoluteFrameTask::setAlpha, nb::arg("alpha"),
           "Set coordination ratio [0,1]")
      .def("get_alpha", &AbsoluteFrameTask::getAlpha,
           "Get coordination ratio")
      .def("set_position_mask", &AbsoluteFrameTask::setPositionMask,
           nb::arg("mask"), "Set position mask")
      .def("set_orientation_mask", &AbsoluteFrameTask::setOrientationMask,
           nb::arg("mask"), "Set orientation mask")
      .def("set_tcp_offsets", &AbsoluteFrameTask::setTcpOffsets,
           nb::arg("offset_a"), nb::arg("offset_b"),
           "Set virtual TCP offsets (4x4 matrices)")
      .def("set_object_center_frame",
           &AbsoluteFrameTask::setObjectCenterFrame,
           nb::arg("object_frame"),
           "Auto-compute TCP offsets so both virtual TCPs coincide at object_frame")
      .def(
          "calibrate_grasp_offsets",
          static_cast<void (AbsoluteFrameTask::*)(const Eigen::Matrix4d &,
                                                  const Eigen::Matrix4d &)>(
              &AbsoluteFrameTask::calibrate_grasp_offsets),
          nb::arg("T_L_FK"), nb::arg("T_R_FK"),
          "Calibrate rigid arm-to-object offsets from the current task pose")
      .def(
          "set_target_from_arm_targets",
          static_cast<void (AbsoluteFrameTask::*)(const Eigen::Matrix4d &,
                                                  const Eigen::Matrix4d &)>(
              &AbsoluteFrameTask::set_target_from_arm_targets),
          nb::arg("T_L_target"), nb::arg("T_R_target"),
          "Map calibrated per-arm targets to this absolute task target")
      .def("get_grasp_divergence", &AbsoluteFrameTask::get_grasp_divergence,
           nb::rv_policy::reference_internal,
           "Last left/right implied object-pose divergence")
      .def_prop_ro("grasp_offsets_calibrated",
                   &AbsoluteFrameTask::grasp_offsets_calibrated,
                   "Whether grasp offsets have been calibrated")
      .def_prop_ro("current_position", &AbsoluteFrameTask::getCurrentPosition,
                   "Current absolute position")
      .def_prop_ro("current_orientation",
                   &AbsoluteFrameTask::getCurrentOrientation,
                   "Current absolute orientation")
      .def_prop_ro("frame_a", &AbsoluteFrameTask::getFrameA, "Frame A name")
      .def_prop_ro("frame_b", &AbsoluteFrameTask::getFrameB, "Frame B name");

  nb::class_<AbsoluteFrameTask::GraspDivergenceDiagnostic>(
      m, "GraspDivergenceDiagnostic")
      .def_ro("linear_m",
              &AbsoluteFrameTask::GraspDivergenceDiagnostic::linear_m)
      .def_ro("angular_rad",
              &AbsoluteFrameTask::GraspDivergenceDiagnostic::angular_rad);

  // ECTSConfig
  nb::class_<ECTSConfig>(m, "ECTSConfig",
                         "Configuration for ECTS coordination mode")
      .def(nb::init<>())
      .def_rw("alpha", &ECTSConfig::alpha, "Coordination ratio [0,1]")
      .def_rw("coordinated", &ECTSConfig::coordinated,
              "Whether arms are coordinated");

  // ECTS utility functions
  m.def("map_ects_mode", &map_ects_mode, nb::arg("mode"),
        "Map a named coordination mode to ECTSConfig.\n\n"
        "Supported modes: orthogonal, serial_left, serial_right, parallel, "
        "blended");

  m.def("map_ects_mode_blended", &map_ects_mode_blended, nb::arg("ratio"),
        "Map a blended coordination mode with custom ratio");

  m.def("compute_absolute_frame", &compute_absolute_frame, nb::arg("T_1"),
        nb::arg("T_2"), nb::arg("alpha"),
        "Compute the ECTS absolute frame from two end-effector poses");

  m.def("compute_relative_frame", &compute_relative_frame, nb::arg("T_1"),
        nb::arg("T_2"),
        "Compute the ECTS relative frame T_1.inverse() * T_2");

  // Helper function to create rotation matrix from roll-pitch-yaw
  m.def(
      "rotation_from_rpy",
      [](double roll, double pitch, double yaw) {
        return Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
               Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
               Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX())
                   .toRotationMatrix();
      },
      nb::arg("roll"), nb::arg("pitch"), nb::arg("yaw"),
      "Create rotation matrix from roll-pitch-yaw angles");
}
