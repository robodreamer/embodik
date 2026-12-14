// Native tests for CERTIFIED_BEND and the broadphase-culled collision predicate.
// The scene is the 2-DoF "board stage": a tool above a thin board whose goal is
// underneath it, so plain SCALE stalls and a detour is needed.
#include <embodik/kinematics_solver.hpp>
#include <embodik/robot_model.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace embodik::test {
namespace {

constexpr double kMinDistance = 0.01;
constexpr double kDt = 0.02;

const char *kBoardStageUrdf = R"(
<robot name="board_stage">
  <link name="base"/>
  <link name="board">
    <collision><geometry><box size="0.55 0.4 0.02"/></geometry></collision>
  </link>
  <joint name="board_mount" type="fixed">
    <parent link="base"/><child link="board"/><origin xyz="0.725 0 0"/>
  </joint>
  <link name="x_stage"/>
  <link name="tool">
    <collision><geometry><sphere radius="0.03"/></geometry></collision>
  </link>
  <joint name="slide_x" type="prismatic">
    <parent link="base"/><child link="x_stage"/><axis xyz="1 0 0"/>
    <limit lower="-0.5" upper="1.5" effort="10" velocity="2"/>
  </joint>
  <joint name="slide_z" type="prismatic">
    <parent link="x_stage"/><child link="tool"/><axis xyz="0 0 1"/>
    <limit lower="-0.5" upper="0.5" effort="10" velocity="2"/>
  </joint>
</robot>)";

class TempUrdf {
public:
  TempUrdf() : path_("/tmp/embodik_certified_bend_native.urdf") {
    std::ofstream(path_) << kBoardStageUrdf;
  }
  ~TempUrdf() { std::remove(path_.c_str()); }
  const std::string &path() const { return path_; }

private:
  std::string path_;
};

struct Stage {
  std::shared_ptr<RobotModel> robot;
  std::unique_ptr<KinematicsSolver> solver;
  std::shared_ptr<FrameTask> task;
};

Stage make_stage(const TempUrdf &urdf) {
  Stage stage;
  stage.robot = std::make_shared<RobotModel>(urdf.path(), false);
  stage.solver = std::make_unique<KinematicsSolver>(stage.robot);
  stage.solver->set_dt(kDt);
  stage.solver->enable_position_limits(true);
  stage.solver->enable_velocity_limits(true);
  stage.task = stage.solver->add_frame_task("tool", "tool",
                                            TaskType::FRAME_POSITION);
  stage.solver->configure_collision_constraint(
      kMinDistance, stage.robot->get_collision_pair_names());
  return stage;
}

PositionStepOptions options(TaskSolveMode mode, double total_budget = 1.0) {
  PositionStepOptions o;
  o.max_steps = 1;
  o.dt = kDt;
  o.position_gain = 10.0;
  o.orientation_gain = 0.0;
  o.max_linear_speed = 1.0;
  o.primary_solve_mode = mode;
  o.bend_epsilon = 0.2;
  o.bend_duration = 3.0;
  o.bend_total_budget = total_budget;
  o.bend_horizon = 3.0;
  return o;
}

Eigen::Matrix4d goal_pose() {
  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
  pose.block<3, 1>(0, 3) = Eigen::Vector3d(0.7, 0.0, -0.15);
  return pose;
}

Eigen::VectorXd start_q() {
  Eigen::VectorXd q(2);
  q << 0.7, 0.15;
  return q;
}

double tool_error(Stage &stage, const Eigen::VectorXd &q) {
  stage.robot->update_configuration(q);
  return (stage.robot->get_frame_pose("tool").translation() -
          Eigen::Vector3d(0.7, 0.0, -0.15))
      .norm();
}

struct RunResult {
  Eigen::MatrixXd trace;
  int bent_steps = 0;
  int commits = 0;
};

RunResult run(Stage &stage, const PositionStepOptions &o, int ticks,
        Eigen::VectorXd q = start_q()) {
  RunResult out;
  out.trace.resize(ticks, q.size());
  for (int k = 0; k < ticks; ++k) {
    const auto r = stage.solver->solve_position_step(q, goal_pose(), "tool", o);
    q = r.q_solution;
    out.trace.row(k) = q.transpose();
    out.bent_steps += r.certified_bend_active ? 1 : 0;
    out.commits += r.certified_bend_certificate_ok ? 1 : 0;
  }
  return out;
}

TEST(CertifiedBendNative, CollisionDistanceBelowMatchesFullEvaluation) {
  TempUrdf urdf;
  auto stage = make_stage(urdf);
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> xs(-0.4, 1.4), zs(-0.45, 0.45);
  int below = 0, above = 0;
  for (int i = 0; i < 400; ++i) {
    Eigen::VectorXd q(2);
    q << xs(rng), zs(rng);
    const auto exact = stage.solver->evaluate_min_collision_distance(q);
    ASSERT_TRUE(exact.has_value());
    for (const double offset : {-0.05, -1e-6, 0.0, 1e-6, 0.03, 0.2}) {
      const double threshold = *exact + offset;
      EXPECT_EQ(stage.solver->collision_distance_below(q, threshold),
                *exact < threshold)
          << "q=" << q.transpose() << " exact=" << *exact
          << " threshold=" << threshold;
    }
    (*exact < kMinDistance ? below : above)++;
  }
  EXPECT_GT(below, 0); // both outcomes were exercised
  EXPECT_GT(above, 0);
}

TEST(CertifiedBendNative, EvaluatingCollisionDistanceDoesNotChangeLaterSteps) {
  TempUrdf urdf;
  auto plain = make_stage(urdf);
  auto queried = make_stage(urdf);
  const auto o = options(TaskSolveMode::kScale);
  Eigen::VectorXd qa = start_q(), qb = start_q();
  for (int k = 0; k < 150; ++k) {
    qa = plain.solver->solve_position_step(qa, goal_pose(), "tool", o).q_solution;
    queried.solver->evaluate_min_collision_distance(qb);
    qb = queried.solver->solve_position_step(qb, goal_pose(), "tool", o).q_solution;
    ASSERT_EQ((qa - qb).norm(), 0.0) << "diverged at tick " << k;
  }
}

TEST(CertifiedBendNative, ZeroBudgetIsBitIdenticalToScale) {
  TempUrdf urdf;
  auto scale = make_stage(urdf);
  auto bend = make_stage(urdf);
  const auto a = run(scale, options(TaskSolveMode::kScale), 150);
  auto o = options(TaskSolveMode::kCertifiedBend, 0.0);
  const auto b = run(bend, o, 150);
  EXPECT_EQ((a.trace - b.trace).norm(), 0.0);
  EXPECT_EQ(b.bent_steps, 0);
}

TEST(CertifiedBendNative, ScaleStallsAndBendReachesGoalWithinEpsilon) {
  TempUrdf urdf;
  auto scale = make_stage(urdf);
  const auto a = run(scale, options(TaskSolveMode::kScale), 250);
  EXPECT_GT(tool_error(scale, a.trace.row(a.trace.rows() - 1)), 0.15);

  auto bend = make_stage(urdf);
  const auto b = run(bend, options(TaskSolveMode::kCertifiedBend), 250);
  EXPECT_GT(b.commits, 0);
  EXPECT_LT(tool_error(bend, b.trace.row(b.trace.rows() - 1)), 5e-3);
}

TEST(CertifiedBendNative, PerCallBendOptionDoesNotStick) {
  TempUrdf urdf;
  auto scale = make_stage(urdf);
  auto mixed = make_stage(urdf);
  const auto ref = run(scale, options(TaskSolveMode::kScale), 120);

  // One CERTIFIED_BEND call, then SCALE calls: must equal plain SCALE.
  Eigen::VectorXd q = start_q();
  const auto first = mixed.solver->solve_position_step(
      q, goal_pose(), "tool", options(TaskSolveMode::kCertifiedBend));
  q = first.q_solution;
  EXPECT_EQ(mixed.task->getSolveMode(), TaskSolveMode::kScale);
  RunResult after;
  after.trace.resize(119, 2);
  for (int k = 0; k < 119; ++k) {
    const auto r = mixed.solver->solve_position_step(
        q, goal_pose(), "tool", options(TaskSolveMode::kScale));
    q = r.q_solution;
    after.trace.row(k) = q.transpose();
    after.bent_steps += r.certified_bend_active ? 1 : 0;
    after.commits += r.certified_bend_certificate_ok ? 1 : 0;
  }
  EXPECT_EQ(after.bent_steps, 0);
  EXPECT_EQ(after.commits, 0);
  EXPECT_EQ((after.trace - ref.trace.bottomRows(119)).norm(), 0.0);
  EXPECT_FALSE(mixed.solver->certified_bend_enabled());
}

TEST(CertifiedBendNative, PerCallMinErrorFallbackOptionDoesNotStick) {
  TempUrdf urdf;
  auto stage = make_stage(urdf);
  ASSERT_FALSE(stage.task->getAllowMinErrorFallback());
  for (const auto mode : {TaskSolveMode::kScale, TaskSolveMode::kCertifiedBend}) {
    auto o = options(mode);
    o.primary_allow_min_error_fallback = true;
    stage.solver->solve_position_step(start_q(), goal_pose(), "tool", o);
    EXPECT_FALSE(stage.task->getAllowMinErrorFallback());
    std::vector<TaskTarget> targets(1);
    targets[0].task_name = "tool";
    targets[0].target_pose = goal_pose();
    stage.solver->solve_position_step(start_q(), targets, o);
    EXPECT_FALSE(stage.task->getAllowMinErrorFallback());
  }
  // A flag set on the task itself is the task's own setting and is kept.
  stage.task->setAllowMinErrorFallback(true);
  stage.solver->solve_position_step(start_q(), goal_pose(), "tool",
                                    options(TaskSolveMode::kScale));
  EXPECT_TRUE(stage.task->getAllowMinErrorFallback());
}

TEST(CertifiedBendNative, GoalChangeWithPendingSearchNeverWaitsForRollouts) {
  TempUrdf urdf;
  auto stage = make_stage(urdf);
  std::vector<std::shared_ptr<KinematicsSolver>> workers;
  std::vector<std::shared_ptr<RobotModel>> keep;
  for (int i = 0; i < 4; ++i) {
    auto w = make_stage(urdf);
    keep.push_back(w.robot);
    workers.push_back(std::shared_ptr<KinematicsSolver>(std::move(w.solver)));
  }
  stage.solver->set_certified_bend_workers(workers);
  stage.solver->configure_certified_bend(1.0, 30, false, true, 0, true, true);
  auto o = options(TaskSolveMode::kCertifiedBend);
  Eigen::VectorXd q = start_q();
  Eigen::Matrix4d goal = goal_pose();
  int launched = -1;
  double nudge_ms = 0.0;
  for (int k = 0; k < 400; ++k) {
    if (launched >= 0 && k == launched + 3) {
      goal(2, 3) += 1e-3; // 1 mm goal change while rollouts are in flight
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto r = stage.solver->solve_position_step(q, goal, "tool", o);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    if (launched >= 0 && k == launched + 3) {
      nudge_ms = ms;
    }
    q = r.q_solution;
    if (launched < 0 && r.certified_bend_search_pending) {
      launched = k;
    }
  }
  ASSERT_GE(launched, 0);
  EXPECT_LT(nudge_ms, 25.0);
  // Resetting and replacing workers while a search could be running is safe too.
  stage.solver->reset_certified_bend();
  stage.solver->set_certified_bend_workers({});
}

} // namespace
} // namespace embodik::test
