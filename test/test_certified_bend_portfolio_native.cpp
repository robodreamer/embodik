// Native tests of the CERTIFIED_BEND portfolio helpers (certified_bend_portfolio.hpp).
#include <embodik/certified_bend_portfolio.hpp>

#include <gtest/gtest.h>

#include <stdexcept>

using namespace embodik::certified_bend;

TEST(CertifiedBendPortfolio, RadialPlansKeepDefaultFamily) {
  const Eigen::Vector3d p(0.1, -0.2, 0.3), g(0.5, 0.1, -0.1);
  const auto plans = radial_plans(p, g, (g - p).norm(), 0.2);
  ASSERT_EQ(plans.size(), 15u);
  EXPECT_EQ(plans[0].family, CandidateFamily::kDirect);
  for (std::size_t i = 1; i < plans.size(); ++i) {
    EXPECT_EQ(plans[i].family, CandidateFamily::kRadial);
    EXPECT_TRUE(plans[i].waypoints.back().isApprox(g));
  }
}

TEST(CertifiedBendPortfolio, V2aGrammarSlots) {
  const Eigen::Vector3d p(0, 0, 0), g(1, 0, 0), n(0, 0, 1);
  const auto plans = v2a_plans(p, g, n);
  ASSERT_EQ(plans.size(), static_cast<std::size_t>(kGrammarSlots - 1));
  EXPECT_TRUE(plans[0].waypoints[0].isApprox(Eigen::Vector3d(0, 0, 0.08)));
  EXPECT_TRUE(plans[0].waypoints[1].isApprox(Eigen::Vector3d(0.18, 0, 0.08)));
  const auto &punch = plans[16];
  EXPECT_TRUE(punch.waypoints[1].isApprox(punch.waypoints[0] + kPunchAmplitude * Eigen::Vector3d::UnitX()));
}

TEST(CertifiedBendPortfolio, GateSelectsConeOnlyWithTwoKeys) {
  const Eigen::Vector3d p(0, 0, 0), g(1, 0, -0.5), n(0, 0, 1);
  ContactAnalysis contacts;
  contacts.frame_jacobian = Eigen::Matrix3d::Identity();
  contacts.contact_normal = n;
  contacts.has_contact = true;
  contacts.rows = n.transpose();
  contacts.distinct_keys = 1;
  PortfolioInfo info;
  portfolio_plans(p, g, (g - p).norm(), 0.2, contacts, &info);
  EXPECT_FALSE(info.cone_used);
  EXPECT_EQ(info.v2a, 24);
  contacts.rows.resize(2, 3);
  contacts.rows << 0, 0, 1, -1, 0, 0;
  contacts.distinct_keys = 2;
  const auto plans = portfolio_plans(p, g, (g - p).norm(), 0.2, contacts, &info);
  EXPECT_TRUE(info.cone_used);
  EXPECT_GT(info.cone, 0);
  EXPECT_EQ(plans.size(), static_cast<std::size_t>(1 + info.radial + info.cone + info.v2a));
}

TEST(CertifiedBendPortfolio, RecurrenceDetectorFiresAtK) {
  RecurrenceDetector det(25, 2);
  for (long i = 0; i < 10; ++i) det.sample(i, 7);
  det.register_attempt(9, 9);
  det.sample(10, 7);
  EXPECT_EQ(det.count(), 1);
  det.register_attempt(10, 10);
  det.sample(11, 7);
  EXPECT_EQ(det.count(), 2);
  ASSERT_TRUE(det.fired().has_value());
  EXPECT_EQ(*det.fired(), 11);
  EXPECT_THROW(det.sample(20, 7), std::invalid_argument);
}

TEST(CertifiedBendPortfolio, RecurrenceDetectorIgnoresOtherRowsAndLateRebinds) {
  RecurrenceDetector det(5, 1);
  for (long i = 0; i < 3; ++i) det.sample(i, 1);
  det.register_attempt(2, 2);
  for (long i = 3; i < 8; ++i) det.sample(i, i == 4 ? 2 : -1);
  det.sample(8, 1);  // 6 ticks after the end: outside W = 5
  EXPECT_EQ(det.count(), 0);
  EXPECT_FALSE(det.fired().has_value());
}

TEST(CertifiedBendPortfolio, HandbackWindows) {
  HandbackRule rule;
  HandbackWindows w(rule);
  w.observe(0, true);
  w.observe(26, true);
  EXPECT_TRUE(w.rejected());
  w.goal_reached();
  EXPECT_FALSE(w.rejected());
  HandbackWindows late(rule);
  late.observe(10, true);
  late.observe(75, true);
  EXPECT_FALSE(late.rejected());
}

TEST(CertifiedBendPortfolio, HullMinNormPeel) {
  Eigen::MatrixXd C(2, 2);
  C << 1, 0, 0, 1;
  const auto hull = hull_min_norm(C);
  ASSERT_TRUE(hull.peel.has_value());
  EXPECT_NEAR((*hull.peel)[0], (*hull.peel)[1], 1e-9);
  EXPECT_GT((C * (*hull.peel)).minCoeff(), 0.0);
}
