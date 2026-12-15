// EXPERIMENTAL: building blocks for the CERTIFIED_BEND candidate portfolio,
// the recurrence detector and the all-rejected alarm (docs/certified_bend_portfolio.md).
//
// Everything here is geometry-only and solver-independent so it can be unit
// tested in isolation; KinematicsSolver gathers the inputs (contact rows,
// Jacobians, closest collision pair) and calls into these functions.
//
// Ported from the NumPy proof-of-concept planners (v1 radial, v2a peel/slide
// grammar, v2b contact cone, v2e recurrence detector). Constants keep the PoC
// values; see the doc page for the evidence and the deviations.
#pragma once

#include <Eigen/Dense>

#include <array>
#include <deque>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace embodik {
namespace certified_bend {

/// Which generator produced a candidate plan (reported in diagnostics).
enum class CandidateFamily : int {
  kDirect = 0, ///< direct continuation toward the goal (index 0)
  kRadial = 1, ///< the default radial detours (away direction + world axes)
  kCone = 2,   ///< contact-cone peel/slide/punch plans (v2b)
  kV2a = 3,    ///< contact-normal peel/slide/punch plans (v2a)
};

const char *candidate_family_name(CandidateFamily family);

struct CandidatePlan {
  std::vector<Eigen::Vector3d> waypoints;
  CandidateFamily family = CandidateFamily::kRadial;
};

// ---------------------------------------------------------------------------
// Radial family (the existing CERTIFIED_BEND candidate set, unchanged)
// ---------------------------------------------------------------------------

/// Direct continuation (index 0) plus, for the away-from-goal direction and
/// the six world axes, a 1-waypoint and a 2-waypoint detour whose first
/// waypoint lies on the ball |p - goal| <= anchor + 0.9 * epsilon.
std::vector<CandidatePlan> radial_plans(const Eigen::Vector3d &position,
                                        const Eigen::Vector3d &goal,
                                        double anchor, double epsilon);

// ---------------------------------------------------------------------------
// Peel / slide / punch grammar shared by v2a and the cone family
// ---------------------------------------------------------------------------

constexpr std::array<double, 2> kPeelAmplitudes{0.08, 0.16};  // ALPHA (m)
constexpr std::array<double, 2> kSlideAmplitudes{0.18, 0.35}; // BETA (m)
constexpr double kPunchAmplitude = 0.20;                      // GAMMA (m)
constexpr int kSlideDirections = 4;                           // NDIR (3-D lift)
/// Slots per grammar block: 1 direct + 2*4*2 peel-slide + 4*2 punch = 25.
constexpr int kGrammarSlots = 1 + 2 * kSlideDirections * 2 + kSlideDirections * 2;

using SlideDirections = std::array<std::optional<Eigen::Vector3d>, kSlideDirections>;

/// Non-direct plans of one grammar block (up to 24), in slot order:
/// peel(alpha) -> slide(beta, d) -> goal, then peel(alpha0) + slide -> punch
/// toward the goal -> goal. Empty directions leave their slots out.
std::vector<CandidatePlan> grammar_plans(const Eigen::Vector3d &position,
                                         const Eigen::Vector3d &goal,
                                         const Eigen::Vector3d &peel_direction,
                                         const SlideDirections &directions,
                                         CandidateFamily family);

/// Orthonormal tangent pair of the plane orthogonal to n, e1 as close to ug as
/// possible (PoC tangent_basis).
std::pair<Eigen::Vector3d, Eigen::Vector3d>
tangent_basis(const Eigen::Vector3d &n, const Eigen::Vector3d &ug);

/// v2a: peel along the binding contact normal n_obs, slide along +-e1, +-e2.
std::vector<CandidatePlan> v2a_plans(const Eigen::Vector3d &position,
                                     const Eigen::Vector3d &goal,
                                     const Eigen::Vector3d &n_obs);

// ---------------------------------------------------------------------------
// Contact-cone machinery (v2b), exact small QPs in dual NNLS form
// ---------------------------------------------------------------------------

/// Lawson-Hanson non-negative least squares: argmin ||A x - b|| s.t. x >= 0.
Eigen::VectorXd nnls(const Eigen::MatrixXd &A, const Eigen::VectorXd &b,
                     int max_iterations = 300);

struct DirectionProjection {
  Eigen::VectorXd qdot;  ///< joint velocity
  Eigen::VectorXd duals; ///< multipliers of C qdot >= 0
};

/// min ||J qdot - v||^2 + mu ||qdot||^2  s.t.  C qdot >= 0.
DirectionProjection project_direction(const Eigen::MatrixXd &C,
                                      const Eigen::MatrixXd &J,
                                      const Eigen::Vector3d &v, double mu = 1e-3);

/// True when task direction u is reachable under C qdot >= 0 (residual < 5e-3).
bool feasible_direction(const Eigen::MatrixXd &C, const Eigen::MatrixXd &J,
                        const Eigen::Vector3d &u);

struct HullMinNorm {
  double tstar = 1.0;                     ///< norm of the min-norm point
  std::optional<Eigen::VectorXd> peel;    ///< unit joint direction (if tstar > 1e-6)
};

/// Minimum-norm point of the convex hull of the rows of C that satisfies
/// C x >= ||x||^2 (the "peel" direction that increases every near row).
/// Subsets of up to 6 rows are enumerated, smallest first.
HullMinNorm hull_min_norm(const Eigen::MatrixXd &C);

struct ConeArc {
  enum class Kind { kNone, kFull, kArc } kind = Kind::kNone;
  Eigen::Vector3d r1 = Eigen::Vector3d::Zero();
  Eigen::Vector3d r2 = Eigen::Vector3d::Zero();
  Eigen::Vector3d e1 = Eigen::Vector3d::Zero();
  Eigen::Vector3d e2 = Eigen::Vector3d::Zero();
};

/// Arc of feasible slide directions in the plane orthogonal to the peel
/// direction vp (24 samples, the longest feasible run refined by bisection).
ConeArc cone_arc(const Eigen::MatrixXd &C, const Eigen::MatrixXd &J,
                 const Eigen::Vector3d &vp, const Eigen::Vector3d &ug,
                 int samples = 24);

/// Inputs gathered by the solver at the stall state.
struct ContactAnalysis {
  /// Unit-normalized near-active hard rows over the velocity space (k x nv):
  /// collision rows n^T (J_a - J_b) and joint-limit rows, closest first.
  Eigen::MatrixXd rows;
  /// Distinct constraint keys among the rows (pairs and limited joints).
  int distinct_keys = 0;
  /// Translation Jacobian of the bent frame (3 x nv).
  Eigen::MatrixXd frame_jacobian;
  /// World normal of the binding contact on the bent frame's chain, pointing
  /// away from the obstacle (falls back to the away-from-goal direction).
  Eigen::Vector3d contact_normal = Eigen::Vector3d::Zero();
  bool has_contact = false;
};

struct PortfolioInfo {
  bool cone_used = false; ///< the cone gate fired (more than one distinct key)
  int radial = 0;
  int cone = 0;
  int v2a = 0;
};

/// The validated "radial + cone + v2a" portfolio (no hand-back filter):
/// radial plans, then the gated cone block (cone plans when more than one
/// distinct near-active key, otherwise the v2a block), then the v2a block
/// when the cone was used. Index 0 is the direct continuation.
std::vector<CandidatePlan> portfolio_plans(const Eigen::Vector3d &position,
                                           const Eigen::Vector3d &goal,
                                           double anchor, double epsilon,
                                           const ContactAnalysis &contacts,
                                           PortfolioInfo *info = nullptr);

// ---------------------------------------------------------------------------
// Recurrence detector (v2e, frozen K = 2, W = 0.5 s)
// ---------------------------------------------------------------------------

/// Counts how often the hard row that was binding before a bend attempt binds
/// again within W after the attempt ends. Fires once the count reaches K.
/// Row codes: -2 = not sampled this tick, -1 = no engaged row, >= 0 = row id.
/// Tick indices are consecutive from 0 (one per control tick).
class RecurrenceDetector {
public:
  explicit RecurrenceDetector(int window_ticks = 25, int k = 2,
                              int lookback_ticks = 50,
                              std::size_t max_history = 8192);

  /// Record the row code of tick idx (must be the next index). Returns the
  /// fire tick once fired.
  std::optional<long> sample(long idx, long code);
  /// Register a finished bend attempt that started at idx_attempt and ended at
  /// idx_end: the last engaged row at or before idx_attempt (within the
  /// lookback) becomes pending until idx_end + W.
  std::optional<long> register_attempt(long idx_attempt, long idx_end);
  /// Last engaged row code at or before idx (within the lookback window).
  std::optional<long> row_before(long idx) const;

  int count() const { return count_; }
  std::optional<long> fired() const { return fired_; }
  long next_index() const { return next_index_; }
  std::size_t pending() const { return pending_.size(); }
  int window_ticks() const { return window_ticks_; }
  int k() const { return k_; }

private:
  int window_ticks_;
  int k_;
  int lookback_ticks_;
  std::size_t max_history_;
  std::deque<long> history_; // codes for ticks [first_index_, next_index_)
  long first_index_ = 0;
  long next_index_ = 0;
  std::vector<std::pair<long, long>> pending_; // (row, idx_end)
  int count_ = 0;
  std::optional<long> fired_;
};

// ---------------------------------------------------------------------------
// All-rejected alarm (hand-back filter rule, LOG-ONLY)
// ---------------------------------------------------------------------------

/// Hand-back test of one candidate: after its certified rollout, the nominal
/// controller is rolled forward and the stall row's engagement is sampled.
/// The candidate is "rejected" when the stall row binds in at least
/// min_windows of the windows inside the first horizon ticks and the goal is
/// not reached within the rollout.
struct HandbackRule {
  int horizon_ticks = 50;  ///< H (1.0 s at 50 Hz)
  int window_ticks = 25;   ///< WIN (0.5 s)
  int min_windows = 2;     ///< K_REB
  int sample_every = 5;    ///< SAMP
  int tail_ticks = 100;    ///< L = max(H, 100)
};

class HandbackWindows {
public:
  explicit HandbackWindows(const HandbackRule &rule);
  /// Record tick t of the tail (t = 0 is the candidate's end state).
  void observe(int t, bool stall_row_bound);
  void goal_reached() { goal_ = true; }
  bool rejected() const;
  int bound_windows() const;
  bool goal() const { return goal_; }

private:
  HandbackRule rule_;
  std::vector<char> bound_;
  bool goal_ = false;
};

} // namespace certified_bend
} // namespace embodik
