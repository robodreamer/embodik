// EXPERIMENTAL: see certified_bend_portfolio.hpp and docs/certified_bend_portfolio.md.
#include <embodik/certified_bend_portfolio.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace embodik {
namespace certified_bend {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kWaypointTolerance = 2e-2; // as the bend layer
constexpr double kAmplitudeMargin = 0.9;

Eigen::Vector3d unit_or(const Eigen::Vector3d &v, const Eigen::Vector3d &fallback) {
  const double n = v.norm();
  return n > 1e-9 ? Eigen::Vector3d(v / n) : fallback;
}

Eigen::Vector3d goal_direction(const Eigen::Vector3d &position,
                               const Eigen::Vector3d &goal) {
  return (goal - position) / std::max((goal - position).norm(), 1e-9);
}

} // namespace

const char *candidate_family_name(CandidateFamily family) {
  switch (family) {
  case CandidateFamily::kDirect:
    return "direct";
  case CandidateFamily::kRadial:
    return "radial";
  case CandidateFamily::kCone:
    return "cone";
  case CandidateFamily::kV2a:
    return "v2a";
  }
  return "unknown";
}

std::vector<CandidatePlan> radial_plans(const Eigen::Vector3d &position,
                                        const Eigen::Vector3d &goal,
                                        double anchor, double epsilon) {
  std::vector<CandidatePlan> plans;
  plans.push_back({{goal}, CandidateFamily::kDirect});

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
  const double radius = anchor + kAmplitudeMargin * epsilon;
  const Eigen::Vector3d v = position - goal;
  for (const auto &d : directions) {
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
    plans.push_back({{w1, goal}, CandidateFamily::kRadial});
    plans.push_back({{w1, goal + kAmplitudeMargin * radius * d, goal},
                     CandidateFamily::kRadial});
  }
  return plans;
}

std::vector<CandidatePlan> grammar_plans(const Eigen::Vector3d &position,
                                         const Eigen::Vector3d &goal,
                                         const Eigen::Vector3d &peel_direction,
                                         const SlideDirections &directions,
                                         CandidateFamily family) {
  const Eigen::Vector3d ug = goal_direction(position, goal);
  std::vector<CandidatePlan> plans;
  plans.reserve(kGrammarSlots - 1);
  for (const double alpha : kPeelAmplitudes) {
    for (const auto &d : directions) {
      if (!d) {
        continue;
      }
      for (const double beta : kSlideAmplitudes) {
        const Eigen::Vector3d w1 = position + alpha * peel_direction;
        plans.push_back({{w1, w1 + beta * (*d), goal}, family});
      }
    }
  }
  for (const auto &d : directions) {
    if (!d) {
      continue;
    }
    for (const double beta : kSlideAmplitudes) {
      const Eigen::Vector3d w1 =
          position + kPeelAmplitudes[0] * peel_direction + beta * (*d);
      plans.push_back({{w1, w1 + kPunchAmplitude * ug, goal}, family});
    }
  }
  return plans;
}

std::pair<Eigen::Vector3d, Eigen::Vector3d>
tangent_basis(const Eigen::Vector3d &n, const Eigen::Vector3d &ug) {
  Eigen::Vector3d e1 = ug - ug.dot(n) * n;
  if (e1.norm() < 1e-3) {
    e1 = Eigen::Vector3d::UnitX() - n[0] * n;
  }
  if (e1.norm() < 1e-3) {
    e1 = Eigen::Vector3d::UnitY() - n[1] * n;
  }
  e1.normalize();
  const Eigen::Vector3d e2 = n.cross(e1);
  return {e1, e2};
}

std::vector<CandidatePlan> v2a_plans(const Eigen::Vector3d &position,
                                     const Eigen::Vector3d &goal,
                                     const Eigen::Vector3d &n_obs) {
  const Eigen::Vector3d ug = goal_direction(position, goal);
  const auto [e1, e2] = tangent_basis(n_obs, ug);
  const SlideDirections dirs{e1, Eigen::Vector3d(-e1), e2, Eigen::Vector3d(-e2)};
  return grammar_plans(position, goal, n_obs, dirs, CandidateFamily::kV2a);
}

Eigen::VectorXd nnls(const Eigen::MatrixXd &A, const Eigen::VectorXd &b,
                     int max_iterations) {
  const Eigen::Index n = A.cols();
  Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
  std::vector<Eigen::Index> passive;
  Eigen::VectorXd w = A.transpose() * (b - A * x);
  int it = 0;
  const auto in_passive = [&](Eigen::Index j) {
    return std::find(passive.begin(), passive.end(), j) != passive.end();
  };
  while (it < max_iterations) {
    Eigen::Index best = -1;
    for (Eigen::Index j = 0; j < n; ++j) {
      if (!in_passive(j) && w[j] > 1e-10 && (best < 0 || w[j] > w[best])) {
        best = j;
      }
    }
    if (best < 0) {
      break;
    }
    passive.push_back(best);
    while (true) {
      ++it;
      Eigen::MatrixXd Ap(A.rows(), static_cast<Eigen::Index>(passive.size()));
      for (std::size_t c = 0; c < passive.size(); ++c) {
        Ap.col(static_cast<Eigen::Index>(c)) = A.col(passive[c]);
      }
      const Eigen::VectorXd sol = Ap.completeOrthogonalDecomposition().solve(b);
      Eigen::VectorXd s = Eigen::VectorXd::Zero(n);
      bool all_positive = true;
      for (std::size_t c = 0; c < passive.size(); ++c) {
        s[passive[c]] = sol[static_cast<Eigen::Index>(c)];
        all_positive = all_positive && sol[static_cast<Eigen::Index>(c)] > 1e-12;
      }
      if (all_positive) {
        x = s;
        break;
      }
      double alpha = std::numeric_limits<double>::infinity();
      bool any = false;
      for (const Eigen::Index k : passive) {
        if (s[k] <= 1e-12 && x[k] - s[k] > 1e-15) {
          alpha = std::min(alpha, x[k] / (x[k] - s[k]));
          any = true;
        }
      }
      if (!any) {
        alpha = 0.0;
      }
      x = x + alpha * (s - x);
      std::vector<Eigen::Index> keep;
      for (const Eigen::Index k : passive) {
        if (x[k] > 1e-12) {
          keep.push_back(k);
        }
      }
      passive.swap(keep);
      if (passive.empty() || it > max_iterations) {
        break;
      }
    }
    w = A.transpose() * (b - A * x);
  }
  return x;
}

DirectionProjection project_direction(const Eigen::MatrixXd &C,
                                      const Eigen::MatrixXd &J,
                                      const Eigen::Vector3d &v, double mu) {
  const Eigen::Index nv = J.cols();
  const Eigen::MatrixXd H =
      J.transpose() * J + mu * Eigen::MatrixXd::Identity(nv, nv);
  const Eigen::VectorXd g = -J.transpose() * v;
  DirectionProjection out;
  if (C.rows() == 0) {
    out.qdot = -H.llt().solve(g);
    out.duals = Eigen::VectorXd::Zero(0);
    return out;
  }
  const Eigen::LLT<Eigen::MatrixXd> llt(H);
  const Eigen::MatrixXd L = llt.matrixL();
  const auto Ltri = L.triangularView<Eigen::Lower>();
  const Eigen::VectorXd p = -Ltri.solve(g);
  const Eigen::MatrixXd At = Ltri.solve(C.transpose());
  const Eigen::VectorXd lam = nnls(At, -p);
  const Eigen::VectorXd y = p + At * lam;
  out.qdot = L.transpose().triangularView<Eigen::Upper>().solve(y);
  out.duals = lam;
  return out;
}

bool feasible_direction(const Eigen::MatrixXd &C, const Eigen::MatrixXd &J,
                        const Eigen::Vector3d &u) {
  const auto proj = project_direction(C, J, u, 1e-4);
  return (J * proj.qdot - u).norm() < 5e-3;
}

HullMinNorm hull_min_norm(const Eigen::MatrixXd &C) {
  HullMinNorm out;
  const Eigen::Index k = C.rows();
  if (k == 0) {
    out.tstar = 1.0;
    return out;
  }
  bool found = false;
  double best_t = 0.0;
  Eigen::VectorXd best_x;
  const Eigen::Index max_r = std::min<Eigen::Index>(k, 6);
  for (Eigen::Index r = 1; r <= max_r && !found; ++r) {
    std::vector<Eigen::Index> idx(static_cast<std::size_t>(r));
    for (Eigen::Index i = 0; i < r; ++i) {
      idx[static_cast<std::size_t>(i)] = i;
    }
    while (true) {
      Eigen::MatrixXd Cs(r, C.cols());
      for (Eigen::Index i = 0; i < r; ++i) {
        Cs.row(i) = C.row(idx[static_cast<std::size_t>(i)]);
      }
      const Eigen::MatrixXd G =
          Cs * Cs.transpose() + 1e-12 * Eigen::MatrixXd::Identity(r, r);
      const Eigen::VectorXd z =
          G.fullPivLu().solve(Eigen::VectorXd::Ones(r));
      const double sum = z.sum();
      if (z.allFinite() && std::isfinite(sum) && sum != 0.0) {
        const Eigen::VectorXd lam = z / sum;
        if ((lam.array() >= -1e-9).all()) {
          const Eigen::VectorXd x = Cs.transpose() * lam;
          const double xx = x.squaredNorm();
          if ((((C * x).array()) >= xx - 1e-9).all()) {
            const double t = x.norm();
            if (!found || t < best_t) {
              found = true;
              best_t = t;
              best_x = x;
            }
          }
        }
      }
      // next combination
      Eigen::Index i = r - 1;
      while (i >= 0 && idx[static_cast<std::size_t>(i)] == k - r + i) {
        --i;
      }
      if (i < 0) {
        break;
      }
      ++idx[static_cast<std::size_t>(i)];
      for (Eigen::Index j = i + 1; j < r; ++j) {
        idx[static_cast<std::size_t>(j)] = idx[static_cast<std::size_t>(j - 1)] + 1;
      }
    }
  }
  if (!found) {
    out.tstar = 0.0;
    return out;
  }
  out.tstar = best_t;
  if (best_t > 1e-6) {
    out.peel = best_x / best_t;
  }
  return out;
}

ConeArc cone_arc(const Eigen::MatrixXd &C, const Eigen::MatrixXd &J,
                 const Eigen::Vector3d &vp, const Eigen::Vector3d &ug,
                 int samples) {
  ConeArc out;
  Eigen::Vector3d e1 = ug - ug.dot(vp) * vp;
  if (e1.norm() < 1e-3) {
    e1 = Eigen::Vector3d::UnitX() - vp[0] * vp;
  }
  e1.normalize();
  const Eigen::Vector3d e2 = vp.cross(e1);
  out.e1 = e1;
  out.e2 = e2;
  const int n = std::max(samples, 3);
  const double step = 2.0 * kPi / n;
  const auto dir = [&](double a) {
    return Eigen::Vector3d(std::cos(a) * e1 + std::sin(a) * e2);
  };
  std::vector<char> fl(static_cast<std::size_t>(n));
  bool any = false;
  bool all = true;
  for (int i = 0; i < n; ++i) {
    fl[static_cast<std::size_t>(i)] = feasible_direction(C, J, dir(i * step)) ? 1 : 0;
    any = any || fl[static_cast<std::size_t>(i)];
    all = all && fl[static_cast<std::size_t>(i)];
  }
  if (!any) {
    out.kind = ConeArc::Kind::kNone;
    return out;
  }
  if (all) {
    out.kind = ConeArc::Kind::kFull;
    return out;
  }
  int best_s = -1;
  int best_len = 0;
  for (int s = 0; s < n; ++s) {
    const int prev = (s - 1 + n) % n;
    if (!fl[static_cast<std::size_t>(s)] || fl[static_cast<std::size_t>(prev)]) {
      continue;
    }
    int len = 0;
    while (fl[static_cast<std::size_t>((s + len) % n)]) {
      ++len;
    }
    if (best_s < 0 || len > best_len) {
      best_s = s;
      best_len = len;
    }
  }
  const int e = (best_s + best_len - 1) % n;
  const auto bisect = [&](double a_feasible, double a_infeasible) {
    for (int it = 0; it < 6; ++it) {
      const double m = 0.5 * (a_feasible + a_infeasible);
      if (feasible_direction(C, J, dir(m))) {
        a_feasible = m;
      } else {
        a_infeasible = m;
      }
    }
    return a_feasible;
  };
  const double a1 = bisect(best_s * step, best_s * step - step);
  const double a2 = bisect(e * step, e * step + step);
  out.kind = ConeArc::Kind::kArc;
  out.r1 = dir(a1);
  out.r2 = dir(a2);
  return out;
}

std::vector<CandidatePlan> portfolio_plans(const Eigen::Vector3d &position,
                                           const Eigen::Vector3d &goal,
                                           double anchor, double epsilon,
                                           const ContactAnalysis &contacts,
                                           PortfolioInfo *info) {
  std::vector<CandidatePlan> plans = radial_plans(position, goal, anchor, epsilon);
  PortfolioInfo local;
  local.radial = static_cast<int>(plans.size()) - 1;
  const Eigen::Vector3d ug = goal_direction(position, goal);
  const Eigen::Vector3d n_obs =
      contacts.has_contact ? unit_or(contacts.contact_normal, -ug) : Eigen::Vector3d(-ug);
  const std::vector<CandidatePlan> v2a = v2a_plans(position, goal, n_obs);

  const bool gate = contacts.rows.rows() > 0 && contacts.distinct_keys > 1 &&
                    contacts.frame_jacobian.rows() == 3 &&
                    contacts.frame_jacobian.cols() == contacts.rows.cols();
  if (!gate) {
    plans.insert(plans.end(), v2a.begin(), v2a.end());
    local.v2a = static_cast<int>(v2a.size());
  } else {
    const Eigen::MatrixXd &C = contacts.rows;
    const Eigen::MatrixXd &J = contacts.frame_jacobian;
    const HullMinNorm hull = hull_min_norm(C);
    Eigen::Vector3d vp = n_obs;
    if (hull.peel && hull.tstar > 1e-3) {
      const Eigen::Vector3d v = J * (*hull.peel);
      if (v.norm() > 1e-3) {
        vp = v.normalized();
      }
    }
    const ConeArc arc = cone_arc(C, J, vp, ug);
    std::vector<Eigen::Vector3d> present;
    if (arc.kind == ConeArc::Kind::kArc) {
      present.push_back(arc.r1);
      present.push_back(arc.r2);
      const Eigen::Vector3d mid = arc.r1 + arc.r2;
      if (mid.norm() > 1e-3) {
        present.push_back(mid.normalized());
      }
    } else if (arc.kind == ConeArc::Kind::kFull) {
      present = {arc.e1, -arc.e1, arc.e2, -arc.e2};
    } else {
      const auto [a1, a2] = tangent_basis(n_obs, ug);
      present = {a1, -a1, a2, -a2};
    }
    std::stable_sort(present.begin(), present.end(),
                     [&](const Eigen::Vector3d &a, const Eigen::Vector3d &b) {
                       return -a.dot(ug) < -b.dot(ug);
                     });
    SlideDirections dirs;
    for (std::size_t i = 0; i < present.size() && i < dirs.size(); ++i) {
      dirs[i] = present[i];
    }
    const auto cone = grammar_plans(position, goal, vp, dirs, CandidateFamily::kCone);
    plans.insert(plans.end(), cone.begin(), cone.end());
    plans.insert(plans.end(), v2a.begin(), v2a.end());
    local.cone_used = true;
    local.cone = static_cast<int>(cone.size());
    local.v2a = static_cast<int>(v2a.size());
  }
  if (info != nullptr) {
    *info = local;
  }
  return plans;
}

// ---------------------------------------------------------------------------
// RecurrenceDetector
// ---------------------------------------------------------------------------

RecurrenceDetector::RecurrenceDetector(int window_ticks, int k,
                                       int lookback_ticks,
                                       std::size_t max_history)
    : window_ticks_(std::max(1, window_ticks)), k_(std::max(1, k)),
      lookback_ticks_(std::max(0, lookback_ticks)),
      max_history_(std::max<std::size_t>(max_history,
                                         static_cast<std::size_t>(lookback_ticks) + 2)) {}

std::optional<long> RecurrenceDetector::sample(long idx, long code) {
  if (idx != next_index_) {
    throw std::invalid_argument(
        "RecurrenceDetector::sample: tick indices must be consecutive");
  }
  history_.push_back(code);
  ++next_index_;
  while (history_.size() > max_history_) {
    history_.pop_front();
    ++first_index_;
  }
  if (code >= 0 && !pending_.empty()) {
    std::vector<std::pair<long, long>> keep;
    keep.reserve(pending_.size());
    for (const auto &p : pending_) {
      if (p.second < idx && idx <= p.second + window_ticks_ && p.first == code) {
        ++count_;
      } else {
        keep.push_back(p);
      }
    }
    pending_.swap(keep);
  }
  if (!pending_.empty()) {
    pending_.erase(std::remove_if(pending_.begin(), pending_.end(),
                                  [&](const std::pair<long, long> &p) {
                                    return !(idx < p.second + window_ticks_);
                                  }),
                   pending_.end());
  }
  if (!fired_ && count_ >= k_) {
    fired_ = idx;
  }
  return fired_;
}

std::optional<long> RecurrenceDetector::row_before(long idx) const {
  if (next_index_ == 0) {
    return std::nullopt;
  }
  const long start = std::min(idx, next_index_ - 1);
  const long stop = std::max(0L, idx - lookback_ticks_);
  for (long j = start; j >= stop; --j) {
    if (j < first_index_) {
      break;
    }
    const long code = history_[static_cast<std::size_t>(j - first_index_)];
    if (code >= 0) {
      return code;
    }
  }
  return std::nullopt;
}

std::optional<long> RecurrenceDetector::register_attempt(long idx_attempt,
                                                         long idx_end) {
  const auto row = row_before(idx_attempt);
  if (row) {
    pending_.emplace_back(*row, idx_end);
  }
  return fired_;
}

// ---------------------------------------------------------------------------
// HandbackWindows
// ---------------------------------------------------------------------------

HandbackWindows::HandbackWindows(const HandbackRule &rule) : rule_(rule) {
  rule_.window_ticks = std::max(1, rule_.window_ticks);
  rule_.tail_ticks = std::max(rule_.tail_ticks, rule_.horizon_ticks);
  bound_.assign(static_cast<std::size_t>(rule_.tail_ticks / rule_.window_ticks + 1), 0);
}

void HandbackWindows::observe(int t, bool stall_row_bound) {
  if (!stall_row_bound || t < 0) {
    return;
  }
  const auto w = static_cast<std::size_t>(t / rule_.window_ticks);
  if (w < bound_.size()) {
    bound_[w] = 1;
  }
}

int HandbackWindows::bound_windows() const {
  const int windows = rule_.horizon_ticks / rule_.window_ticks;
  int n = 0;
  for (int j = 0; j < windows && j < static_cast<int>(bound_.size()); ++j) {
    n += bound_[static_cast<std::size_t>(j)] ? 1 : 0;
  }
  return n;
}

bool HandbackWindows::rejected() const {
  return bound_windows() >= rule_.min_windows && !goal_;
}

} // namespace certified_bend
} // namespace embodik
