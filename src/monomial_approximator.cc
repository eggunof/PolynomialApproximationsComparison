
#include "monomial_approximator.h"

MatrixUtils::Matrix MonomialApproximator::BuildVandermonde(
    const MatrixUtils::Vector& x, const size_t degree) {
  const size_t m = x.size();
  MatrixUtils::Matrix V(m, MatrixUtils::Vector(degree + 1, 0.0));
  for (size_t i = 0; i < m; ++i) {
    double power = 1.0;
    for (size_t j = 0; j <= degree; ++j) {
      V[i][j] = power;
      power *= x[i];
    }
  }
  return V;
}

Polynomial MonomialApproximator::FitNormal(const MatrixUtils::Vector& x,
                                           const MatrixUtils::Vector& y,
                                           size_t degree) {
  const auto V = BuildVandermonde(x, degree);
  const auto Vt = MatrixUtils::Transpose(V);
  const auto normal = MatrixUtils::Multiply(Vt, V);
  const auto rhs = MatrixUtils::Multiply(Vt, y);
  const auto coeffs = MatrixUtils::GaussianElimination(normal, rhs);
  return Polynomial(coeffs);
}

Polynomial MonomialApproximator::FitSvd(const MatrixUtils::Vector& x,
                                        const MatrixUtils::Vector& y,
                                        size_t degree) {
  const auto V = BuildVandermonde(x, degree);    // m × (n+1)
  const auto [U, S, Vt, rank] = SVD::JacobiSVD(V, 1e-10);
  // U - m × r
  // S - r
  // Vt - r × (n+1)

  // Pseudo-inverse: V * Σ⁺ * UT y
  MatrixUtils::Vector temp(rank, 0.0);
  for (size_t i = 0; i < rank; ++i) {
    double sum = 0.0;
    for (size_t j = 0; j < U.size(); ++j)
      sum += U[j][i] * y[j];
    if (S[i] > 1e-12) temp[i] = sum / S[i];
    // otherwise, automatically 0 – throw away the bad direction
  }

  MatrixUtils::Vector coeffs(degree + 1, 0.0);
  for (size_t i = 0; i < rank; ++i) {
    for (size_t j = 0; j <= degree; ++j) coeffs[j] += Vt[i][j] * temp[i];
  }

  return Polynomial(coeffs);
}

double MonomialApproximator::ComputeConditionNumber(
    const MatrixUtils::Vector& x, size_t degree) {
  auto V = BuildVandermonde(x, degree);
  auto decomp = SVD::JacobiSVD(V);
  double max_s = *std::max_element(decomp.S.begin(), decomp.S.end());
  double min_s = *std::min_element(decomp.S.begin(), decomp.S.end());
  return (min_s > 1e-12) ? max_s / min_s
                         : std::numeric_limits<double>::infinity();
}