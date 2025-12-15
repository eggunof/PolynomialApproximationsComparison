/**
 * @file chebyshev_approximator.cc
 * @brief Implementation of ChebyshevApproximator class
 */

#include "chebyshev_approximator.h"

/**
 * @brief Computes the Chebyshev polynomial of degree n at point t
 * @param n Degree of the polynomial
 * @param t Point at which to evaluate the polynomial
 * @return Value of the Chebyshev polynomial at t
 */
double ChebyshevApproximator::ComputeChebyshevPolynomial(size_t n, double t) {
  if (n == 0) return 1.0;
  if (n == 1) return t;
  double p0 = 1.0, p1 = t;
  for (size_t k = 2; k <= n; ++k) {
    double p2 = 2.0 * t * p1 - p0;
    p0 = p1;
    p1 = p2;
  }
  return p1;
}

/**
 * @brief Computes the coefficients of the monomial of degree n
 * @param n Degree of the monomial
 * @return Coefficients of the monomial of degree n
 */
MatrixUtils::Vector ChebyshevApproximator::ComputeChebyshevMonomialCoefficients(
    size_t n) {
  if (n == 0) return {1.0};
  if (n == 1) return {0.0, 1.0};
  MatrixUtils::Vector p0 = {1.0};
  MatrixUtils::Vector p1 = {0.0, 1.0};
  for (size_t k = 2; k <= n; ++k) {
    MatrixUtils::Vector xp1(k, 0.0);
    for (size_t i = 0; i < p1.size(); ++i) {
      if (i + 1 < xp1.size()) xp1[i + 1] = p1[i];
    }
    MatrixUtils::Vector p2(k, 0.0);
    for (size_t i = 0; i < xp1.size(); ++i) p2[i] += 2.0 * xp1[i];
    for (size_t i = 0; i < p0.size(); ++i) p2[i] -= p0[i];
    p0 = p1;
    p1 = p2;
  }
  return p1;
}

/**
 * @brief Converts Chebyshev coefficients to monomial coefficients
 * @param cheb_coefficients Chebyshev coefficients
 * @return Monomial coefficients
 */
MatrixUtils::Vector ChebyshevApproximator::ToMonomialCoefficients(
    const MatrixUtils::Vector &cheb_coefficients) {
  size_t deg = cheb_coefficients.size() - 1;
  MatrixUtils::Vector result(deg + 1, 0.0);
  for (size_t k = 0; k <= deg; ++k) {
    MatrixUtils::Vector mono = ComputeChebyshevMonomialCoefficients(k);
    for (size_t i = 0; i < mono.size(); ++i) {
      result[i] += cheb_coefficients[k] * mono[i];
    }
  }
  return result;
}

/**
 * @brief Fits a polynomial to the given points
 * @param x Input points
 * @param y Input values
 * @param degree Degree of the polynomial
 * @return The fitted polynomial
 */
Polynomial ChebyshevApproximator::Fit(const MatrixUtils::Vector &x,
                                      const MatrixUtils::Vector &y,
                                      const size_t degree) {
  const size_t m = x.size();
  const double h = 2.0 / static_cast<double>(m - 1);
  MatrixUtils::Vector coeffs(degree + 1, 0.0);
  for (size_t k = 0; k <= degree; ++k) {
    double sum = 0.0;
    for (size_t i = 0; i < m; ++i) {
      sum += y[i] * ComputeChebyshevPolynomial(k, x[i]);
    }
    const double norm_factor = (k == 0 ? 1.0 / M_PI : 2.0 / M_PI);
    coeffs[k] = h * sum * norm_factor;
  }
  return Polynomial(ToMonomialCoefficients(coeffs));
}

/**
 * @brief Builds the basis matrix for the given points and degree
 * @param x Input points
 * @param degree Degree of the polynomial
 * @return The basis matrix
 */
MatrixUtils::Matrix ChebyshevApproximator::BuildBasisMatrix(
    const MatrixUtils::Vector &x, size_t degree) {
  size_t m = x.size();
  MatrixUtils::Matrix V(m, MatrixUtils::Vector(degree + 1, 0.0));
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j <= degree; ++j) {
      V[i][j] = ComputeChebyshevPolynomial(j, x[i]);
    }
  }
  return V;
}

/**
 * @brief Computes the condition number of the basis matrix
 * @param x Input points
 * @param degree Degree of the polynomial
 * @return The condition number of the basis matrix
 */
double ChebyshevApproximator::ComputeConditionNumber(
    const MatrixUtils::Vector &x, size_t degree) {
  auto V = BuildBasisMatrix(x, degree);
  auto decomp = SVD::JacobiSVD(V);
  double max_s = *std::max_element(decomp.S.begin(), decomp.S.end());
  double min_s = *std::min_element(decomp.S.begin(), decomp.S.end());
  return (min_s > 1e-12) ? max_s / min_s
                         : std::numeric_limits<double>::infinity();
}