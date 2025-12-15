
#include "legendre_approximator.h"

/**
 * Computes the Legendre polynomial of degree `n` at point `t`.
 *
 * @param n The degree of the polynomial.
 * @param t The point at which to evaluate the polynomial.
 * @return The value of the Legendre polynomial at `t`.
 */
double LegendreApproximator::ComputeLegendrePolynomial(size_t n, double t) {
  if (n == 0) return 1.0;
  if (n == 1) return t;
  double p0 = 1.0, p1 = t;
  for (size_t k = 2; k <= n; ++k) {
    double p2 = (static_cast<double>(2 * k - 1) * t * p1 -
                 static_cast<double>(k - 1) * p0) /
                static_cast<double>(k);
    p0 = p1;
    p1 = p2;
  }
  return p1;
}

/**
 * Computes the coefficients of the Legendre polynomial of degree `n`.
 *
 * @param n The degree of the polynomial.
 * @return The coefficients of the Legendre polynomial of degree `n`.
 */
MatrixUtils::Vector LegendreApproximator::ComputeLegendreMonomialCoefficients(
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
    for (size_t i = 0; i < xp1.size(); ++i) {
      p2[i] += static_cast<double>(2 * k - 1) / static_cast<double>(k) * xp1[i];
    }
    for (size_t i = 0; i < p0.size(); ++i) {
      p2[i] -= static_cast<double>(k - 1) / static_cast<double>(k) * p0[i];
    }
    p0 = p1;
    p1 = p2;
  }
  return p1;
}

/**
 * Converts the Legendre coefficients to monomial coefficients.
 *
 * @param legendre_coefficients The Legendre coefficients.
 * @return The monomial coefficients.
 */
MatrixUtils::Vector LegendreApproximator::ToMonomialCoefficients(
    const MatrixUtils::Vector &legendre_coefficients) {
  size_t deg = legendre_coefficients.size() - 1;
  MatrixUtils::Vector result(deg + 1, 0.0);
  for (size_t k = 0; k <= deg; ++k) {
    MatrixUtils::Vector mono = ComputeLegendreMonomialCoefficients(k);
    for (size_t i = 0; i < mono.size(); ++i) {
      result[i] += legendre_coefficients[k] * mono[i];
    }
  }
  return result;
}

/**
 * Fits a polynomial to the given data using Legendre polynomials.
 *
 * @param x The abscissas of the data points.
 * @param y The ordinates of the data points.
 * @param degree The degree of the polynomial to fit.
 * @return The polynomial that fits the data.
 *
 * @throws std::invalid_argument If the size of `x` and `y` differ.
 */
Polynomial LegendreApproximator::Fit(const MatrixUtils::Vector &x,
                                     const MatrixUtils::Vector &y,
                                     const size_t degree) {
  // Check that x and y have the same size.
  if (x.size() != y.size()) {
    throw std::invalid_argument("The size of x and y must be the same.");
  }

  // Get the number of data points and compute the width of the interval.
  const size_t m = x.size();
  const double h = 2.0 / static_cast<double>(m - 1);

  // Initialize the coefficients of the polynomial.
  MatrixUtils::Vector coeffs(degree + 1, 0.0);

  // Compute the coefficients of the polynomial.
  for (size_t k = 0; k <= degree; ++k) {
    // Compute the sum of the weighted Legendre polynomials.
    double sum = 0.0;
    for (size_t i = 0; i < m; ++i) {
      sum += y[i] * ComputeLegendrePolynomial(k, x[i]);
    }

    // Compute the normalization factor and update the coefficients.
    const double norm_factor = static_cast<double>(2 * k + 1) / 2.0;
    coeffs[k] = h * sum * norm_factor;
  }

  // Convert the Legendre coefficients to monomial coefficients and return the
  // polynomial.
  return Polynomial(ToMonomialCoefficients(coeffs));
}

/**
 * Builds the basis matrix for the Legendre approximation.
 *
 * @param x The abscissas of the points.
 * @param degree The degree of the Legendre approximation.
 * @return The basis matrix.
 */
MatrixUtils::Matrix LegendreApproximator::BuildBasisMatrix(
    const MatrixUtils::Vector &x, size_t degree) {
  size_t m = x.size();
  MatrixUtils::Matrix V(m, MatrixUtils::Vector(degree + 1, 0.0));
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j <= degree; ++j) {
      V[i][j] = ComputeLegendrePolynomial(j, x[i]);
    }
  }
  return V;
}

/**
 * Computes the condition number of the Legendre approximation.
 *
 * @param x The abscissas of the points.
 * @param degree The degree of the Legendre approximation.
 * @return The condition number of the Legendre approximation.
 */
double LegendreApproximator::ComputeConditionNumber(
    const MatrixUtils::Vector &x, size_t degree) {
  auto V = BuildBasisMatrix(x, degree);
  auto decomp = SVD::JacobiSVD(V);