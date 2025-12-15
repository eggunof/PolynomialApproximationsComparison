/**
 * @file chebyshev_approximator.h
 * @brief Provides an approximation of functions using Chebyshev polynomial
 * basis.
 */

#ifndef CHEBYSHEV_APPROXIMATOR_H
#define CHEBYSHEV_APPROXIMATOR_H

#include <cmath>

#include "polynomial.h"
#include "svd.h"

/**
 * @class ChebyshevApproximator
 * @brief Approximates functions using Chebyshev polynomial basis via least
 * squares.
 *
 * Supports solving via normal equations with Gaussian elimination or via SVD
 * for better stability. Also computes condition number of the Vandermonde
 * matrix.
 */
class ChebyshevApproximator {
 public:
  /**
   * @brief Fits the polynomial using normal equations.
   * @param x Data points.
   * @param y Function values.
   * @param degree Polynomial degree.
   * @return Fitted Polynomial.
   */
  static Polynomial Fit(const MatrixUtils::Vector &x,
                        const MatrixUtils::Vector &y, size_t degree);

  /**
   * @brief Computes condition number of Chebyshev basis matrix.
   * @param x Points.
   * @param degree Degree of the polynomial.
   * @return cond = max_singular / min_singular.
   */
  static double ComputeConditionNumber(const MatrixUtils::Vector &x,
                                       size_t degree);

 private:
  /**
   * @brief Computes the Chebyshev polynomial of given order at given point.
   * @param n Order of the polynomial.
   * @param t Point where to evaluate the polynomial.
   * @return Chebyshev polynomial of order n evaluated at t.
   */
  static double ComputeChebyshevPolynomial(size_t n, double t);

  /**
   * @brief Computes coefficients of the monomial basis for given order.
   * @param n Order of the polynomial.
   * @return Coefficients of the monomial basis for n-th order polynomial.
   */
  static MatrixUtils::Vector ComputeChebyshevMonomialCoefficients(size_t n);

  /**
   * @brief Converts Chebyshev coefficients to monomial coefficients.
   * @param cheb_coefficients Coefficients of the Chebyshev polynomial.
   * @return Coefficients of the monomial polynomial.
   */
  static MatrixUtils::Vector ToMonomialCoefficients(
      const MatrixUtils::Vector &cheb_coefficients);

  /**
   * @brief Builds the Chebyshev basis matrix.
   * @param x Data points.
   * @param degree Polynomial degree.
   * @return Vandermonde matrix.
   */
  static MatrixUtils::Matrix BuildBasisMatrix(const MatrixUtils::Vector &x,
                                              size_t degree);
};

#endif  // CHEBYSHEV_APPROXIMATOR_H