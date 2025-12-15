#ifndef LEGENDRE_APPROXIMATOR_H
#define LEGENDRE_APPROXIMATOR_H

#include "polynomial.h"
#include "svd.h"

/**
 * @class LegendreApproximator
 * @brief Approximates functions using Legendre polynomial basis via least
 * squares.
 *
 * Supports solving via normal equations with Gaussian elimination or via SVD
 * for better stability. Also computes condition number of the Vandermonde
 * matrix.
 */
class LegendreApproximator {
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
   * @brief Computes condition number of Legendre basis matrix.
   * @param x Points.
   * @param degree Degree of the polynomial.
   * @return cond = max_singular / min_singular.
   */
  static double ComputeConditionNumber(const MatrixUtils::Vector &x,
                                       size_t degree);

 private:
  /**
   * @brief Computes the Legendre polynomial of given order at given point.
   * @param n Order of the polynomial.
   * @param t Point where to evaluate the polynomial.
   * @return Legendre polynomial of order n evaluated at t.
   */
  static double ComputeLegendrePolynomial(size_t n, double t);

  /**
   * @brief Computes coefficients of the monomial basis for given order.
   * @param n Order of the polynomial.
   * @return Coefficients of the monomial basis for n-th order polynomial.
   */
  static MatrixUtils::Vector ComputeLegendreMonomialCoefficients(size_t n);

  /**
   * @brief Converts Legendre coefficients to monomial coefficients.
   * @param legendre_coefficients Coefficients of the Legendre polynomial.
   * @return Coefficients of the monomial polynomial.
   */
  static MatrixUtils::Vector ToMonomialCoefficients(
      const MatrixUtils::Vector &legendre_coefficients);

  /**
   * @brief Builds the Legendre basis matrix.
   * @param x Points.
   * @param degree Degree of the polynomial.
   * @return Legendre basis matrix.
   */
  static MatrixUtils::Matrix BuildBasisMatrix(const MatrixUtils::Vector &x,
                                              size_t degree);
};

#endif  // LEGENDRE_APPROXIMATOR_H