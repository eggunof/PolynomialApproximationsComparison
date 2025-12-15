#ifndef MONOMIAL_APPROXIMATOR_H
#define MONOMIAL_APPROXIMATOR_H

#include "polynomial.h"
#include "svd.h"

/**
 * @class MonomialApproximator
 * @brief Approximates functions using monomial basis (1, x, x^2, ...) via least
 * squares.
 *
 * Supports solving via normal equations with Gaussian elimination or via SVD
 * for better stability. Also computes condition number of the Vandermonde
 * matrix.
 */
class MonomialApproximator {
 public:
  /**
   * @brief Fits the polynomial using normal equations.
   * @param x Data points.
   * @param y Function values.
   * @param degree Polynomial degree.
   * @return Fitted Polynomial.
   */
  static Polynomial FitNormal(const MatrixUtils::Vector& x,
                              const MatrixUtils::Vector& y, size_t degree);

  /**
   * @brief Fits the polynomial using SVD.
   * @param x Data points.
   * @param y Function values.
   * @param degree Polynomial degree.
   * @return Fitted Polynomial.
   */
  static Polynomial FitSvd(const MatrixUtils::Vector& x,
                           const MatrixUtils::Vector& y, size_t degree);

  /**
   * @brief Computes condition number of Vandermonde matrix.
   * @param x Points.
   * @param degree Degree.
   * @return cond = max_singular / min_singular.
   */
  static double ComputeConditionNumber(const MatrixUtils::Vector& x,
                                       size_t degree);

 private:
  /**
   * @brief Builds the Vandermonde matrix.
   * @param x Points.
   * @param degree Degree of the polynomial.
   * @return Vandermonde matrix.
   */
  static MatrixUtils::Matrix BuildVandermonde(const MatrixUtils::Vector& x,
                                              size_t degree);
};

#endif  // MONOMIAL_APPROXIMATOR_H