#ifndef POLYNOMIAL_H
#define POLYNOMIAL_H

#include <utility>

#include "matrix_utils.h"

/**
 * @class Polynomial
 * @brief Represents a polynomial and provides evaluation methods.
 *
 * This class stores coefficients of a polynomial p(x) = c0 + c1 x + c2 x^2 +
 * ... + cn x^n. It allows evaluation at single points or vectors of points, and
 * computation of errors against true values.
 */
class Polynomial {
 public:
  Polynomial() = default;

  /**
   * @brief Constructs a polynomial from coefficients.
   * @param coefficients Vector of coefficients, starting from constant term.
   */
  explicit Polynomial(MatrixUtils::Vector coefficients)
      : coefficients(std::move(coefficients)) {}

  /**
   * @brief Evaluates the polynomial at a single point.
   * @param x The input value.
   * @return p(x).
   */
  [[nodiscard]] double Evaluate(double x) const;

  /**
   * @brief Evaluates the polynomial at multiple points.
   * @param x Vector of input values.
   * @return Vector of p(x) values.
   */
  [[nodiscard]] MatrixUtils::Vector Evaluate(
      const MatrixUtils::Vector &x) const;

  /**
   * @brief Computes L2 error norm against true values.
   * @param x Points.
   * @param y_true True values.
   * @return sqrt(sum (p(x_i) - y_i)^2).
   */
  [[nodiscard]] double ComputeL2Error(const MatrixUtils::Vector &x,
                                      const MatrixUtils::Vector &y_true) const;

 private:
  MatrixUtils::Vector coefficients;
};



#endif  // POLYNOMIAL_H