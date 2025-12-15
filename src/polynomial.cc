
#include "polynomial.h"

double Polynomial::Evaluate(double x) const {
  double result = 0.0;
  double power = 1.0;
  for (double c : coefficients) {
    result += c * power;
    power *= x;
  }
  return result;
}

MatrixUtils::Vector Polynomial::Evaluate(const MatrixUtils::Vector &x) const {
  MatrixUtils::Vector y(x.size(), 0.0);
  for (size_t i = 0; i < x.size(); ++i) y[i] = Evaluate(x[i]);
  return y;
}

double Polynomial::ComputeL2Error(const MatrixUtils::Vector &x,
                                  const MatrixUtils::Vector &y_true) const {
  if (x.size() != y_true.size())
    throw std::invalid_argument("Dimension mismatch for error calculation");
  MatrixUtils::Vector y_pred = Evaluate(x);
  double sum = 0.0;
  for (size_t i = 0; i < x.size(); ++i) {
    double diff = y_pred[i] - y_true[i];
    sum += diff * diff;
  }
  return std::sqrt(sum);
}
