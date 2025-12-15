#include "matrix_utils.h"

namespace MatrixUtils {

bool IsEmpty(const Matrix &A) { return A.empty() || A[0].empty(); }

Matrix Transpose(const Matrix &A) {
  if (A.empty()) throw std::invalid_argument("Matrix is empty");

  size_t rows = A.size();
  size_t cols = A[0].size();

  Matrix T(cols, Vector(rows, 0.0));
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < cols; ++j) {
      T[j][i] = A[i][j];
    }
  }
  return T;
}

Matrix Multiply(const Matrix &A, const Matrix &B) {
  if (A.empty() || B.empty() || A[0].size() != B.size())
    throw std::invalid_argument("Dimension mismatch for multiplication");

  size_t m = A.size(), n = A[0].size(), p = B[0].size();
  Matrix C(m, Vector(p, 0.0));
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < p; ++j) {
      for (size_t k = 0; k < n; ++k) {
        C[i][j] += A[i][k] * B[k][j];
      }
    }
  }
  return C;
}

Vector Multiply(const Matrix &A, const Vector &v) {
  if (A.empty() || A[0].size() != v.size())
    throw std::invalid_argument(
        "Dimension mismatch for matrix-vector multiplication");

  size_t m = A.size();
  Vector result(m, 0.0);
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < v.size(); ++j) {
      result[i] += A[i][j] * v[j];
    }
  }
  return result;
}

/**
 * Solves a system of linear equations using Gaussian elimination with partial
 * pivoting.
 *
 * @param A The coefficient matrix (n x n).
 * @param b The right-hand side vector (n x 1).
 * @return The solution vector (n x 1).
 * @throws std::invalid_argument if the dimensions of A and b do not match.
 * @throws std::invalid_argument if the matrix A is singular.
 */
Vector GaussianElimination(const Matrix &A, const Vector &b) {
  if (A.size() != A[0].size() || A.size() != b.size())
    throw std::invalid_argument("Invalid dimensions for Gaussian elimination");

  const size_t n = A.size();
  Matrix aug(n, Vector(n + 1));
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) {
      aug[i][j] = A[i][j];
    }
    aug[i][n] = b[i];
  }

  // forward elimination with partial pivoting:
  for (size_t p = 0; p < n; ++p) {
    size_t max_row = p;
    // Find the row with the largest absolute value in the p-th column
    for (size_t i = p + 1; i < n; ++i) {
      if (std::abs(aug[i][p]) > std::abs(aug[max_row][p])) max_row = i;
    }
    // Swap rows to ensure the diagonal element is the largest
    std::swap(aug[p], aug[max_row]);
    if (std::abs(aug[p][p]) < 1e-12)
      throw std::invalid_argument("Matrix is singular");
    // Perform row operations to eliminate all entries below the diagonal
    for (size_t i = p + 1; i < n; ++i) {
      const double alpha = aug[i][p] / aug[p][p];
      // Subtract alpha times the p-th row from the i-th row
      for (size_t j = p; j <= n; ++j) {
        aug[i][j] -= alpha * aug[p][j];
      }
    }
  }

  // Back substitution
  Vector x(n, 0.0);
  for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
    double sum = 0.0;
    for (size_t j = i + 1; j < n; ++j) {
      sum += aug[i][j] * x[j];
    }
    x[i] = (aug[i][n] - sum) / aug[i][i];
  }
  return x;
}

Matrix Inverse(const Matrix &A) {
  const size_t n = A.size();
  if (n != A[0].size()) throw std::invalid_argument("Matrix must be square");

  Matrix aug(n, Vector(2 * n, 0.0));
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) aug[i][j] = A[i][j];
    aug[i][i + n] = 1.0;
  }
  for (size_t p = 0; p < n; ++p) {
    size_t max_row = p;
    for (size_t i = p + 1; i < n; ++i) {
      if (std::abs(aug[i][p]) > std::abs(aug[max_row][p])) max_row = i;
    }
    std::swap(aug[p], aug[max_row]);
    if (std::abs(aug[p][p]) < 1e-12)
      throw std::invalid_argument("Matrix is singular");
    double pivot = aug[p][p];
    for (size_t j = 0; j < 2 * n; ++j) aug[p][j] /= pivot;
    for (size_t i = 0; i < n; ++i) {
      if (i != p) {
        const double alpha = aug[i][p];
        for (size_t j = 0; j < 2 * n; ++j) aug[i][j] -= alpha * aug[p][j];
      }
    }
  }
  Matrix inv(n, Vector(n, 0.0));
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) {
      inv[i][j] = aug[i][j + n];
    }
  }
  return inv;
}

double FrobeniusNorm(const Matrix &A) {
  double sum = 0.0;
  for (const auto &row : A) {
    for (double val : row) sum += val * val;
  }
  return std::sqrt(sum);
}

Vector AddGaussianNoise(const Vector &v, double sigma) {
  Vector noisy = v;
  std::random_device rd;
  std::mt19937 gen(rd());
  std::normal_distribution<double> dist(0.0, sigma);
  for (double &val : noisy) val += dist(gen);
  return noisy;
}

Matrix Identity(size_t n) {
  Matrix I(n, Vector(n, 0.0));
  for (size_t i = 0; i < n; ++i) {
    I[i][i] = 1.0;
  }
  return I;
}

}  // namespace MatrixUtils