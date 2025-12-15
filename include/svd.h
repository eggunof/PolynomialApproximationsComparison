#ifndef SVD_H
#define SVD_H

#include <algorithm>
#include <numeric>

#include "matrix_utils.h"

namespace SVD {

/**
 * @struct Decomposition
 * @brief Thin SVD: A ≈ U * Σ * Vᵀ   (U – m×r, Σ – r×r, V – n×r)
 */
struct Decomposition {
  MatrixUtils::Matrix U;   // m × r
  MatrixUtils::Vector S;   // r (sorted descending)
  MatrixUtils::Matrix Vt;  // r × n
  size_t rank;             // effective rank (number of σ > tol)
};

/**
 * @brief Jacobi (one-sided) SVD with column pivoting and rank estimation.
 *        Works reliably for our small Vandermonde matrices (n ≤ 30).
 */
Decomposition JacobiSVD(const MatrixUtils::Matrix& A, double tol = 1e-12);

}  // namespace SVD

#endif  // SVD_H