#include "svd.h"

#include <cmath>
#include <limits>

namespace SVD {

static void ApplyGivensLeft(MatrixUtils::Matrix& A, size_t i, size_t j,
                            double c, double s) {
  size_t m = A.size();
  for (size_t row = 0; row < m; ++row) {
    double tau1 = A[row][i];
    double tau2 = A[row][j];
    A[row][i] = c * tau1 + s * tau2;
    A[row][j] = -s * tau1 + c * tau2;
  }
}

Decomposition JacobiSVD(const MatrixUtils::Matrix& A, double tol) {
  if (A.empty() || A[0].empty())
    throw std::invalid_argument("Empty matrix in SVD");

  size_t m = A.size();
  size_t n = A[0].size();

  // Работает и копируем матрицу – будем её разрушать
  MatrixUtils::Matrix Q = A;                         // m × n
  MatrixUtils::Matrix V = MatrixUtils::Identity(n);  // n × n

  const int maxSweeps = 30;

  for (int sweep = 0; sweep < maxSweeps; ++sweep) {
    bool changed = false;
    for (size_t p = 0; p < n; ++p) {
      for (size_t q = p + 1; q < n; ++q) {
        // Вычисляем норму столбцов p и q
        double norm_p = 0.0, norm_q = 0.0;
        for (size_t i = 0; i < m; ++i) {
          norm_p += Q[i][p] * Q[i][p];
          norm_q += Q[i][q] * Q[i][q];
        }
        if (norm_q > norm_p) {  // простенький column pivoting
          for (size_t i = 0; i < m; ++i) std::swap(Q[i][p], Q[i][q]);
          std::swap(V[p], V[q]);
          std::swap(norm_p, norm_q);
        }

        double dot = 0.0;
        for (size_t i = 0; i < m; ++i) dot += Q[i][p] * Q[i][q];

        if (std::abs(dot) < tol * std::sqrt(norm_p * norm_q))
          continue;  // уже почти ортогональны

        changed = true;

        // Givens rotation, которая обнуляет Q[:,q] в смысле скалярного
        // произведения
        double r = std::hypot(norm_p, dot);
        double c = std::sqrt(norm_p) / r;
        double s = dot / (r * std::sqrt(norm_q));

        ApplyGivensLeft(Q, p, q, c, s);

        // Обновляем правые векторы V
        for (size_t k = 0; k < n; ++k) {
          double tp = V[p][k];
          double tq = V[q][k];
          V[p][k] = c * tp + s * tq;
          V[q][k] = -s * tp + c * tq;
        }
      }
    }
    if (!changed) break;
  }

  // Вычисляем сингулярные значения = нормы столбцов Q
  MatrixUtils::Vector S(n);
  for (size_t j = 0; j < n; ++j) {
    double norm = 0.0;
    for (size_t i = 0; i < m; ++i) norm += Q[i][j] * Q[i][j];
    S[j] = std::sqrt(norm);
  }

  // Сортируем по убыванию
  std::vector<size_t> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(),
            [&](size_t a, size_t b) { return S[a] > S[b]; });

  MatrixUtils::Vector Ssorted(n);
  MatrixUtils::Matrix Vsorted(n, MatrixUtils::Vector(n, 0.0));
  for (size_t i = 0; i < n; ++i) {
    size_t j = idx[i];
    Ssorted[i] = S[j];
    for (size_t k = 0; k < n; ++k) Vsorted[i][k] = V[j][k];
  }

  // Определяем эффективный ранг
  size_t rank = 0;
  for (; rank < n; ++rank)
    if (Ssorted[rank] < tol) break;

  if (rank == 0) rank = 1;  // хотя бы один столбец

  // Формируем тонкое SVD
  MatrixUtils::Matrix U(m, MatrixUtils::Vector(rank, 0.0));
  for (size_t j = 0; j < rank; ++j) {
    double sigma = Ssorted[j];
    for (size_t i = 0; i < m; ++i)
      U[i][j] = Q[i][idx[j]] / sigma;  // вот правильное U!
  }

  MatrixUtils::Matrix Vt(rank, MatrixUtils::Vector(n, 0.0));
  for (size_t i = 0; i < rank; ++i)
    for (size_t j = 0; j < n; ++j) Vt[i][j] = Vsorted[i][j];

  return {U, Ssorted, Vt, rank};
}

}  // namespace SVD