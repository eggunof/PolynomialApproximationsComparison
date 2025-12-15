#ifndef MATRIX_UTILS_H
#define MATRIX_UTILS_H

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace MatrixUtils {

/**
 * @brief A vector of doubles.
 */
using Vector = std::vector<double>;

/**
 * @brief A matrix represented as a vector of vectors.
 */
using Matrix = std::vector<Vector>;

/**
 * @brief Check if a matrix is empty.
 *
 * @param A The matrix to check.
 * @return true If the matrix is empty, false otherwise.
 */
bool IsEmpty(const Matrix& A);

/**
 * @brief Transpose a matrix.
 *
 * @param A The matrix to transpose.
 * @return The transposed matrix.
 */
Matrix Transpose(const Matrix &A);

/**
 * @brief Multiply two matrices.
 *
 * @param A The first matrix.
 * @param B The second matrix.
 * @return The product of the matrices.
 */
Matrix Multiply(const Matrix &A, const Matrix &B);

/**
 * @brief Multiply a matrix by a vector.
 *
 * @param A The matrix.
 * @param v The vector.
 * @return The product of the matrix and vector.
 */
Vector Multiply(const Matrix &A, const Vector &v);

/**
 * @brief Solve a system of linear equations using Gaussian elimination.
 *
 * @param A The coefficient matrix.
 * @param b The constant vector.
 * @return The solution vector.
 */
Vector GaussianElimination(const Matrix &A, const Vector &b);

/**
 * @brief Compute the inverse of a matrix using Gaussian elimination.
 *
 * @param A The matrix to invert.
 * @return The inverse of the matrix.
 */
Matrix Inverse(const Matrix &A);

/**
 * @brief Compute the Frobenius norm of a matrix.
 *
 * @param A The matrix.
 * @return The Frobenius norm of the matrix.
 */
double FrobeniusNorm(const Matrix &A);

/**
 * @brief Add Gaussian noise to a vector.
 *
 * @param v The vector to add noise to.
 * @param sigma The standard deviation of the Gaussian distribution.
 * @return The vector with Gaussian noise added.
 */
Vector AddGaussianNoise(const Vector &v, double sigma);

/**
 * @brief Measure the execution time of a function.
 *
 * @tparam Func The type of the function.
 * @param func The function to measure the execution time of.
 * @return The execution time of the function in milliseconds.
 */
template <typename Func>
double MeasureTime(Func func) {
  auto start = std::chrono::high_resolution_clock::now();
  func();
  auto end = std::chrono::high_resolution_clock::now();
  return std::chrono::duration<double, std::milli>(end - start).count();
}

Matrix Identity(size_t n);

}  // namespace MatrixUtils

#endif