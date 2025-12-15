cmake_minimum_required(VERSION 4.0)
project(PolynomialApproximationsComparison)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)

include_directories(include)

add_executable(PolynomialApproximationsComparison
        src/main.cc
        src/matrix_utils.cc
        src/polynomial.cc
        src/svd.cc
        src/monomial_approximator.cc
        src/legendre_approximator.cc
        src/chebyshev_approximator.cc
)
