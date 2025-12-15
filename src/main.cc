#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "chebyshev_approximator.h"
#include "legendre_approximator.h"
#include "matrix_utils.h"
#include "monomial_approximator.h"

using MatrixUtils::Vector;

double sine_cosine(double x) {
  return std::sin(4 * M_PI * x) + std::cos(2 * M_PI * x);
}

double runge(double x) { return 1.0 / (1.0 + 25 * x * x); }

Vector linspace(double start, double end, size_t num) {
  Vector v(num);
  double step = (end - start) / static_cast<double>(num - 1);
  for (size_t i = 0; i < num; ++i) {
    v[i] = start + static_cast<double>(i) * step;
  }
  return v;
}

// Write dat
void write_dat(const std::string &filename, const Vector &x, const Vector &y) {
  std::ofstream out(filename);
  for (size_t i = 0; i < x.size(); ++i) out << x[i] << " " << y[i] << std::endl;
}

// Generate and run gnuplot script
void generate_plot(const std::string &func_name, size_t degree) {
  std::ofstream gp("plot.gp");
  gp << "set terminal pngcairo size 1000,700" << std::endl;
  gp << "set output '" << func_name << "_degree" << degree << ".png'"
     << std::endl;
  gp << "set grid" << std::endl;
  gp << "plot "
        "'exact.dat' w l title 'Exact', "
        "'monomial_normal.dat' w l title 'Monomial Normal', "
        "'monomial_svd.dat' w l title 'Monomial SVD', "
        "'legendre.dat' w l title 'Legendre', "
        "'chebyshev.dat' w l title 'Chebyshev'"
     << std::endl;
  std::system("gnuplot plot.gp");
}

int main() {
  size_t num_points = 1000;
  Vector x = linspace(-1.0, 1.0, num_points);
  Vector y_sine = Vector(num_points);
  Vector y_runge = Vector(num_points);
  for (size_t i = 0; i < num_points; ++i) {
    y_sine[i] = sine_cosine(x[i]);
    y_runge[i] = runge(x[i]);
  }
  Vector y_sine_noisy = MatrixUtils::AddGaussianNoise(y_sine, 0.05);
  Vector y_runge_noisy = MatrixUtils::AddGaussianNoise(y_runge, 0.05);

  std::vector<size_t> degrees = {10, 15, 20, 25};

  std::cout << std::setw(10) << "Degree" << std::setw(20) << "Method"
            << std::setw(15) << "Condition" << std::setw(15) << "Time (ms)"
            << std::setw(15) << "L2 Error" << std::endl;

  for (size_t deg : degrees) {
    Vector y = y_sine_noisy;

    // Monomial Normal
    Polynomial p_monomial_normal;
    double time_monomial_normal = MatrixUtils::MeasureTime([&]() {
      p_monomial_normal = MonomialApproximator::FitNormal(x, y, deg);
    });
    double condition_monomial =
        MonomialApproximator::ComputeConditionNumber(x, deg);
    double error_monomial_normal = p_monomial_normal.ComputeL2Error(x, y);

    std::cout << std::setw(10) << deg << std::setw(20) << "Monomial Normal"
              << std::setw(15) << condition_monomial << std::setw(15)
              << time_monomial_normal << std::setw(15) << error_monomial_normal
              << std::endl;

    // Monomial SVD
    Polynomial p_monomial_svd;
    double time_monomial_svd = MatrixUtils::MeasureTime(
        [&]() { p_monomial_svd = MonomialApproximator::FitSvd(x, y, deg); });
    double error_monomial_svd = p_monomial_svd.ComputeL2Error(x, y);

    std::cout << std::setw(10) << deg << std::setw(20) << "Monomial SVD"
              << std::setw(15) << condition_monomial << std::setw(15)
              << time_monomial_svd << std::setw(15) << error_monomial_svd
              << std::endl;

    // Legendre
    Polynomial p_legendre;
    double time_legendre = MatrixUtils::MeasureTime(
        [&]() { p_legendre = LegendreApproximator::Fit(x, y, deg); });
    double condition_legendre =
        LegendreApproximator::ComputeConditionNumber(x, deg);
    double error_legendre = p_legendre.ComputeL2Error(x, y);

    std::cout << std::setw(10) << deg << std::setw(20) << "Legendre"
              << std::setw(15) << condition_legendre << std::setw(15)
              << time_legendre << std::setw(15) << error_legendre << std::endl;

    // Chebyshev
    Polynomial p_chebyshev;
    double time_chebyshev = MatrixUtils::MeasureTime(
        [&]() { p_chebyshev = ChebyshevApproximator::Fit(x, y, deg); });
    double condition_chebyshev =
        ChebyshevApproximator::ComputeConditionNumber(x, deg);
    double error_chebyshev = p_chebyshev.ComputeL2Error(x, y);

    std::cout << std::setw(10) << deg << std::setw(20) << "Chebyshev"
              << std::setw(15) << condition_chebyshev << std::setw(15)
              << time_chebyshev << std::setw(15) << error_chebyshev
              << std::endl;

    // Write for plots
    write_dat("exact.dat", x, y);
    write_dat("monomial_normal.dat", x, p_monomial_normal.Evaluate(x));
    write_dat("monomial_svd.dat", x, p_monomial_svd.Evaluate(x));
    write_dat("legendre.dat", x, p_legendre.Evaluate(x));
    write_dat("chebyshev.dat", x, p_chebyshev.Evaluate(x));

    generate_plot("runge", deg);
  }

  // Repeat for sine_cosine and noisy if needed

  return 0;
}