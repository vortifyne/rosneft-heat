#pragma once

#include "basin/inverse/basin_objective.hpp"
#include "numerics/optimization/bounded_least_squares_problem.hpp"

#include <functional>

enum class BasinInverseMethod {
    pounders,
    gauss_newton
};

struct BasinInverseSolveRequest {
    Eigen::VectorXd initial_parameters; // Basal flux [W/m²], oldest to youngest.
    LeastSquaresSolveRequest optimization{.gatol = 1e-6,
                                          .grtol = 1e-6,
                                          .gttol = 1e-6,
                                          .maxiter = 10,
                                          .maxfev = 100,
                                          .residual_tolerance = 1.0};
    BasinInverseMethod method = BasinInverseMethod::gauss_newton;
    double regularization = 0.0;
};

// Optimizer iteration, forward evaluation, physical parameters, weighted data and penalty
// residuals.
using BasinInverseObserver =
    std::function<void(int, int, const Eigen::VectorXd&, const Eigen::VectorXd&)>;

// The returned parameters are basal heat fluxes in W/m².
[[nodiscard]] LeastSquaresSolveResult solve_basin_inverse(
    BasinObjective& objective, const BasinInverseSolveRequest& request,
    const BasinInverseObserver& observe = {});
