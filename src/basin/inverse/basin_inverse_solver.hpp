#pragma once

#include "basin/inverse/basin_objective.hpp"
#include "numerics/optimization/bounded_least_squares_problem.hpp"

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
    std::filesystem::path trial_output{};
};

// The returned parameters are basal heat fluxes in W/m².
[[nodiscard]] LeastSquaresSolveResult solve_basin_inverse(
    BasinObjective& objective, const BasinInverseSolveRequest& request,
    const LeastSquaresObserver& observe = {});
