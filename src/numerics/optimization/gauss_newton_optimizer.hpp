#pragma once

#include "numerics/optimization/bounded_least_squares_problem.hpp"

class GaussNewtonOptimizer {
public:
    // Parameters are nonincreasing and share the same lower and upper bounds.
    LeastSquaresSolveResult solve(const BoundedLeastSquaresProblem& problem,
                                  const Eigen::VectorXd& initial,
                                  const LeastSquaresSolveRequest& request,
                                  const LeastSquaresObserver& observe = {});
};
