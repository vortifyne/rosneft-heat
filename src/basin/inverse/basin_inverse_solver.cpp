#include "basin/inverse/basin_inverse_solver.hpp"

#include "numerics/optimization/gauss_newton_optimizer.hpp"
#include "numerics/optimization/pounders_optimizer.hpp"

#include <utility>

LeastSquaresSolveResult solve_basin_inverse(BasinObjective& objective,
                                            const BasinInverseSolveRequest& request,
                                            const LeastSquaresObserver& observe) {
    objective.reset_statistics();
    const auto& space = objective.parameter_space();
    const bool pounders = request.method == BasinInverseMethod::pounders;
    const auto to_p = [pounders](Eigen::VectorXd x) {
        if (pounders)
            for (Eigen::Index i = 1; i < x.size(); ++i)
                x[i] *= x[i - 1];
        return x;
    };
    const BoundedLeastSquaresProblem problem{
        .lower_bounds = space.normalized_lower_bounds(),
        .upper_bounds = space.normalized_upper_bounds(),
        .residual_count =
            objective.observations().size() + space.laplacian_penalty_size(request.regularization),
        .objective =
            [&](const Eigen::VectorXd& x, double tolerance, Eigen::MatrixXd* jacobian) {
                if (pounders)
                    return objective.evaluate(to_p(x), tolerance, nullptr, request.regularization,
                                              request.trial_output);
                return objective.evaluate(x, tolerance, jacobian, request.regularization,
                                          request.trial_output);
            },
    };
    Eigen::VectorXd initial = space.to_normalized(request.initial_parameters);
    if (pounders)
        for (Eigen::Index i = initial.size() - 1; i > 0; --i)
            initial[i] = initial[i - 1] == 0.0 ? 1.0 : initial[i] / initial[i - 1];
    const auto report = [&](int iteration, int evaluation, const Eigen::VectorXd& x,
                            const Eigen::VectorXd& residuals, bool selected) {
        if (observe)
            observe(iteration, evaluation, space.to_physical(to_p(x)), residuals, selected);
    };
    auto result = pounders ? PoundersOptimizer{}.solve(problem, initial, request.optimization, report)
                           : GaussNewtonOptimizer{}.solve(problem, initial, request.optimization, report);
    result.parameters = space.to_physical(to_p(std::move(result.parameters)));
    return result;
}
