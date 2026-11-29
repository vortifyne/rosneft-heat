#include "basin/inverse/basin_inverse_solver.hpp"

#include "numerics/optimization/gauss_newton_optimizer.hpp"
#include "numerics/optimization/pounders_optimizer.hpp"

LeastSquaresSolveResult solve_basin_inverse(BasinObjective& objective,
                                            const BasinInverseSolveRequest& request,
                                            const BasinInverseObserver& observe) {
    objective.reset_statistics();
    const auto& space = objective.parameter_space();
    const BoundedLeastSquaresProblem problem{
        .lower_bounds = space.normalized_lower_bounds(),
        .upper_bounds = space.normalized_upper_bounds(),
        .residual_count =
            objective.observations().size() + space.gradient_penalty_size(request.regularization),
        .objective =
            [&](const Eigen::VectorXd& eta, double tolerance, Eigen::MatrixXd* jacobian) {
                return objective.evaluate(eta, tolerance, jacobian, request.regularization);
            },
    };
    const Eigen::VectorXd initial = space.to_normalized(request.initial_parameters);
    const auto report = [&](int iteration, int evaluation, const Eigen::VectorXd& eta,
                            const Eigen::VectorXd& residuals) {
        if (observe)
            observe(iteration, evaluation, space.to_physical(eta), residuals);
    };
    auto result = request.method == BasinInverseMethod::gauss_newton
                      ? GaussNewtonOptimizer{}.solve(problem, initial, request.optimization, report)
                      : PoundersOptimizer{}.solve(problem, initial, request.optimization, report);
    result.parameters = space.to_physical(result.parameters);
    return result;
}
