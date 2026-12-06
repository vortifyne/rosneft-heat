#pragma once

#include <Eigen/Core>
#include <functional>

using LeastSquaresResidualFunction = std::function<Eigen::VectorXd(const Eigen::VectorXd&)>;

[[nodiscard]] inline double least_squares_objective(const Eigen::VectorXd& residuals) {
    return 0.5 * residuals.squaredNorm();
}

struct LeastSquaresEvaluation {
    Eigen::VectorXd residuals;
    bool within_errors;
};

struct BoundedLeastSquaresProblem {
    Eigen::VectorXd lower_bounds;
    Eigen::VectorXd upper_bounds;
    Eigen::Index residual_count;
    LeastSquaresResidualFunction residual_function{};
    // Joint evaluation with the measurement tolerance and an optional weighted Jacobian.
    std::function<LeastSquaresEvaluation(const Eigen::VectorXd&, double, Eigen::MatrixXd*)>
        objective{};

    [[nodiscard]] LeastSquaresEvaluation evaluate(const Eigen::VectorXd& x, double tolerance,
                                                  Eigen::MatrixXd* jacobian = nullptr) const;

    void validate(const Eigen::VectorXd& initial) const;
};

struct LeastSquaresSolveRequest {
    double gatol;
    double grtol;
    double gttol;
    int maxiter;
    int maxfev;
    double residual_tolerance = 0.0; // Stop when every residual is within this bound; 0 disables.

    void validate() const;
};

enum class LeastSquaresStatus {
    failed,
    converged,
    within_errors,
    limit_reached,
};

[[nodiscard]] constexpr bool is_least_squares_converged(LeastSquaresStatus status) noexcept {
    return status == LeastSquaresStatus::converged || status == LeastSquaresStatus::within_errors;
}

struct [[nodiscard]] LeastSquaresSolveResult {
    LeastSquaresStatus status;
    Eigen::VectorXd parameters;
    Eigen::VectorXd residuals;
    double objective; // Half the squared norm of the residual vector.
    int iterations;
    int function_evaluations;

    [[nodiscard]] constexpr bool converged() const noexcept {
        return is_least_squares_converged(status);
    }
};

// Iteration, evaluation, parameters, residuals, and whether this becomes the result.
using LeastSquaresObserver =
    std::function<void(int, int, const Eigen::VectorXd&, const Eigen::VectorXd&, bool)>;
