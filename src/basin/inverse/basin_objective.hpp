#pragma once

#include "basin/forward/basin_forward_solver.hpp"
#include "basin/inverse/basin_heat_observation_data.hpp"
#include "numerics/optimization/bounded_least_squares_problem.hpp"

class BasinObjective {
public:
    BasinObjective(BasinForwardSolver forward, BasinHeatObservationData observations);

    [[nodiscard]] const BasinHeatParameterSpace& parameter_space() const noexcept;
    [[nodiscard]] const BasinHeatObservationData& observations() const noexcept;
    [[nodiscard]] BasinForwardSolver& forward_solver() noexcept;
    [[nodiscard]] const std::array<BasinEvaluationStats, 2>& evaluation_statistics() const noexcept {
        return evaluations_;
    }
    void reset_statistics() noexcept { evaluations_ = {}; }
    [[nodiscard]] Eigen::VectorXd residuals_in_error_units(Eigen::VectorXd weighted) const;
    [[nodiscard]] LeastSquaresEvaluation evaluate(const Eigen::VectorXd& eta, double tolerance,
                                                  Eigen::MatrixXd* jacobian = nullptr,
                                                  double regularization = 0.0);

private:
    BasinForwardSolver forward_;
    BasinHeatObservationData observations_;
    std::vector<BasinWellSample> interpolation_;
    std::array<BasinEvaluationStats, 2> evaluations_{};
};
