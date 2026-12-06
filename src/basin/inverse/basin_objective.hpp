#pragma once

#include "basin/forward/basin_forward_solver.hpp"
#include "basin/inverse/basin_observation_data.hpp"
#include "numerics/optimization/bounded_least_squares_problem.hpp"

class BasinObjective {
public:
    BasinObjective(BasinForwardSolver forward, BasinObservationData observations);

    [[nodiscard]] const BasinParameterSpace& parameter_space() const noexcept;
    [[nodiscard]] const BasinObservationData& observations() const noexcept;
    [[nodiscard]] BasinForwardSolver& forward_solver() noexcept;
    [[nodiscard]] const std::array<BasinEvaluationStats, 2>& evaluation_statistics() const noexcept {
        return evaluations_;
    }
    void reset_statistics() noexcept { evaluations_ = {}; }
    [[nodiscard]] LeastSquaresEvaluation evaluate(const Eigen::VectorXd& p, double tolerance,
                                                  Eigen::MatrixXd* jacobian = nullptr,
                                                  double regularization = 0.0,
                                                  const std::filesystem::path& output = {});

private:
    BasinForwardSolver forward_;
    BasinObservationData observations_;
    std::vector<BasinWellSample> interpolation_;
    std::array<BasinEvaluationStats, 2> evaluations_{};
};
