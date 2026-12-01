#pragma once

#include "basin/forward/basin_well_sample.hpp"
#include "numerics/optimization/bounded_least_squares_problem.hpp"

#include <filesystem>
#include <span>
#include <string>
#include <vector>

struct BasinObservation {
    BasinObservable kind;
    std::string well;
    double x;
    double z;
    double value; // Temperature [K] or Ro [%].
    double error; // Absolute error bound, in the same units.
};

class BasinObservationData {
public:
    explicit BasinObservationData(std::vector<BasinObservation> points);
    static BasinObservationData read(const std::filesystem::path& path,
                                     double temperature_error_percent, double vitrinite_error_percent);

    [[nodiscard]] Eigen::Index size() const noexcept;
    [[nodiscard]] std::span<const BasinObservation> points() const noexcept;

    [[nodiscard]] LeastSquaresEvaluation evaluate_predictions(Eigen::VectorXd predictions,
                                                              double tolerance,
                                                              Eigen::MatrixXd* jacobian) const;
    [[nodiscard]] Eigen::VectorXd residuals_in_error_units(Eigen::VectorXd weighted) const;

private:
    [[nodiscard]] double group_scale(BasinObservable kind) const noexcept;
    std::vector<BasinObservation> points_;
    Eigen::VectorXd weights_;
    double temperature_scale_;
    double reflectance_scale_;
};
