#include "basin/inverse/basin_observation_data.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

BasinObservationData::BasinObservationData(std::vector<BasinObservation> points)
    : points_(std::move(points)) {
    if (points_.empty())
        throw std::invalid_argument("At least one observation is required");
    std::size_t temperatures = 0;
    for (const auto& point : points_) {
        temperatures += point.kind == BasinObservable::temperature;
        if (!std::isfinite(point.x) || !std::isfinite(point.z) || !std::isfinite(point.value) ||
            !std::isfinite(point.error) || !(point.error > 0.0))
            throw std::invalid_argument(
                "Observation coordinates, values and positive errors must be finite");
    }
    temperature_scale_ = std::sqrt(static_cast<double>(temperatures));
    reflectance_scale_ = std::sqrt(static_cast<double>(points_.size() - temperatures));
    weights_.resize(size());
    for (Eigen::Index i = 0; i < size(); ++i) {
        const auto& point = points_[static_cast<std::size_t>(i)];
        weights_[i] = 1.0 / (point.error * group_scale(point.kind));
    }
}

BasinObservationData BasinObservationData::read(const std::filesystem::path& path,
                                                 double temperature_error_percent,
                                                 double vitrinite_error_percent) {
    std::ifstream input(path);
    std::string line;
    std::getline(input, line);
    if (!line.empty() && line.back() == '\r')
        line.pop_back();
    const bool legacy_error_column = line == "kind,well,x,z,value,error";
    if (!legacy_error_column && line != "kind,well,x,z,value")
        throw std::runtime_error("Cannot read observation header: " + path.string());
    const double temperature_error = temperature_error_percent / 100.0;
    const double vitrinite_error = vitrinite_error_percent / 100.0;
    std::vector<BasinObservation> points;
    while (std::getline(input, line)) {
        if (line.empty() || line == "\r")
            continue;
        std::istringstream row(line);
        std::string kind, well;
        std::getline(row, kind, ',');
        std::getline(row, well, ',');
        std::string values;
        std::getline(row, values);
        if (legacy_error_column) {
            const auto last_comma = values.rfind(',');
            if (last_comma != std::string::npos)
                values.resize(last_comma);
        }
        std::replace(values.begin(), values.end(), ',', ' ');
        std::istringstream numbers(values);
        BasinObservation point{.kind = BasinObservable::temperature,
                               .well = std::move(well),
                               .x = 0.0,
                               .z = 0.0,
                               .value = 0.0,
                               .error = 0.0};
        if (!(numbers >> point.x >> point.z >> point.value) || !(numbers >> std::ws).eof())
            throw std::runtime_error("Invalid observation row: " + line);
        if (kind == "reflectance")
            point.kind = BasinObservable::reflectance;
        else if (kind != "temperature")
            throw std::runtime_error("Unknown observable: " + kind);
        const bool temperature = point.kind == BasinObservable::temperature;
        point.error = std::abs(point.value) * (temperature ? temperature_error : vitrinite_error);
        if (temperature)
            point.value += 273.15;
        points.push_back(std::move(point));
    }
    return BasinObservationData(std::move(points));
}

Eigen::Index BasinObservationData::size() const noexcept {
    return static_cast<Eigen::Index>(points_.size());
}

std::span<const BasinObservation> BasinObservationData::points() const noexcept {
    return points_;
}

double BasinObservationData::group_scale(BasinObservable kind) const noexcept {
    return kind == BasinObservable::temperature ? temperature_scale_ : reflectance_scale_;
}

Eigen::VectorXd BasinObservationData::residuals_in_error_units(Eigen::VectorXd weighted) const {
    if (weighted.size() < size())
        throw std::invalid_argument("Missing observation residuals");
    weighted.conservativeResize(size());
    for (Eigen::Index i = 0; i < weighted.size(); ++i) {
        const auto& point = points()[static_cast<std::size_t>(i)];
        weighted[i] *= group_scale(point.kind);
    }
    return weighted;
}

LeastSquaresEvaluation
BasinObservationData::evaluate_predictions(Eigen::VectorXd residuals, double tolerance,
                                            Eigen::MatrixXd* jacobian) const {
    if (residuals.size() != size() || (jacobian && jacobian->rows() != residuals.size()))
        throw std::runtime_error("Unexpected basin observation or Jacobian dimensions");
    bool within_errors = tolerance > 0.0;
    for (Eigen::Index i = 0; i < residuals.size(); ++i) {
        const auto& point = points()[static_cast<std::size_t>(i)];
        const double residual = residuals[i] - point.value;
        within_errors = within_errors && std::abs(residual) <= tolerance * point.error;
        const double w = weights_[i];
        residuals[i] = w * residual;
        if (jacobian)
            jacobian->row(i) *= w;
    }
    return {std::move(residuals), within_errors};
}
