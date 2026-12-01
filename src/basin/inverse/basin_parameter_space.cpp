#include "basin/inverse/basin_parameter_space.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>

namespace {
void validate_flux(const Eigen::VectorXd& flux, std::size_t count) {
    if (static_cast<std::size_t>(flux.size()) != count || !flux.allFinite())
        throw std::invalid_argument("Expected one finite basal flux per knot");
}

std::pair<Eigen::Index, double> flux_interval(const std::vector<double>& ages, double age) {
    if (!(age >= ages.back() && age <= ages.front()))
        throw std::out_of_range("Age outside the basal flux history");
    const auto younger = std::lower_bound(ages.begin() + 1, ages.end(), age, std::greater<>{});
    const auto older = younger - ages.begin() - 1;
    const double fraction = age == *younger ? 1.0 : (ages[older] - age) / (ages[older] - *younger);
    return {older, fraction};
}
} // namespace

BasinParameterSpace::BasinParameterSpace(std::vector<double> ages_ma, Eigen::VectorXd flux,
                                         double qmin, double qmax)
    : ages_ma_(std::move(ages_ma)), qmin_(qmin), qmax_(qmax) {
    if (!(qmin_ < qmax_) || !std::isfinite(qmax_ - qmin_))
        throw std::invalid_argument("Expected finite basal flux bounds with flux-min < flux-max");
    if (ages_ma_.size() < 2)
        throw std::invalid_argument("Expected at least two basal flux knots");
    for (std::size_t i = 0; i < ages_ma_.size(); ++i)
        if (!std::isfinite(ages_ma_[i]) || (i > 0 && ages_ma_[i] >= ages_ma_[i - 1]))
            throw std::invalid_argument("Basal flux ages must be finite and strictly decreasing");
    set_values(std::move(flux));
}

void BasinParameterSpace::set_values(Eigen::VectorXd flux) {
    validate_flux(flux, ages_ma_.size());
    flux_ = std::move(flux);
}

double BasinParameterSpace::at(double age_ma) const {
    const auto [i, theta] = flux_interval(ages_ma_, age_ma);
    return std::lerp(flux_[i], flux_[i + 1], theta);
}

double BasinParameterSpace::at(double age_ma, Eigen::VectorXd& dq_dp) const {
    const auto [i, theta] = flux_interval(ages_ma_, age_ma);
    const double range = qmax_ - qmin_;
    dq_dp.setZero(flux_.size());
    dq_dp[i] = range * (1.0 - theta);
    dq_dp[i + 1] = range * theta;
    return std::lerp(flux_[i], flux_[i + 1], theta);
}

void BasinParameterSpace::validate_inverse_flux(const Eigen::VectorXd& flux) const {
    validate_flux(flux, ages_ma_.size());
    if (!std::is_sorted(flux.data(), flux.data() + flux.size(), std::greater<>{}))
        throw std::invalid_argument("Basal flux must be nonincreasing");
    if (flux[0] > qmax_ || flux[flux.size() - 1] < qmin_)
        throw std::invalid_argument("Basal flux must lie within [flux-min, flux-max]");
}

Eigen::VectorXd BasinParameterSpace::to_normalized(const Eigen::VectorXd& parameters) const {
    validate_inverse_flux(parameters);
    return (parameters.array() - qmin_) / (qmax_ - qmin_);
}

Eigen::VectorXd BasinParameterSpace::to_physical(const Eigen::VectorXd& p) const {
    if (!p.allFinite() || (p.array() < 0.0).any() || (p.array() > 1.0).any())
        throw std::invalid_argument("Normalized basal flux must lie within [0, 1]");
    Eigen::VectorXd flux = p.unaryExpr([this](double value) { return std::lerp(qmin_, qmax_, value); });
    validate_inverse_flux(flux);
    return flux;
}

Eigen::Index BasinParameterSpace::laplacian_penalty_size(double regularization) const {
    if (!std::isfinite(regularization) || regularization < 0.0)
        throw std::invalid_argument("Flux Laplacian regularization must be finite and non-negative");
    return regularization == 0.0 ? 0 : flux_.size() - 2;
}

void BasinParameterSpace::append_laplacian_penalty(double regularization, const Eigen::VectorXd& p,
                                                   Eigen::VectorXd& residuals,
                                                   Eigen::MatrixXd* jacobian) const {
    const auto count = laplacian_penalty_size(regularization);
    if (count == 0)
        return;
    const auto offset = residuals.size();
    residuals.conservativeResize(offset + count);
    if (jacobian) {
        jacobian->conservativeResize(offset + count, Eigen::NoChange);
        jacobian->bottomRows(count).setZero();
    }
    const double duration = ages_ma_.front() - ages_ma_.back();
    for (Eigen::Index i = 1; i <= count; ++i) {
        const double left = (ages_ma_[i - 1] - ages_ma_[i]) / duration;
        const double right = (ages_ma_[i] - ages_ma_[i + 1]) / duration;
        const double scale = std::sqrt(regularization) / std::sqrt(0.5 * (left + right));
        const auto row = offset + i - 1;
        residuals[row] = scale * ((p[i + 1] - p[i]) / right - (p[i] - p[i - 1]) / left);
        if (jacobian)
            jacobian->block<1, 3>(row, i - 1) << scale / left, -scale * (1.0 / left + 1.0 / right),
                scale / right;
    }
}

Eigen::VectorXd BasinParameterSpace::normalized_lower_bounds() const {
    Eigen::VectorXd bounds(flux_.size());
    bounds.setZero();
    return bounds;
}

Eigen::VectorXd BasinParameterSpace::normalized_upper_bounds() const {
    Eigen::VectorXd bounds(flux_.size());
    bounds.setConstant(1.0);
    return bounds;
}
