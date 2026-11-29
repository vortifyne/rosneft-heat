#include "basin/inverse/basin_heat_parameter_space.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>

namespace {
constexpr double kMinimumFlux = 0.05; // W/m².
constexpr double kMaximumFlux = 0.10;
void validate_flux(const Eigen::VectorXd& flux, std::size_t count) {
    if (static_cast<std::size_t>(flux.size()) != count || !flux.allFinite())
        throw std::invalid_argument("Expected one finite basal flux per knot");
    double previous = kMaximumFlux;
    for (Eigen::Index i = 0; i < flux.size(); ++i) {
        if (flux[i] < kMinimumFlux || flux[i] > previous)
            throw std::invalid_argument("Basal flux must be nonincreasing within [50, 100] mW/m2");
        previous = flux[i];
    }
}

Eigen::VectorXd prefix_products(const Eigen::VectorXd& eta, Eigen::Index count) {
    if (eta.size() != count || !eta.allFinite() || (eta.array() < 0.0).any() ||
        (eta.array() > 1.0).any())
        throw std::invalid_argument("Normalized basal flux parameters must lie in [0, 1]");
    Eigen::VectorXd prefix(count);
    double product = 1.0;
    for (Eigen::Index i = 0; i < count; ++i) {
        product *= eta[i];
        prefix[i] = product;
    }
    return prefix;
}

double knot_flux(double product) {
    return kMinimumFlux + (kMaximumFlux - kMinimumFlux) * product;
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

BasinHeatParameterSpace::BasinHeatParameterSpace(std::vector<double> ages_ma, Eigen::VectorXd flux)
    : ages_ma_(std::move(ages_ma)) {
    if (ages_ma_.size() < 2)
        throw std::invalid_argument("Expected at least two basal flux knots");
    for (std::size_t i = 0; i < ages_ma_.size(); ++i)
        if (!std::isfinite(ages_ma_[i]) || (i > 0 && ages_ma_[i] >= ages_ma_[i - 1]))
            throw std::invalid_argument("Basal flux ages must be finite and strictly decreasing");
    set_values(std::move(flux));
}

void BasinHeatParameterSpace::set_values(Eigen::VectorXd flux) {
    validate_flux(flux, ages_ma_.size());
    flux_ = std::move(flux);
}

double BasinHeatParameterSpace::at(double age_ma) const {
    const auto [i, theta] = flux_interval(ages_ma_, age_ma);
    return std::lerp(flux_[i], flux_[i + 1], theta);
}

double BasinHeatParameterSpace::at(double age_ma, const Eigen::VectorXd& eta,
                                   Eigen::VectorXd& dq_deta) const {
    const auto [i, theta] = flux_interval(ages_ma_, age_ma);
    const Eigen::VectorXd prefix = prefix_products(eta, flux_.size());
    Eigen::VectorXd gradient(eta.size());
    gradient.setZero();
    constexpr double range = kMaximumFlux - kMinimumFlux;
    gradient[i + 1] = range * theta * prefix[i];
    // Exclude eta[j] by multiplying the factors on either side, including at eta[j] = 0.
    double suffix = std::lerp(1.0, eta[i + 1], theta);
    for (auto j = i; j >= 0; --j) {
        gradient[j] = range * (j == 0 ? 1.0 : prefix[j - 1]) * suffix;
        suffix *= eta[j];
    }
    dq_deta = std::move(gradient);
    return std::lerp(knot_flux(prefix[i]), knot_flux(prefix[i + 1]), theta);
}

Eigen::VectorXd BasinHeatParameterSpace::to_normalized(const Eigen::VectorXd& parameters) const {
    validate_flux(parameters, ages_ma_.size());
    Eigen::VectorXd eta(flux_.size());
    double previous = kMaximumFlux;
    for (Eigen::Index i = 0; i < flux_.size(); ++i) {
        eta[i] = previous == kMinimumFlux
                     ? 1.0
                     : (parameters[i] - kMinimumFlux) / (previous - kMinimumFlux);
        previous = parameters[i];
    }
    return eta;
}

Eigen::VectorXd BasinHeatParameterSpace::to_physical(const Eigen::VectorXd& eta,
                                                     Eigen::MatrixXd* jacobian) const {
    Eigen::VectorXd flux = prefix_products(eta, flux_.size());
    if (jacobian) {
        jacobian->setZero(eta.size(), eta.size());
        for (Eigen::Index i = 0; i < eta.size(); ++i) {
            if (i > 0)
                jacobian->row(i) = eta[i] * jacobian->row(i - 1);
            (*jacobian)(i, i) = (kMaximumFlux - kMinimumFlux) * (i == 0 ? 1.0 : flux[i - 1]);
        }
    }
    for (Eigen::Index i = 0; i < flux.size(); ++i)
        flux[i] = knot_flux(flux[i]);
    return flux;
}

Eigen::Index BasinHeatParameterSpace::gradient_penalty_size(double regularization) const {
    if (!std::isfinite(regularization) || regularization < 0.0)
        throw std::invalid_argument("Flux gradient regularization must be finite and non-negative");
    return regularization == 0.0 ? 0 : flux_.size() - 1;
}

void BasinHeatParameterSpace::append_gradient_penalty(double regularization,
                                                      const Eigen::VectorXd& eta,
                                                      Eigen::VectorXd& residuals,
                                                      Eigen::MatrixXd* jacobian) const {
    const auto intervals = gradient_penalty_size(regularization);
    if (intervals == 0)
        return;
    Eigen::MatrixXd dq;
    const Eigen::VectorXd q = to_physical(eta, jacobian ? &dq : nullptr);
    const auto offset = residuals.size();
    residuals.conservativeResize(offset + intervals);
    if (jacobian)
        jacobian->conservativeResize(offset + intervals, Eigen::NoChange);
    const double span = ages_ma_.front() - ages_ma_.back();
    const double normalization = std::sqrt(regularization) / (kMaximumFlux - kMinimumFlux);
    for (Eigen::Index i = 0; i < intervals; ++i) {
        const double dt = ages_ma_[i] - ages_ma_[i + 1];
        const double scale = normalization * std::sqrt(span / dt);
        residuals[offset + i] = scale * (q[i + 1] - q[i]);
        if (jacobian)
            jacobian->row(offset + i) = scale * (dq.row(i + 1) - dq.row(i));
    }
}

Eigen::VectorXd BasinHeatParameterSpace::normalized_lower_bounds() const {
    Eigen::VectorXd bounds(flux_.size());
    bounds.setZero();
    return bounds;
}

Eigen::VectorXd BasinHeatParameterSpace::normalized_upper_bounds() const {
    Eigen::VectorXd bounds(flux_.size());
    bounds.setConstant(1.0);
    return bounds;
}
