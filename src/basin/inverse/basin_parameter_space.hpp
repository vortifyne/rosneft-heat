#pragma once

#include <Eigen/Core>
#include <vector>

class BasinParameterSpace {
public:
    static constexpr double default_qmin = 0.05; // W/m².
    static constexpr double default_qmax = 0.10;

    BasinParameterSpace(std::vector<double> ages_ma, Eigen::VectorXd flux,
                        double qmin = default_qmin, double qmax = default_qmax);
    [[nodiscard]] const std::vector<double>& ages_ma() const noexcept {
        return ages_ma_;
    }
    [[nodiscard]] const Eigen::VectorXd& values() const noexcept {
        return flux_;
    }
    void set_values(Eigen::VectorXd flux);
    [[nodiscard]] double at(double age_ma) const;
    [[nodiscard]] double at(double age_ma, Eigen::VectorXd& dq_dp) const;

    void validate_inverse_flux(const Eigen::VectorXd& flux) const;
    [[nodiscard]] Eigen::VectorXd to_normalized(const Eigen::VectorXd& parameters) const;
    [[nodiscard]] Eigen::VectorXd to_physical(const Eigen::VectorXd& p) const;
    [[nodiscard]] Eigen::Index laplacian_penalty_size(double regularization) const;
    void append_laplacian_penalty(double regularization, const Eigen::VectorXd& p,
                                   Eigen::VectorXd& residuals, Eigen::MatrixXd* jacobian) const;
    [[nodiscard]] Eigen::VectorXd normalized_lower_bounds() const;
    [[nodiscard]] Eigen::VectorXd normalized_upper_bounds() const;

private:
    std::vector<double> ages_ma_; // Oldest to youngest.
    Eigen::VectorXd flux_;        // W/m².
    double qmin_, qmax_;          // W/m².
};
