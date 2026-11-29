#pragma once

#include <Eigen/Core>
#include <vector>

class BasinHeatParameterSpace {
public:
    BasinHeatParameterSpace(std::vector<double> ages_ma, Eigen::VectorXd flux);
    [[nodiscard]] const std::vector<double>& ages_ma() const noexcept {
        return ages_ma_;
    }
    [[nodiscard]] const Eigen::VectorXd& values() const noexcept {
        return flux_;
    }
    void set_values(Eigen::VectorXd flux);
    [[nodiscard]] double at(double age_ma) const;
    // Evaluate at the supplied eta and return their flux derivatives in dq_deta.
    [[nodiscard]] double at(double age_ma, const Eigen::VectorXd& eta,
                            Eigen::VectorXd& dq_deta) const;

    [[nodiscard]] Eigen::VectorXd to_normalized(const Eigen::VectorXd& parameters) const;
    [[nodiscard]] Eigen::VectorXd to_physical(const Eigen::VectorXd& eta,
                                              Eigen::MatrixXd* jacobian = nullptr) const;
    [[nodiscard]] Eigen::Index gradient_penalty_size(double regularization) const;
    void append_gradient_penalty(double regularization, const Eigen::VectorXd& eta,
                                 Eigen::VectorXd& residuals, Eigen::MatrixXd* jacobian) const;
    [[nodiscard]] Eigen::VectorXd normalized_lower_bounds() const;
    [[nodiscard]] Eigen::VectorXd normalized_upper_bounds() const;

private:
    std::vector<double> ages_ma_; // Oldest to youngest.
    Eigen::VectorXd flux_;        // W/m².
};
