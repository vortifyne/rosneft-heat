#pragma once

#include "numerics/algebra/matrix.hpp"
#include "numerics/nonlinear/nonlinear_method.hpp"

#include <Eigen/Core>

class SemiDiscreteSystem {
public:
    virtual ~SemiDiscreteSystem() = default;

    virtual bool has_fixed_matrix_pattern() const noexcept {
        return false;
    }

    virtual void assemble_residual(double t, const Eigen::VectorXd& u, const Eigen::VectorXd& du_dt,
                                   Eigen::VectorXd& r) const = 0;

    // d(du_dt)/du = alpha * I.
    virtual void assemble_matrix(NonlinearMethod method, double t, const Eigen::VectorXd& u,
                                 const Eigen::VectorXd& du_dt, double alpha, Matrix& A) const = 0;
};
