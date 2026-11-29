#pragma once

#include "numerics/algebra/matrix.hpp"
#include "numerics/nonlinear/nonlinear_method.hpp"

class NonlinearSystem {
public:
    virtual ~NonlinearSystem() = default;

    virtual bool has_fixed_matrix_pattern() const noexcept {
        return false;
    }

    virtual void assemble_residual(const Eigen::VectorXd& x, Eigen::VectorXd& r) const = 0;

    void assemble_matrix(NonlinearMethod method, const Eigen::VectorXd& x, Matrix& A) const {
        switch (method) {
        case NonlinearMethod::picard:
            assemble_picard_matrix(x, A);
            break;

        case NonlinearMethod::newton:
            assemble_newton_matrix(x, A);
            break;
        }
    }

private:
    virtual void assemble_picard_matrix(const Eigen::VectorXd& x, Matrix& A) const = 0;

    virtual void assemble_newton_matrix(const Eigen::VectorXd& x, Matrix& A) const = 0;
};
