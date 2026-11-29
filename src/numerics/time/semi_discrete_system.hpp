#pragma once

#include "numerics/algebra/matrix.hpp"

#include <Eigen/Core>

class SemiDiscreteSystem {
public:
    virtual ~SemiDiscreteSystem() = default;

    virtual void assemble_residual(const Eigen::VectorXd& u, const Eigen::VectorXd& du_dt,
                                   Eigen::VectorXd& r) const = 0;

    // d(du_dt)/du = alpha * I.
    virtual void assemble_matrix(const Eigen::VectorXd& u, double alpha, Matrix& A) const = 0;
};
