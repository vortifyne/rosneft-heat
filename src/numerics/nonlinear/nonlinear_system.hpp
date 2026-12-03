#pragma once

#include "numerics/algebra/matrix.hpp"

class NonlinearSystem {
public:
    virtual ~NonlinearSystem() = default;

    virtual void assemble_residual(const Eigen::VectorXd& x, Eigen::VectorXd& r) const = 0;

    virtual void assemble_matrix(const Eigen::VectorXd& x, Matrix& A) const = 0;
};
