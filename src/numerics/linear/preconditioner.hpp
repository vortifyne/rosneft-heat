#pragma once

#include "numerics/algebra/matrix.hpp"

class Preconditioner {
public:
    virtual ~Preconditioner() = default;

    virtual void setup(const CsrMatrix& A) = 0;
    virtual void apply(const CsrMatrix& A, Eigen::Ref<const Eigen::VectorXd> v,
                       Eigen::Ref<Eigen::VectorXd> z) = 0;
};
