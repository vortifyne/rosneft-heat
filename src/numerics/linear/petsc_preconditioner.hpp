#pragma once

#include "numerics/linear/linear_solver.hpp"

#include <memory>

class PetscPreconditioner {
public:
    PetscPreconditioner(PreconditionerType type, int levels);
    ~PetscPreconditioner();

    void setup(const CsrMatrix& A);
    void apply(Eigen::Ref<const Eigen::VectorXd> v, Eigen::Ref<Eigen::VectorXd> z);

private:
    PreconditionerType type_;
    int levels_;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
