#pragma once

#include "numerics/linear/linear_solver.hpp"
#include "numerics/linear/petsc_preconditioner.hpp"

class FGMRES final : public LinearSolver {
public:
    FGMRES(PreconditionerType type, int ilu_level) : pc_(type, ilu_level) {}

    LinearSolveResult solve(const Matrix& A, const Eigen::VectorXd& b, Eigen::VectorXd& x,
                            const LinearSolveRequest& request) override;

private:
    PetscPreconditioner pc_;
};
