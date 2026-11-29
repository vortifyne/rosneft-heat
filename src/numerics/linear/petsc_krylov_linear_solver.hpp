#pragma once

#include "numerics/linear/linear_solver.hpp"

#include <memory>

// Sequential Krylov solver. Requires an active PETSc session owned by the application.
class PetscKrylovLinearSolver final : public LinearSolver {
public:
    explicit PetscKrylovLinearSolver(LinearMethod method = LinearMethod::gmres,
                                     PreconditionerType preconditioner = PreconditionerType::ilu2);
    ~PetscKrylovLinearSolver() override;

    void set_preconditioner_reuse(bool reuse) noexcept override;
    void reset() noexcept override;


    // r_norm is the PETSc preconditioned residual norm.
    LinearSolveResult solve(const Matrix& A, const Eigen::VectorXd& b, Eigen::VectorXd& x,
                            const LinearSolveRequest& request) override;

private:
    LinearMethod method_;
    PreconditionerType preconditioner_;
    bool reuse_preconditioner_ = false;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
