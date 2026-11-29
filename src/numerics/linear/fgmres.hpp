#pragma once

#include "numerics/linear/linear_solver.hpp"
#include "numerics/linear/preconditioner.hpp"

#include <memory>
#include <utility>

class FGMRES final : public LinearSolver {
public:
    explicit FGMRES(std::unique_ptr<Preconditioner> pc = nullptr) noexcept
        : LinearSolver(LinearSolverType::iterative), pc_(std::move(pc)) {}

    LinearSolveResult solve(const Matrix& A, const Eigen::VectorXd& b, Eigen::VectorXd& x,
                            const LinearSolveRequest& request) override;

private:
    std::unique_ptr<Preconditioner> pc_;
};
