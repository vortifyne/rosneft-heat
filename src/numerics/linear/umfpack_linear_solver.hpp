#pragma once

#include "numerics/linear/linear_solver.hpp"

class UmfpackLinearSolver final : public LinearSolver {
public:
    UmfpackLinearSolver() noexcept : LinearSolver(LinearSolverType::direct) {}

    Matrix make_matrix() const override {
        return CscMatrix{};
    }

    // Factor A once and replace each right-hand side with its solution.
    [[nodiscard]] static Eigen::MatrixXd solve_columns(const CscMatrix& A, Eigen::MatrixXd rhs,
                                                       LinearTimings* timings = nullptr);

    LinearSolveResult solve(const Matrix& A, const Eigen::VectorXd& b, Eigen::VectorXd& x,
                            const LinearSolveRequest& request) override;
};
