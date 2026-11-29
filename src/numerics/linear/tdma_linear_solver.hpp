#pragma once

#include "numerics/linear/linear_solver.hpp"

class TdmaLinearSolver final : public LinearSolver {
public:
    TdmaLinearSolver() : LinearSolver(LinearSolverType::direct) {}
    Matrix make_matrix() const override {
        return TridiagonalMatrix{};
    }
    LinearSolveResult solve(const Matrix& A, const Eigen::VectorXd& b, Eigen::VectorXd& x,
                            const LinearSolveRequest&) override;
    static Eigen::MatrixXd solve_columns(const TridiagonalMatrix& A, Eigen::MatrixXd rhs);
};
