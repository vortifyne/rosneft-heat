#pragma once

#include "numerics/algebra/matrix.hpp"
#include "numerics/timing.hpp"

struct LinearSolveRequest {
    double rtol = 1.0e-8;
    double atol = 1.0e-50;
    int maxiter = 1000;
    int restart = 60; // FGMRES.
    bool update_preconditioner = true; // FGMRES can reuse factors from a preceding solve.
};

enum class LinearSolveStatus {
    converged,
    maxiter,
    invalid_input,
    factorization_failed,
    solve_failed,
    nonfinite_solution,
};

struct [[nodiscard]] LinearSolveResult {
    LinearSolveStatus status;
    int iterations;
    // Norm of the residual in the original system.
    double r_norm;
    LinearTimings timings{};
};

enum class LinearSolverType {
    direct,
    iterative,
};

enum class LinearMethod {
    lu,
    tdma,
    fgmres
};
struct LinearSolverOptions {
    LinearMethod method = LinearMethod::lu;
    int ilu_level = 0;

    bool operator==(const LinearSolverOptions&) const = default;
};

class LinearSolver {
public:
    virtual ~LinearSolver() = default;

    LinearSolverType type() const noexcept {
        return type_;
    }

    virtual Matrix make_matrix() const {
        return CsrMatrix{};
    }

    virtual LinearSolveResult solve(const Matrix& A, const Eigen::VectorXd& b, Eigen::VectorXd& x,
                                    const LinearSolveRequest& request) = 0;

protected:
    explicit LinearSolver(LinearSolverType type) noexcept : type_(type) {}

private:
    LinearSolverType type_;
};
