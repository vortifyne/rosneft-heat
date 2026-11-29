#pragma once

#include "numerics/algebra/matrix.hpp"
#include "numerics/timing.hpp"

struct LinearSolveRequest {
    double rtol = 1.0e-8;
    double atol = 1.0e-50;
    int maxiter = 1000;
    int restart = 60; // FGMRES.
    // The caller marks boundaries; the solver does not compare matrix patterns.
    bool new_pattern = true;
    bool new_solve = true;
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
    // Original residual for FGMRES and UMFPACK; preconditioned residual for PETSc.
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
    gmres,
    bicgstab,
    fgmres
};
enum class PreconditionerType {
    ilu,
    ilu2,
    gamg,
    boomeramg,
    none,
};

struct LinearSolverOptions {
    LinearMethod method = LinearMethod::lu;
    PreconditionerType preconditioner = PreconditionerType::ilu;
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

    // Affects iterative preconditioners; direct solvers ignore this setting.
    virtual void set_preconditioner_reuse(bool) noexcept {}

    // Discard cached numerical data without replacing the solver or its settings.
    virtual void reset() noexcept {}

    virtual LinearSolveResult solve(const Matrix& A, const Eigen::VectorXd& b, Eigen::VectorXd& x,
                                    const LinearSolveRequest& request) = 0;

protected:
    explicit LinearSolver(LinearSolverType type) noexcept : type_(type) {}

private:
    LinearSolverType type_;
};
