#pragma once

#include "numerics/linear/linear_solver.hpp"
#include "numerics/nonlinear/nonlinear_system.hpp"
#include "numerics/timing.hpp"

#include <memory>
#include <optional>

struct NonlinearSolveRequest {
    double rtol = 1.0e-8;
    double atol = 1.0e-8;
    int maxiter = 200;
    bool reuse_preconditioner = false;
};

enum class NonlinearSolveStatus {
    converged_residual_absolute,
    converged_residual_relative,
    maxiter,
    linear_solve_failed,
    nonfinite_residual,
};

struct [[nodiscard]] NonlinearSolveResult {
    NonlinearSolveStatus status;
    int iterations;
    double r_norm;
    int linear_iterations = 0;
    std::optional<LinearSolveStatus> last_linear_status;
    SolverTimings timings;

    [[nodiscard]] constexpr bool converged() const noexcept {
        return status == NonlinearSolveStatus::converged_residual_absolute ||
               status == NonlinearSolveStatus::converged_residual_relative;
    }
};

class NonlinearSolver {
public:
    explicit NonlinearSolver(LinearSolverOptions options);

    NonlinearSolveResult solve(const NonlinearSystem& system, Eigen::VectorXd& x,
                               const NonlinearSolveRequest& request,
                               const LinearSolveRequest& linear_request);

private:
    std::unique_ptr<LinearSolver> linear_solver_;
};
