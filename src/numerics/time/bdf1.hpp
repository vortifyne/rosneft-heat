#pragma once

#include "numerics/nonlinear/nonlinear_solver.hpp"
#include "numerics/time/semi_discrete_system.hpp"

// On success, T is replaced with the temperature at the end of the step.
[[nodiscard]] NonlinearSolveResult advance_bdf1(const SemiDiscreteSystem& system, double dt,
                                                Eigen::VectorXd& T, NonlinearSolver& solver,
                                                const NonlinearSolveRequest& nonlinear,
                                                const LinearSolveRequest& linear);
