#pragma once

#include "numerics/linear/linear_solver.hpp"
#include "numerics/nonlinear/nonlinear_solver.hpp"

struct BasinForwardSettings {
    double dx = 200.0;      // Horizontal step [m].
    double dz = 50.0;       // Vertical step [m].
    double dz_min = 0.01;   // Minimum cell height [m].
    double dt_ma = 1.0;     // Time step [Ma].
    double rdp_tol = 0.0;
    bool intermediate_snapshots = true;
    bool reset_final_maturity = false; // Discard the final new layer's reaction history.
    LinearSolverOptions linear_solver{.method = LinearMethod::fgmres, .ilu_level = 2};
    NonlinearSolveRequest nonlinear{.maxiter = 20};
    LinearSolveRequest linear{.maxiter = 100};
};
