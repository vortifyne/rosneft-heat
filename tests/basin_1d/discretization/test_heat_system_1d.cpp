#include "basin_1d/discretization/heat_system_1d.hpp"
#include "numerics/linear/tdma_linear_solver.hpp"
#include "numerics/time/bdf1.hpp"

#include <array>
#include <gtest/gtest.h>

TEST(HeatSystem1D, SolvesSteadyAndBdf1BalancesOnUnequalIntervals) {
    constexpr double k = 1.84;
    constexpr double k20 = 1.882 / 1.0227; // Gives constant conductivity k at any temperature.
    constexpr double surface = 290.;
    const LithotypeProperties solid{1, 1., k20, 1., 0.};
    const std::array faces{0., 1., 3.};
    const std::array phi{1., 1.};
    const std::array materials{&solid, &solid};
    HeatSystem1D system(faces, phi, materials, {k20, 1., 1.}, surface, k);
    NonlinearSolver solver({.method = LinearMethod::tdma});

    const Eigen::VectorXd initial = Eigen::VectorXd::Constant(2, surface);
    Eigen::VectorXd steady = initial;
    ASSERT_TRUE(solver.solve(system, steady, {}, {}).converged());
    EXPECT_NEAR(steady[0], surface + 0.5, 1e-10);
    EXPECT_NEAR(steady[1], surface + 2., 1e-10);

    const double dt = 1. / k;
    Eigen::VectorXd T = initial;
    ASSERT_TRUE(advance_bdf1(system, dt, T, solver, {}, {}).converged());
    EXPECT_NEAR(T[0], surface + 1. / 14., 1e-10);
    EXPECT_NEAR(T[1], surface + 11. / 28., 1e-10);

    Matrix A = TridiagonalMatrix{};
    system.assemble_matrix(T, 1. / dt, A);
    const auto& bands = std::get<TridiagonalMatrix>(A);
    const auto inverse = TdmaLinearSolver::solve_columns(bands, Eigen::Matrix2d::Identity());
    for (int j = 0; j < 2; ++j)
        EXPECT_TRUE((bands * inverse.col(j)).isApprox(Eigen::Vector2d::Unit(j), 1e-12));
}
