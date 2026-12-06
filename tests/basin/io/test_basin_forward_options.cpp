#include "basin/io/basin_forward_options.hpp"

#include <gtest/gtest.h>
#include <sstream>
#include <stdexcept>
#include <string>

TEST(BasinForwardOptions, KeepsIndependentChoicesAndSerializesToleranceGroups) {
    BasinForwardSettings settings;
    EXPECT_EQ(settings.linear_solver.method, LinearMethod::fgmres);
    EXPECT_DOUBLE_EQ(settings.rdp_tol, 0.0);
    EXPECT_EQ(settings.linear.restart, 60);
    EXPECT_EQ(settings.linear_solver.ilu_level, 2);
    EXPECT_EQ(settings.linear_solver.preconditioner, PreconditionerType::ilu);
    EXPECT_EQ(settings.linear.maxiter, 100);
    EXPECT_EQ(settings.nonlinear.maxiter, 20);
    set_basin_forward_option(settings, "--fgmres-restart", "35");
    set_basin_forward_option(settings, "--ilu-level", "0");
    set_basin_forward_option(settings, "--pc", "gamg");
    set_basin_forward_option(settings, "--linear-rtol", "1e-9");
    set_basin_forward_option(settings, "--linear-atol", "1e-14");
    set_basin_forward_option(settings, "--linear-maxiter", "42");
    set_basin_forward_option(settings, "--nonlinear-rtol", "1e-7");
    set_basin_forward_option(settings, "--nonlinear-atol", "1e-10");
    set_basin_forward_option(settings, "--nonlinear-maxiter", "30");
    EXPECT_EQ(settings.linear.restart, 35);
    EXPECT_EQ(settings.linear_solver.ilu_level, 0);
    EXPECT_EQ(settings.linear_solver.preconditioner, PreconditionerType::gamg);
    EXPECT_EQ(settings.linear.maxiter, 42);
    EXPECT_DOUBLE_EQ(settings.linear.rtol, 1e-9);
    EXPECT_DOUBLE_EQ(settings.linear.atol, 1e-14);
    EXPECT_EQ(settings.nonlinear.maxiter, 30);
    EXPECT_DOUBLE_EQ(settings.nonlinear.rtol, 1e-7);
    EXPECT_DOUBLE_EQ(settings.nonlinear.atol, 1e-10);
    std::ostringstream description;
    write_basin_forward_settings(description, settings);
    EXPECT_NE(description.str().find("fgmres_restart=35\nilu_level=0\n"), std::string::npos);
    EXPECT_NE(description.str().find("pc=gamg\n"), std::string::npos);
    EXPECT_THROW(set_basin_forward_option(settings, "--pc", "unknown"), std::invalid_argument);
    EXPECT_THROW(set_basin_forward_option(settings, "--fgmres-restart", "0"),
                 std::invalid_argument);
    EXPECT_THROW(set_basin_forward_option(settings, "--ilu-level", "-1"), std::invalid_argument);
    EXPECT_THROW(set_basin_forward_option(settings, "--linear-method", "lu"),
                 std::invalid_argument);
    EXPECT_THROW(set_basin_forward_option(settings, "--linear-maxiter", "42junk"),
                 std::invalid_argument);
    EXPECT_THROW(set_basin_forward_option(settings, "--nonlinear-atol", "nan"),
                 std::invalid_argument);
}
