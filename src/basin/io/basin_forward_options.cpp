#include "basin/io/basin_forward_options.hpp"

#include <cmath>
#include <iomanip>
#include <ostream>
#include <stdexcept>
#include <string>

double parse_basin_number(std::string_view value) {
    std::size_t consumed = 0;
    const double result = std::stod(std::string(value), &consumed);
    if (consumed != value.size() || !std::isfinite(result)) {
        throw std::invalid_argument("Expected a finite number: " + std::string(value));
    }
    return result;
}

int parse_basin_integer(std::string_view value, int minimum) {
    std::size_t consumed = 0;
    const int result = std::stoi(std::string(value), &consumed);
    if (consumed != value.size() || result < minimum) {
        throw std::invalid_argument("Expected an integer >= " + std::to_string(minimum));
    }
    return result;
}

void set_basin_forward_option(BasinForwardSettings& settings, std::string_view option,
                              std::string_view value) {
    if (option == "--dx")
        settings.dx = parse_basin_number(value);
    else if (option == "--dz")
        settings.dz = parse_basin_number(value);
    else if (option == "--dt-ma")
        settings.dt_ma = parse_basin_number(value);
    else if (option == "--rdp-tol")
        settings.rdp_tol = parse_basin_number(value);
    else if (option == "--min-cell-height")
        settings.dz_min = parse_basin_number(value);
    else if (option == "--snapshots") {
        if (value != "all" && value != "final")
            throw std::invalid_argument("Expected snapshots all or final");
        settings.intermediate_snapshots = value == "all";
    } else if (option == "--fgmres-restart")
        settings.linear.restart = parse_basin_integer(value, 1);
    else if (option == "--ilu-level")
        settings.linear_solver.ilu_level = parse_basin_integer(value, 0);
    else if (option == "--pc") {
        if (value != "ilu" && value != "gamg")
            throw std::invalid_argument("Expected --pc ilu or gamg");
        settings.linear_solver.preconditioner =
            value == "gamg" ? PreconditionerType::gamg : PreconditionerType::ilu;
    } else if (option == "--pc-reuse") {
        if (value != "none" && value != "step")
            throw std::invalid_argument("Expected --pc-reuse none or step");
        settings.nonlinear.reuse_preconditioner = value == "step";
    } else if (option == "--linear-rtol")
        settings.linear.rtol = parse_basin_number(value);
    else if (option == "--linear-atol")
        settings.linear.atol = parse_basin_number(value);
    else if (option == "--linear-maxiter")
        settings.linear.maxiter = parse_basin_integer(value, 1);
    else if (option == "--nonlinear-rtol")
        settings.nonlinear.rtol = parse_basin_number(value);
    else if (option == "--nonlinear-atol")
        settings.nonlinear.atol = parse_basin_number(value);
    else if (option == "--nonlinear-maxiter")
        settings.nonlinear.maxiter = parse_basin_integer(value, 1);
    else
        throw std::invalid_argument("Unknown option: " + std::string(option));
}

void write_basin_forward_settings(std::ostream& output, const BasinForwardSettings& settings) {
    output << std::setprecision(17) << "dx=" << settings.dx << '\n'
           << "dz=" << settings.dz << '\n'
           << "dt_ma=" << settings.dt_ma << '\n'
           << "snapshots=" << (settings.intermediate_snapshots ? "all" : "final") << '\n'
           << "rdp_tol=" << settings.rdp_tol << '\n'
           << "min_cell_height=" << settings.dz_min << '\n'
           << "fgmres_restart=" << settings.linear.restart << '\n'
           << "ilu_level=" << settings.linear_solver.ilu_level << '\n'
           << "pc=" << (settings.linear_solver.preconditioner == PreconditionerType::gamg
                              ? "gamg" : "ilu") << '\n'
           << "pc_reuse=" << (settings.nonlinear.reuse_preconditioner ? "step" : "none") << '\n'
           << "linear_rtol=" << settings.linear.rtol << '\n'
           << "linear_atol=" << settings.linear.atol << '\n'
           << "linear_maxiter=" << settings.linear.maxiter << '\n'
           << "nonlinear_rtol=" << settings.nonlinear.rtol << '\n'
           << "nonlinear_atol=" << settings.nonlinear.atol << '\n'
           << "nonlinear_maxiter=" << settings.nonlinear.maxiter << '\n';
}
