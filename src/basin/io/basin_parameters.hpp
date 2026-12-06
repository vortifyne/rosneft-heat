#pragma once

#include "basin/inverse/basin_parameter_space.hpp"

#include <filesystem>

inline constexpr double kMilliwattsPerWatt = 1000.0;

[[nodiscard]] BasinParameterSpace read_basin_parameters(
    const std::filesystem::path& path, double qmin = BasinParameterSpace::default_qmin,
    double qmax = BasinParameterSpace::default_qmax);
void write_basin_parameters(const std::filesystem::path& path,
                            const BasinParameterSpace& space);
