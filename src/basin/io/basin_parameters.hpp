#pragma once

#include "basin/inverse/basin_parameter_space.hpp"

#include <filesystem>

[[nodiscard]] BasinParameterSpace read_basin_parameters(const std::filesystem::path& path);
void write_basin_parameters(const std::filesystem::path& path,
                            const BasinParameterSpace& space);
