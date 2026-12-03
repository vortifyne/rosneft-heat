#pragma once

#include "basin/forward/basin_forward_settings.hpp"

#include <iosfwd>
#include <string_view>

[[nodiscard]] double parse_basin_number(std::string_view value);
[[nodiscard]] int parse_basin_integer(std::string_view value, int minimum);
void set_basin_forward_option(BasinForwardSettings& settings, std::string_view option,
                              std::string_view value);
void write_basin_forward_settings(std::ostream& output, const BasinForwardSettings& settings);
