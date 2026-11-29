#pragma once

#include <filesystem>
#include <iosfwd>

struct BasinForwardResult;
struct BasinInverseTimings;

void write_basin_statistics(std::ostream& output, const BasinForwardResult& result,
                            double program_s, double initialization_s, double input_s,
                            double setup_s = 0.0);

void write_basin_inverse_statistics(std::ostream& output, const BasinInverseTimings& timings);

void write_basin_intervals(const std::filesystem::path& directory,
                           const BasinForwardResult& result);
