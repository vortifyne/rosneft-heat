#pragma once

#include "basin/forward/basin_forward_settings.hpp"
#include "basin/forward/basin_statistics.hpp"
#include "basin/forward/basin_well_sample.hpp"
#include "basin/inverse/basin_parameter_space.hpp"
#include "basin/io/basin_input.hpp"
#include "basin/mesh/col_epoch_grid.hpp"
#include "basin/mesh/col_field_transfer.hpp"

#include <Eigen/Core>
#include <array>
#include <filesystem>
#include <functional>
#include <vector>

struct BasinSnapshot;

struct BasinForwardResult {
    int timesteps = 0;
    int nonlinear_iterations = 0;
    int linear_iterations = 0;
    BasinTimings timings;
    std::vector<BasinIntervalStats> epochs;
    std::vector<BasinIntervalStats> steps;
};

using BasinObserver = std::function<void(const BasinSnapshot&)>;

class BasinForwardSolver {
public:
    BasinForwardSolver(BasinInput input, BasinForwardSettings settings = {});

    void set_parameters(BasinParameterSpace space);
    void set_parameters(Eigen::VectorXd parameters);
    [[nodiscard]] const BasinParameterSpace& parameter_space() const noexcept {
        return parameter_space_;
    }
    void set_intermediate_snapshots(bool enabled) noexcept;
    [[nodiscard]] std::span<const BasinConfig> configs() const noexcept;
    [[nodiscard]] const ColGrid& final_grid() const noexcept;
    [[nodiscard]] BasinForwardResult solve(const BasinObserver& observe = {}) const;
    // Optional Jacobian of the sampled T and Ro with respect to normalized flux parameters.
    [[nodiscard]] Eigen::VectorXd solve_at_wells(std::span<const BasinWellSample> samples,
                                                 Eigen::MatrixXd* jacobian = nullptr,
                                                 BasinIntervalStats* totals = nullptr,
                                                 const std::filesystem::path& output = {}) const;
    [[nodiscard]] BasinForwardResult solve(const std::filesystem::path& output_directory,
                                           const BasinObserver& observe = {}) const;

private:
    struct DdmFields {
        Eigen::MatrixXd S, Z, face_S;
    };
    void final_temperature_nodes(std::span<const double> T, std::span<double> node_T,
                                 DdmFields* ddm) const;
    [[nodiscard]] Eigen::VectorXd solve_initial_state(std::span<double> I, DdmFields* ddm,
                                                      BasinTimings& timings) const;
    [[nodiscard]] BasinForwardResult solve(const BasinObserver& observe, bool configuration_output,
                                           DdmFields* ddm = nullptr) const;
    [[nodiscard]] BasinForwardResult solve(const std::filesystem::path& output,
                                           const BasinObserver& observe, DdmFields* ddm) const;

    struct EpochData {
        ColEpochGrid mesh;
        ColGrid initial_grid;
        std::vector<int> lithotypes;
        std::vector<std::array<double, 2>> phi0;
        std::vector<std::array<double, 2>> phi1;
        std::vector<double> deposition_times;
        ColTransferOperator transfer_T, transfer_I;

        void update_porosity(const ColGrid& grid, double theta, std::span<double> phi) const;
        std::vector<const LithotypeProperties*> materials(const BasinInput& input) const;
    };

    BasinInput input_;
    BasinForwardSettings settings_;
    EasyRoModel easy_ro_;
    std::vector<EpochData> epochs_;
    ColGrid final_grid_;
    ColGrid initial_grid_;
    ColTransferOperator initial_transfer_;
    ColTransferOperator initial_maturity_transfer_;
    std::vector<double> initial_deposition_times_;
    BasinParameterSpace parameter_space_;
    bool use_parameterized_flux_ = false;
};
