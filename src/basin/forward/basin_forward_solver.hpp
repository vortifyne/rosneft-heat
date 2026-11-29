#pragma once

#include "basin/forward/basin_forward_settings.hpp"
#include "basin/forward/basin_statistics.hpp"
#include "basin/forward/basin_well_sample.hpp"
#include "basin/inverse/basin_heat_parameter_space.hpp"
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

    void set_parameters(BasinHeatParameterSpace space);
    void set_parameters(Eigen::VectorXd parameters);
    [[nodiscard]] const BasinHeatParameterSpace& parameter_space() const noexcept {
        return parameter_space_;
    }
    void set_intermediate_snapshots(bool enabled) noexcept;
    [[nodiscard]] std::span<const BasinConfig> configs() const noexcept;
    [[nodiscard]] const ColGrid& final_grid() const noexcept;
    void final_temperature_nodes(std::span<const double> T, std::span<double> node_T) const;

    // Stationary fields on the initial configuration grid. Set flux parameters to request dT/deta.
    [[nodiscard]] Eigen::VectorXd
    solve_initial_temperature(Eigen::MatrixXd* jacobian = nullptr,
                              Eigen::MatrixXd* face_jacobian = nullptr) const;
    [[nodiscard]] const ColGrid& epoch_initial_grid(std::size_t epoch) const {
        return epochs_.at(epoch).initial_grid;
    }
    [[nodiscard]] BasinForwardResult solve(const BasinObserver& observe = {}) const;
    // Optional Jacobian of the sampled T and Ro with respect to normalized flux parameters.
    [[nodiscard]] Eigen::VectorXd solve_at_wells(std::span<const BasinWellSample> samples,
                                                 Eigen::MatrixXd* jacobian = nullptr,
                                                 const Eigen::VectorXd* eta = nullptr,
                                                 BasinIntervalStats* totals = nullptr) const;
    [[nodiscard]] BasinForwardResult solve(const std::filesystem::path& output_directory,
                                           const BasinObserver& observe = {}) const;

private:
    struct DdmFields {
        Eigen::VectorXd eta;
        Eigen::MatrixXd S, Z, face_S;
    };
    void final_temperature_nodes(std::span<const double> T, std::span<double> node_T,
                                 DdmFields* ddm) const;
    [[nodiscard]] Eigen::VectorXd solve_initial_temperature(Eigen::MatrixXd* jacobian,
                                                            Eigen::MatrixXd* face_jacobian,
                                                            double* sensitivity_s) const;
    [[nodiscard]] BasinForwardResult solve(const BasinObserver& observe, bool configuration_output,
                                           DdmFields* ddm = nullptr) const;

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
    BasinHeatParameterSpace parameter_space_;
    bool use_parameterized_flux_ = false;
};
