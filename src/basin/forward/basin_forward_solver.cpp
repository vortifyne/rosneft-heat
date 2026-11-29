#include "basin/forward/basin_forward_solver.hpp"

#include "basin/basin_snapshot.hpp"
#include "basin/discretization/col_heat_system.hpp"
#include "basin/forward/basin_time_step.hpp"
#include "basin/geometry/basin_geometry_rdp.hpp"
#include "basin/mesh/col_epoch_grid.hpp"
#include "basin/mesh/col_field_transfer.hpp"
#include "basin/physics/easy_ro.hpp"
#include "basin/physics/thermal_properties.hpp"
#include "numerics/linear/umfpack_linear_solver.hpp"
#include "numerics/time/bdf1.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

std::vector<double> lithotype_breakpoints(const BasinConfig& cfg0,
                                          const BasinConfig* cfg1 = nullptr) {
    std::vector<double> result;
    const auto append = [&result](const BasinConfig& cfg) {
        for (const auto& layer : cfg.layers) {
            for (std::size_t i = 1; i < layer.x.size(); ++i) {
                if (layer.lithotype[i - 1] != layer.lithotype[i]) {
                    result.push_back(std::midpoint(layer.x[i - 1], layer.x[i]));
                }
            }
        }
    };
    append(cfg0);
    if (cfg1)
        append(*cfg1);
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

std::span<const double> values(const Eigen::VectorXd& v) {
    return {v.data(), static_cast<std::size_t>(v.size())};
}

std::vector<double> deposition_times(const ColGrid& grid,
                                     const std::unordered_map<int, std::pair<double, double>>& birth) {
    std::vector<double> result(grid.maturity_node_count);
    for (const auto& column : grid.columns) {
        auto first = column.begin();
        while (first != column.end()) {
            const auto& top = grid.cells[*first];
            const auto last = std::find_if_not(first, column.end(), [&](std::size_t index) {
                return grid.cells[index].layer_id == top.layer_id;
            });
            const auto& bottom = grid.cells[*(last - 1)];
            const auto [begin, end] = birth.at(top.layer_id);
            for (auto cell = first; cell != last; ++cell) {
                const double depth = grid.cells[*cell].z_top;
                result[grid.cells[*cell].maturity_top] =
                    std::lerp(end, begin, (depth - top.z_top) / (bottom.z_bottom - top.z_top));
            }
            result[bottom.maturity_top + 1] = begin;
            first = last;
        }
    }
    return result;
}

std::vector<double> initial_deposition_times(const ColGrid& grid, const BasinConfig& next,
                                             int born, double duration) {
    if (born == -1)
        return {};
    const auto& layer = next.layer(born);
    ScalarProfile sedimentation;
    for (std::size_t i = 0; i < layer.x.size(); ++i) {
        const double rate = (layer.bottom[i] - layer.top[i]) / duration;
        if (rate > 0.0) {
            sedimentation.x.push_back(layer.x[i]);
            sedimentation.values.push_back(rate);
        }
    }
    if (sedimentation.x.empty())
        return {};

    std::vector<double> result(grid.maturity_node_count, 0.0);
    for (const auto& column : grid.columns) {
        const auto& bottom = grid.cells[column.back()];
        const auto first = std::find_if(column.begin(), column.end(), [&](std::size_t index) {
            return grid.cells[index].layer_id == bottom.layer_id;
        });
        const auto& top = grid.cells[*first];
        const double x = top.center().x;
        double rate = (layer.bottom_at(x) - layer.top_at(x)) / duration;
        if (!(rate > 0.0) || x < layer.x.front() || x > layer.x.back())
            rate = sedimentation.at(x);
        for (auto it = first; it != column.end(); ++it) {
            const auto& cell = grid.cells[*it];
            result[cell.maturity_top] = -(cell.z_top - top.z_top) / rate;
        }
        result[bottom.maturity_top + 1] = -(bottom.z_bottom - top.z_top) / rate;
    }
    return result;
}

BasinParameterSpace epoch_flux_space(std::span<const BasinConfig> configs) {
    std::vector<double> ages;
    for (const auto& cfg : configs)
        ages.push_back(cfg.age_ma);
    Eigen::VectorXd flux(configs.size());
    flux.setConstant(0.075);
    return BasinParameterSpace(std::move(ages), std::move(flux));
}

std::function<double(Point2D)> basal_flux(const BasinConfig& cfg0, const BasinConfig& cfg1,
                                          double theta, const BasinParameterSpace* space,
                                          double age_ma) {
    if (space)
        return [q = space->at(age_ma)](Point2D) { return q; };
    return [&cfg0, &cfg1, theta](Point2D point) {
        return std::lerp(cfg0.q_basal.at(point.x), cfg1.q_basal.at(point.x), theta);
    };
}

HeatBoundaryData bc(const BasinConfig& cfg0, const BasinConfig& cfg1, double theta,
                    const BasinParameterSpace* space, double age_ma) {
    return {
        .T_surf =
            [&cfg0, &cfg1, theta](Point2D point) {
                return std::lerp(cfg0.T_surf.at(point.x), cfg1.T_surf.at(point.x), theta);
            },
        .q_basal = basal_flux(cfg0, cfg1, theta, space, age_ma),
    };
}

void for_each_layer_cell(const ColGrid& grid, const auto& visit) {
    for (const auto& column : grid.columns) {
        auto first = column.begin();
        while (first != column.end()) {
            const auto& top = grid.cells[*first];
            const auto last = std::find_if_not(first, column.end(), [&](std::size_t index) {
                return grid.cells[index].layer_id == top.layer_id;
            });
            const double height = grid.cells[*(last - 1)].z_bottom - top.z_top;
            for (auto cell = first; cell != last; ++cell) {
                const auto& value = grid.cells[*cell];
                visit(value, (value.center().z - top.z_top) / height);
            }
            first = last;
        }
    }
}

void observe_state(const ColGrid& grid, const Eigen::VectorXd& T, std::span<const double> I,
                   const EasyRoModel& easy_ro, BasinSnapshot::Kind kind, std::size_t epoch,
                   int step, double age_ma, const BasinObserver& observer, BasinTimings& timings) {
    if (!observer)
        return;
    auto start = Clock::now();
    std::vector<double> Ro(grid.maturity_node_count);
    easy_ro.reflectance(I, Ro);
    timings.easy_ro_s += elapsed_seconds(start);
    start = Clock::now();
    observer({.kind = kind,
              .epoch = epoch,
              .step = step,
              .age_ma = age_ma,
              .grid = grid,
              .T = values(T),
              .I = I,
              .Ro = Ro});
    timings.output_s += elapsed_seconds(start);
}

Eigen::MatrixXd advance_cell_sensitivities(const ColHeatSystem& system, const Eigen::VectorXd& T,
                                           double dt, const Eigen::MatrixXd& previous,
                                           const Eigen::VectorXd& dq, DdmTimings& timings) {
    CscMatrix matrix;
    const auto start = Clock::now();
    auto rhs = system.assemble_ddm_step(T, dt, previous, dq, matrix);
    timings.assembly_s += elapsed_seconds(start);
    timings.rhs += rhs.cols();
    LinearTimings linear;
    auto S = UmfpackLinearSolver::solve_columns(matrix, std::move(rhs), &linear);
    ++timings.factorizations;
    timings.factorization_s += linear.setup_s;
    timings.solve_s += linear.solve_s;
    return S;
}

void material_sensitivities(const ColGrid& grid, const Eigen::MatrixXd& face_S,
                            Eigen::MatrixXd& node_S) {
    node_S.resize(grid.maturity_node_count, face_S.cols());
    for (const auto& cell : grid.cells)
        node_S.middleRows(cell.maturity_top, 2) = face_S.middleRows(cell.index + cell.column, 2);
}

void material_temperatures(const ColGrid& grid, std::span<const double> face_T,
                           std::span<double> node_T) {
    for (const auto& cell : grid.cells) {
        const auto face = cell.index + cell.column;
        node_T[cell.maturity_top] = face_T[face];
        node_T[cell.maturity_top + 1] = face_T[face + 1];
    }
}

} // namespace

BasinForwardSolver::BasinForwardSolver(BasinInput input, BasinForwardSettings options)
    : input_(std::move(input)), settings_(std::move(options)), easy_ro_(input_.easy_ro()),
      parameter_space_(epoch_flux_space(input_.configs())) {
    const auto configs = input_.configs();
    const auto& settings = settings_;
    if (!(settings.dx > 0.0) || !(settings.dz > 0.0) ||
        !(settings.dz_min > 0.0) || !(settings.dt_ma > 0.0) || !(settings.nonlinear.rtol > 0.0) ||
        !(settings.nonlinear.rtol < 1.0)) {
        throw std::invalid_argument("Invalid basin configurations or settings");
    }
    std::vector<BasinGeometry> geometries;
    geometries.reserve(configs.size());
    for (const auto& cfg : configs)
        geometries.push_back(
            simplify_basin_geometry_rdp(make_basin_geometry(cfg), settings.rdp_tol));
    epochs_.reserve(configs.size() - 1);
    std::unordered_map<int, std::pair<double, double>> birth;
    double begin = 0.0;
    for (const auto& cfg : configs) {
        const double end = (configs.front().age_ma - cfg.age_ma) * kSecondsPerMa;
        for (const auto& layer : cfg.layers)
            birth.try_emplace(layer.id, begin, end);
        begin = end;
    }
    for (std::size_t i = 0; i + 1 < configs.size(); ++i) {
        EpochData data;
        data.mesh = make_col_epoch_grid(geometries[i], geometries[i + 1], settings.dx, settings.dz,
                                        settings.dz_min,
                                        lithotype_breakpoints(configs[i], &configs[i + 1]));
        data.initial_grid = data.mesh.at(0.0);
        const auto count = data.initial_grid.cells.size();
        data.lithotypes.resize(count);
        data.phi0.resize(count);
        data.phi1.resize(count);
        for (const auto& cell : data.initial_grid.cells) {
            const double x = cell.center().x;
            const auto& layer0 = data.mesh.born_layer_id == cell.layer_id
                                     ? configs[i + 1].layer(cell.layer_id)
                                     : configs[i].layer(cell.layer_id);
            data.lithotypes[cell.index] = layer0.lithotype_at(x);
            const auto& layer1 = configs[i + 1].layer(cell.layer_id);
            data.phi0[cell.index] = {layer0.phi_at(x, 0.0), layer0.phi_at(x, 1.0)};
            data.phi1[cell.index] = {layer1.phi_at(x, 0.0), layer1.phi_at(x, 1.0)};
        }
        epochs_.push_back(std::move(data));
    }
    const auto& geometry = geometries.back();
    final_grid_ = make_col_grid(
        geometry, make_column_axis(geometry.x, settings.dx, lithotype_breakpoints(configs.back())),
        settings.dz);
    initial_grid_ = make_col_grid(
        geometries.front(),
        make_column_axis(geometries.front().x, settings.dx, lithotype_breakpoints(configs.front())),
        settings.dz);
    const auto& first = epochs_.front();
    const int initial_born = first.mesh.born_layer_id.value_or(-1);
    initial_deposition_times_ = initial_deposition_times(
        initial_grid_, configs[1], initial_born,
        (configs.front().age_ma - configs[1].age_ma) * kSecondsPerMa);
    if (!initial_deposition_times_.empty())
        initial_maturity_transfer_ = maturity_transfer(initial_grid_, first.initial_grid, initial_born);
    if (initial_born != -1 || !same_transfer_grid(initial_grid_, first.initial_grid))
        initial_transfer_ = temperature_transfer(initial_grid_, first.initial_grid, initial_born);
    for (std::size_t i = 0; i < epochs_.size(); ++i) {
        auto& epoch = epochs_[i];
        const auto end_grid = epoch.mesh.at(1.0);
        // The arrival geometry gives the deposition times before compression of new cells.
        epoch.deposition_times = deposition_times(end_grid, birth);
        const bool last = i + 1 == epochs_.size();
        const auto& next_grid = last ? final_grid_ : epochs_[i + 1].initial_grid;
        const int born = last ? -1 : epochs_[i + 1].mesh.born_layer_id.value_or(-1);
        const int reset_layer = last && settings.reset_final_maturity
                                    ? epoch.mesh.born_layer_id.value_or(-1)
                                    : born;
        epoch.transfer_T = temperature_transfer(end_grid, next_grid, born);
        epoch.transfer_I = maturity_transfer(end_grid, next_grid, reset_layer);
    }
}

void BasinForwardSolver::EpochData::update_porosity(const ColGrid& grid, double theta,
                                                    std::span<double> phi) const {
    for_each_layer_cell(grid, [&](const ColCell& cell, double depth) {
        const auto i = cell.index;
        const double top = std::lerp(phi0[i][0], phi1[i][0], theta);
        const double bottom = std::lerp(phi0[i][1], phi1[i][1], theta);
        phi[i] = std::lerp(top, bottom, depth);
    });
}

std::vector<const LithotypeProperties*>
BasinForwardSolver::EpochData::materials(const BasinInput& input) const {
    std::vector<const LithotypeProperties*> result(lithotypes.size());
    for (std::size_t i = 0; i < result.size(); ++i)
        result[i] = &input.lithotype(lithotypes[i]);
    return result;
}

Eigen::VectorXd BasinForwardSolver::solve_initial_state(std::span<double> I, DdmFields* ddm,
                                                       BasinTimings& timings) const {
    const auto initial_start = Clock::now();
    if (ddm && !use_parameterized_flux_)
        throw std::logic_error(
            "Set basal flux parameters before requesting the stationary Jacobian");
    const auto& cfg = input_.configs().front();
    Eigen::VectorXd T(initial_grid_.cells.size());
    std::vector<double> phi(initial_grid_.cells.size());
    std::vector<const LithotypeProperties*> lithotypes(phi.size());
    for_each_layer_cell(initial_grid_, [&](const ColCell& cell, double depth) {
        const auto& layer = cfg.layer(cell.layer_id);
        const double x = cell.center().x;
        phi[cell.index] = layer.phi_at(x, depth);
        lithotypes[cell.index] = &input_.lithotype(layer.lithotype_at(x));
        T[cell.index] = cfg.T_surf.at(x);
    });
    const auto boundaries =
        bc(cfg, cfg, 0.0, use_parameterized_flux_ ? &parameter_space_ : nullptr, cfg.age_ma);
    ColHeatSystem system(initial_grid_, phi, lithotypes, kBasinFluid, boundaries);
    NonlinearSolver solver(settings_.linear_solver);
    const auto result = solver.solve(system, T, settings_.nonlinear, settings_.linear);
    if (!result.converged())
        throw std::runtime_error("Initial stationary heat solve failed");
    timings.initial_s += elapsed_seconds(initial_start);

    Eigen::MatrixXd node_S;
    if (ddm) {
        const auto start = Clock::now();
        Eigen::VectorXd dq_deta;
        (void)parameter_space_.at(cfg.age_ma, ddm->eta, dq_deta);
        CscMatrix matrix;
        const Eigen::VectorXd basal = system.assemble_ddm_matrix(T, 0.0, matrix);
        const auto dT_dq = UmfpackLinearSolver::solve_columns(matrix, basal);
        ddm->S = dT_dq * dq_deta.transpose();
        if (!initial_deposition_times_.empty()) {
            material_sensitivities(
                initial_grid_, system.horizontal_face_sensitivities(T, ddm->S, dq_deta), node_S);
            ddm->Z.setZero(I.size(), ddm->eta.size());
        }
        timings.ddm.initial_s += elapsed_seconds(start);
    }
    if (!initial_deposition_times_.empty()) {
        const auto start = Clock::now();
        std::vector<double> face_T(initial_grid_.cells.size() + initial_grid_.columns.size());
        system.interpolate_horizontal_temperature(T, boundaries, face_T);
        std::vector<double> node_T(initial_deposition_times_.size());
        material_temperatures(initial_grid_, face_T, node_T);
        std::optional<EasyRoStepSensitivities> sensitivities;
        if (ddm)
            sensitivities.emplace(node_S, node_S, ddm->Z);
        // Approximate the prehistory with the stationary temperature at each material node.
        const double oldest =
            *std::min_element(initial_deposition_times_.begin(), initial_deposition_times_.end());
        easy_ro_.advance(node_T, node_T, oldest, 0.0, initial_deposition_times_, I,
                         sensitivities ? &*sensitivities : nullptr);
        timings.easy_ro_s += elapsed_seconds(start);
    }
    return T;
}

void BasinForwardSolver::set_parameters(BasinParameterSpace space) {
    if (space.ages_ma().front() != configs().front().age_ma ||
        space.ages_ma().back() != configs().back().age_ma)
        throw std::invalid_argument("Basal flux knots must start and end at the basin ages");
    parameter_space_ = std::move(space);
    use_parameterized_flux_ = true;
}

void BasinForwardSolver::set_parameters(Eigen::VectorXd parameters) {
    parameter_space_.set_values(std::move(parameters));
    use_parameterized_flux_ = true;
}

void BasinForwardSolver::set_intermediate_snapshots(bool enabled) noexcept {
    settings_.intermediate_snapshots = enabled;
}

std::span<const BasinConfig> BasinForwardSolver::configs() const noexcept {
    return input_.configs();
}

const ColGrid& BasinForwardSolver::final_grid() const noexcept {
    return final_grid_;
}

void BasinForwardSolver::final_temperature_nodes(std::span<const double> T,
                                                 std::span<double> node_T, DdmFields* ddm) const {
    const auto& cfg = input_.configs().back();
    std::vector<double> lambda(T.size());
    for_each_layer_cell(final_grid_, [&](const ColCell& cell, double depth) {
        const auto& layer = cfg.layer(cell.layer_id);
        const double x = cell.center().x;
        lambda[cell.index] =
            thermal_properties(T[cell.index], layer.phi_at(x, depth),
                               input_.lithotype(layer.lithotype_at(x)), kBasinFluid)
                .lambda;
    });
    const auto boundaries =
        bc(cfg, cfg, 0.0, use_parameterized_flux_ ? &parameter_space_ : nullptr, cfg.age_ma);
    interpolate_horizontal_temperature(final_grid_, T, lambda, boundaries, node_T);
    if (ddm) {
        Eigen::VectorXd dq;
        (void)parameter_space_.at(cfg.age_ma, ddm->eta, dq);
        ddm->face_S = horizontal_face_sensitivities(final_grid_, lambda, ddm->S, dq);
    }
}

Eigen::VectorXd BasinForwardSolver::solve_at_wells(std::span<const BasinWellSample> samples,
                                                   Eigen::MatrixXd* jacobian,
                                                   const Eigen::VectorXd* eta,
                                                   BasinIntervalStats* totals) const {
    DdmFields fields;
    if (jacobian) {
        fields.eta = eta ? *eta : parameter_space_.to_normalized(parameter_space_.values());
        jacobian->setZero(samples.size(), fields.eta.size());
    }
    auto* ddm = jacobian ? &fields : nullptr;
    Eigen::VectorXd calculated(samples.size());
    auto result = solve(
        [&](const BasinSnapshot& snapshot) {
            if (snapshot.epoch + 1 != configs().size())
                return;
            std::vector<double> node_T(final_grid_.cells.size() + final_grid_.columns.size());
            final_temperature_nodes(snapshot.T, node_T, ddm);
            Eigen::MatrixXd dRo;
            if (ddm)
                dRo = easy_ro_.reflectance_sensitivities(snapshot.I, snapshot.Ro, ddm->Z);
            for (std::size_t i = 0; i < samples.size(); ++i) {
                const auto& sample = samples[i];
                double value = sample.constant;
                for (std::size_t j = 0; j < sample.indices.size(); ++j) {
                    const auto source = sample.indices[j];
                    double field;
                    if (sample.kind == BasinObservable::reflectance) {
                        if (source >= snapshot.Ro.size())
                            throw std::out_of_range("Invalid well reflectance index");
                        field = snapshot.Ro[source];
                    } else {
                        field = source < snapshot.T.size() ? snapshot.T[source]
                                                           : node_T.at(source - snapshot.T.size());
                    }
                    if (ddm) {
                        const bool face = sample.kind == BasinObservable::temperature &&
                                          source >= snapshot.T.size();
                        const auto& derivatives = sample.kind == BasinObservable::reflectance
                                                      ? dRo
                                                      : (face ? ddm->face_S : ddm->S);
                        jacobian->row(i) +=
                            sample.weights[j] *
                            derivatives.row(face ? source - snapshot.T.size() : source);
                    }
                    value += sample.weights[j] * field;
                }
                calculated[i] = value;
            }
        },
        false, ddm);
    if (totals) {
        result.timings.sampling_s = std::exchange(result.timings.output_s, 0.0);
        totals->timings += result.timings;
        totals->timesteps += result.timesteps;
        totals->nonlinear_iterations += result.nonlinear_iterations;
        totals->linear_iterations += result.linear_iterations;
    }
    return calculated;
}

BasinForwardResult BasinForwardSolver::solve(const BasinObserver& observe) const {
    return solve(observe, false);
}

BasinForwardResult BasinForwardSolver::solve(const BasinObserver& observe,
                                             bool configuration_output, DdmFields* ddm) const {
    const auto solve_start = Clock::now();
    BasinForwardResult result;
    const auto& input = input_;
    const auto& settings = settings_;
    const auto configs = input.configs();
    const auto& easy_ro = easy_ro_;
    auto I = easy_ro.initial_state(initial_grid_.maturity_node_count);
    Eigen::VectorXd T = solve_initial_state(I, ddm, result.timings);
    if (settings.intermediate_snapshots || configuration_output) {
        observe_state(initial_grid_, T, I, easy_ro, BasinSnapshot::Kind::initial, 0, 0,
                      configs.front().age_ma, observe, result.timings);
    }
    auto grid_start = Clock::now();
    ColGrid grid = epochs_.front().initial_grid;
    const int born = epochs_.front().mesh.born_layer_id.value_or(-1);
    result.timings.grid_s += elapsed_seconds(grid_start);
    if (initial_transfer_.rows() != 0) {
        auto start = Clock::now();
        T = (initial_transfer_ * T).eval();
        result.timings.transfer_s += elapsed_seconds(start);
        if (ddm) {
            start = Clock::now();
            ddm->S = (initial_transfer_ * ddm->S).eval();
            result.timings.ddm.transfer_s += elapsed_seconds(start);
        }
    }
    if (initial_maturity_transfer_.rows() != 0) {
        auto start = Clock::now();
        I = apply_maturity_transfer(initial_maturity_transfer_, I, easy_ro.reaction_count());
        result.timings.transfer_s += elapsed_seconds(start);
        if (ddm) {
            start = Clock::now();
            ddm->Z =
                apply_maturity_transfer(initial_maturity_transfer_, ddm->Z, easy_ro.reaction_count());
            result.timings.ddm.transfer_s += elapsed_seconds(start);
        }
    } else {
        I.resize(grid.maturity_node_count * easy_ro.reaction_count());
        if (ddm)
            ddm->Z.setZero(I.size(), ddm->eta.size());
    }
    grid_start = Clock::now();
    for (const auto& cell : grid.cells) {
        if (cell.layer_id == born)
            T[cell.index] = configs.front().T_surf.at(cell.center().x);
    }
    result.epochs.reserve(configs.size() - 1);
    NonlinearSolver temperature_solver(settings.linear_solver);
    result.timings.grid_s += elapsed_seconds(grid_start);

    for (std::size_t epoch_index = 0; epoch_index + 1 < configs.size(); ++epoch_index) {
        const auto epoch_start = Clock::now();
        grid_start = epoch_start;
        const auto& cfg0 = configs[epoch_index];
        const auto& cfg1 = configs[epoch_index + 1];
        BasinIntervalStats epoch_stats{
            .epoch = epoch_index, .age_begin_ma = cfg0.age_ma, .age_end_ma = cfg1.age_ma};
        const double duration = (cfg0.age_ma - cfg1.age_ma) * kSecondsPerMa;
        const double epoch_begin = (configs.front().age_ma - cfg0.age_ma) * kSecondsPerMa;
        const double dt_max = settings.dt_ma * kSecondsPerMa;
        const auto& epoch = epochs_[epoch_index];
        std::vector<double> face_T(grid.cells.size() + grid.columns.size());
        std::vector<double> node_T0(epoch.deposition_times.size()), node_T1(node_T0.size());
        Eigen::MatrixXd node_S0, node_S1;
        Eigen::VectorXd dq;
        const auto lithotypes = epoch.materials(input);
        std::vector<double> phi(grid.cells.size());
        epoch.update_porosity(grid, 0.0, phi);
        const auto* flux = use_parameterized_flux_ ? &parameter_space_ : nullptr;
        epoch_stats.timings.grid_s += elapsed_seconds(grid_start);
        {
            const auto easy_ro_start = Clock::now();
            std::vector<double> lambda(grid.cells.size());
            for (const auto& cell : grid.cells)
                lambda[cell.index] = thermal_properties(T[cell.index], phi[cell.index],
                                                        *lithotypes[cell.index], kBasinFluid)
                                         .lambda;
            interpolate_horizontal_temperature(grid, values(T), lambda,
                                               bc(cfg0, cfg1, 0.0, flux, cfg0.age_ma), face_T);
            material_temperatures(grid, face_T, node_T0);
            epoch_stats.timings.easy_ro_s += elapsed_seconds(easy_ro_start);
            if (ddm) {
                const auto start = Clock::now();
                (void)flux->at(cfg0.age_ma, ddm->eta, dq);
                material_sensitivities(
                    grid, horizontal_face_sensitivities(grid, lambda, ddm->S, dq), node_S0);
                epoch_stats.timings.ddm.propagation_s += elapsed_seconds(start);
            }
        }
        double t = 0.0;
        const auto& ages = parameter_space_.ages_ma();
        auto knot = std::upper_bound(ages.begin(), ages.end(), cfg0.age_ma, std::greater<>{});
        double age = cfg0.age_ma;
        while (t < duration) {
            const auto step_start = Clock::now();
            grid_start = step_start;
            const bool interior_knot = flux && knot != ages.end() && *knot > cfg1.age_ma;
            const double stop_age = interior_knot ? *knot : cfg1.age_ma;
            const auto [t_next, theta, end_age, at_stop] =
                next_basin_step(t, dt_max, cfg0.age_ma, cfg1.age_ma, duration, stop_age);
            if (interior_knot && at_stop)
                ++knot;
            const double dt = t_next - t;
            BasinIntervalStats step_stats{
                .epoch = epoch_index, .age_begin_ma = age, .age_end_ma = end_age};
            grid = epoch.mesh.at(theta);
            epoch.update_porosity(grid, theta, phi);
            const auto end_bc = bc(cfg0, cfg1, theta, flux, end_age);
            auto step_bc = end_bc;
            // Steps end at flux knots, so the midpoint gives the exact mean basal flux.
            step_bc.q_basal = basal_flux(cfg0, cfg1, std::midpoint(t / duration, theta), flux,
                                         std::midpoint(age, end_age));
            ColHeatSystem system(grid, phi, lithotypes, kBasinFluid, std::move(step_bc));
            step_stats.timings.grid_s += elapsed_seconds(grid_start);
            const auto step = advance_bdf1(system, dt, T, temperature_solver, settings.nonlinear,
                                           settings.linear);
            if (!step.converged()) {
                throw std::runtime_error(
                    "basin nonlinear solve failed at age " + std::to_string(end_age) +
                    ": nonlinear_status=" + std::to_string(static_cast<int>(step.status)) +
                    " linear_status=" +
                    std::to_string(
                        step.last_linear_status ? static_cast<int>(*step.last_linear_status) : -1) +
                    " nonlinear_iterations=" + std::to_string(step.iterations) +
                    " residual=" + std::to_string(step.r_norm));
            }
            step_stats.timings.nonlinear = step.timings;
            auto easy_ro_start = Clock::now();
            system.interpolate_horizontal_temperature(T, end_bc, face_T);
            material_temperatures(grid, face_T, node_T1);
            std::optional<EasyRoStepSensitivities> ro_ddm;
            if (ddm) {
                step_stats.timings.easy_ro_s += elapsed_seconds(easy_ro_start);
                const auto ddm_start = Clock::now();
                (void)flux->at(std::midpoint(age, end_age), ddm->eta, dq);
                ddm->S = advance_cell_sensitivities(system, T, dt, ddm->S, dq,
                                                    step_stats.timings.ddm);
                (void)flux->at(end_age, ddm->eta, dq);
                material_sensitivities(
                    grid, system.horizontal_face_sensitivities(T, ddm->S, dq), node_S1);
                ro_ddm.emplace(node_S0, node_S1, ddm->Z);
                step_stats.timings.ddm.propagation_s += elapsed_seconds(ddm_start);
                easy_ro_start = Clock::now();
            }
            easy_ro.advance(node_T0, node_T1, epoch_begin + t, epoch_begin + t_next,
                            epoch.deposition_times, I, ro_ddm ? &*ro_ddm : nullptr);
            if (ddm)
                node_S0.swap(node_S1);
            node_T0.swap(node_T1);
            step_stats.timings.easy_ro_s += elapsed_seconds(easy_ro_start);
            step_stats.timesteps = 1;
            step_stats.nonlinear_iterations = step.iterations;
            step_stats.linear_iterations = step.linear_iterations;
            t = t_next;
            age = end_age;
            const bool at_event = t == duration;
            if (settings.intermediate_snapshots || (configuration_output && at_event))
                observe_state(
                    grid, T, I, easy_ro,
                    at_event ? BasinSnapshot::Kind::before_event : BasinSnapshot::Kind::timestep,
                    epoch_index, epoch_stats.timesteps + step_stats.timesteps,
                    at_event ? cfg1.age_ma : step_stats.age_end_ma, observe, step_stats.timings);
            step_stats.timings.total_s = elapsed_seconds(step_start);
            epoch_stats.timesteps += step_stats.timesteps;
            epoch_stats.nonlinear_iterations += step_stats.nonlinear_iterations;
            epoch_stats.linear_iterations += step_stats.linear_iterations;
            epoch_stats.timings += step_stats.timings;
            result.steps.push_back(step_stats);
        }
        grid_start = Clock::now();
        const bool last = epoch_index + 2 == configs.size();
        int born = -1;
        if (!last)
            born = epochs_[epoch_index + 1].mesh.born_layer_id.value_or(-1);
        ColGrid next_grid = last ? final_grid_ : epochs_[epoch_index + 1].initial_grid;
        epoch_stats.timings.grid_s += elapsed_seconds(grid_start);
        const auto transfer_start = Clock::now();
        T = (epoch.transfer_T * T).eval();
        I = apply_maturity_transfer(epoch.transfer_I, I, easy_ro.reaction_count());
        if (!last && born != -1) {
            for (const auto& cell : next_grid.cells) {
                if (cell.layer_id == born)
                    T[cell.index] = cfg1.T_surf.at(cell.center().x);
            }
        }
        grid = std::move(next_grid);
        epoch_stats.timings.transfer_s += elapsed_seconds(transfer_start);
        if (ddm) {
            const auto start = Clock::now();
            ddm->S = (epoch.transfer_T * ddm->S).eval();
            ddm->Z = apply_maturity_transfer(epoch.transfer_I, ddm->Z, easy_ro.reaction_count());
            epoch_stats.timings.ddm.transfer_s += elapsed_seconds(start);
        }
        if (settings.intermediate_snapshots || last)
            observe_state(grid, T, I, easy_ro, BasinSnapshot::Kind::after_event, epoch_index + 1, 0,
                          cfg1.age_ma, observe, epoch_stats.timings);
        epoch_stats.timings.total_s = elapsed_seconds(epoch_start);
        result.timesteps += epoch_stats.timesteps;
        result.nonlinear_iterations += epoch_stats.nonlinear_iterations;
        result.linear_iterations += epoch_stats.linear_iterations;
        result.timings += epoch_stats.timings;
        result.epochs.push_back(epoch_stats);
    }
    result.timings.total_s = elapsed_seconds(solve_start);
    return result;
}
