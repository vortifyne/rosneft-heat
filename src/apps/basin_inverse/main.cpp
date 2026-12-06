#include "basin/inverse/basin_inverse_solver.hpp"
#include "basin/io/basin_forward_options.hpp"
#include "basin/io/basin_parameters.hpp"
#include "basin/io/basin_statistics.hpp"
#include "basin_1d/inverse/fit_initial_flux_1d.hpp"
#include "numerics/timing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <petscsys.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr double default_initial_drop_fraction = 0.4;
constexpr double default_error_percent = 2.0;

struct FitMetrics {
    std::size_t count = 0;
    std::size_t within_error = 0;
    double squared_error = 0.0;
    double squared_relative_error = 0.0;
};

std::array<FitMetrics, 2> fit_metrics(std::span<const BasinObservation> points,
                                     const Eigen::VectorXd& normalized) {
    std::array<FitMetrics, 2> metrics{};
    for (Eigen::Index i = 0; i < normalized.size(); ++i) {
        const auto& point = points[static_cast<std::size_t>(i)];
        auto& group = metrics[point.kind == BasinObservable::temperature ? 0 : 1];
        const double e = normalized[i];
        const double delta = point.error * e;
        ++group.count;
        group.within_error += std::abs(e) <= 1.0;
        group.squared_error += delta * delta;
        group.squared_relative_error += e * e;
    }
    return metrics;
}

void write_rmse(std::ostream& output, const FitMetrics& group, char separator) {
    if (group.count == 0) {
        output << "unavailable" << separator << "unavailable";
        return;
    }
    const double count = static_cast<double>(group.count);
    output << std::sqrt(group.squared_error / count) << separator
           << std::sqrt(group.squared_relative_error / count);
}

void write_wells(std::ostream& output, std::span<const BasinObservation> points,
                 const Eigen::VectorXd& normalized, const std::string& prefix = {}) {
    Eigen::Index i = 0;
    for (const auto& point : points) {
        const bool temperature = point.kind == BasinObservable::temperature;
        const double observed = point.value - (temperature ? 273.15 : 0.0);
        const double e = normalized[i++];
        output << prefix << (temperature ? "temperature" : "reflectance") << ',' << point.well
               << ',' << point.x << ',' << point.z << ',' << observed
               << ',' << observed + point.error * e << ',' << point.error << ',' << e << '\n';
    }
}

struct TrialOutput {
    explicit TrialOutput(const std::filesystem::path& output) {
        if (output.empty())
            return;
        const auto stamp = Clock::now().time_since_epoch().count();
        const auto path = output / (".forward-" + std::to_string(stamp));
        if (!std::filesystem::create_directory(path))
            throw std::runtime_error("Cannot create forward output cache: " + path.string());
        directory = path;
    }
    ~TrialOutput() {
        if (!directory.empty()) {
            std::error_code error;
            std::filesystem::remove_all(directory, error);
        }
    }

    void record(bool initial, bool selected) {
        if (directory.empty())
            return;
        const auto trial = directory / "trial";
        if (initial)
            std::filesystem::rename(trial, directory / "initial");
        if (selected) {
            std::filesystem::remove_all(directory / "selected");
            if (!initial)
                std::filesystem::rename(trial, directory / "selected");
            result = directory / (initial ? "initial" : "selected");
        }
        std::filesystem::remove_all(trial);
    }

    std::filesystem::path directory;
    std::filesystem::path result;
};

const char* termination(LeastSquaresStatus status) {
    switch (status) {
    case LeastSquaresStatus::within_errors:
        return "measurement_tolerance";
    case LeastSquaresStatus::limit_reached:
        return "limit_reached";
    default:
        return is_least_squares_converged(status) ? "optimizer_converged" : "optimizer_failed";
    }
}

} // namespace

int main(int argc, char* argv[]) {
    const auto program_start = Clock::now();
    double flux_min = BasinParameterSpace::default_qmin * kMilliwattsPerWatt;
    double flux_max = BasinParameterSpace::default_qmax * kMilliwattsPerWatt;
    if (argc == 2 && std::string_view(argv[1]) == "--print-defaults") {
        const BasinInverseSolveRequest request;
        write_basin_forward_settings(std::cout, BasinForwardSettings{});
        std::cout << "flux_min=" << flux_min << "\nflux_max=" << flux_max
                  << "\nmethod="
                  << (request.method == BasinInverseMethod::gauss_newton ? "gauss-newton"
                                                                         : "pounders")
                  << "\nflux_init_aver=" << std::midpoint(flux_min, flux_max)
                  << "\nflux_init_diff=" << default_initial_drop_fraction * (flux_max - flux_min)
                  << "\ntemperature_error_percent=" << default_error_percent
                  << "\nvitrinite_error_percent=" << default_error_percent
                  << "\nregularization=" << request.regularization
                  << "\noptim_maxiter=" << request.optimization.maxiter
                  << "\noptim_maxfev=" << request.optimization.maxfev
                  << "\nresidual_tol=" << request.optimization.residual_tolerance << '\n';
        return 0;
    }
    if (argc < 3) {
        std::cerr
            << "Usage: basin_inverse_solver <input-dir> <output-dir> "
               "[--method pounders|gauss-newton] [--flux-min mW/m2] [--flux-max mW/m2] "
               "[[--flux-init-aver mW/m2] [--flux-init-diff mW/m2] | --flux-init-csv csv] "
               "[--flux-init-guess1d --guess1d-x-coord m --guess1d-well name ...] "
               "[--optim-maxiter n] [--optim-maxfev n] "
               "[--temperature-error-percent percent] [--vitrinite-error-percent percent] "
               "[--regularization alpha] [--residual-tol value] [--save-forward] "
               "[forward options...]\n";
        return 1;
    }
    bool petsc_initialized = false;
    try {
        BasinInverseTimings timings;
        const std::filesystem::path output(argv[2]);
        BasinForwardSettings settings;
        BasinInverseSolveRequest request;
        double temperature_error_percent = default_error_percent;
        double vitrinite_error_percent = default_error_percent;
        std::optional<double> initial_average, initial_drop;
        std::optional<double> section_x;
        std::vector<std::string> section_wells;
        bool save_forward = false;
        bool guess1d = false;
        std::filesystem::path initial_path;
        int index = 3;
        for (; index < argc && std::string_view(argv[index]).starts_with("--"); ++index) {
            const std::string_view option = argv[index];
            if (option == "--save-forward") {
                save_forward = true;
                continue;
            }
            if (option == "--flux-init-guess1d") {
                guess1d = true;
                continue;
            }
            if (++index >= argc)
                throw std::invalid_argument("Missing option value");
            const std::string value(argv[index]);
            if (option == "--flux-min")
                flux_min = parse_basin_number(value);
            else if (option == "--flux-max")
                flux_max = parse_basin_number(value);
            else if (option == "--flux-init-aver")
                initial_average = parse_basin_number(value);
            else if (option == "--flux-init-diff")
                initial_drop = parse_basin_number(value);
            else if (option == "--flux-init-csv")
                initial_path = value;
            else if (option == "--guess1d-x-coord")
                section_x = parse_basin_number(value);
            else if (option == "--guess1d-well")
                section_wells.push_back(value);
            else if (option == "--method") {
                if (value == "gauss-newton")
                    request.method = BasinInverseMethod::gauss_newton;
                else if (value == "pounders")
                    request.method = BasinInverseMethod::pounders;
                else
                    throw std::invalid_argument("Expected --method pounders or gauss-newton");
            } else if (option == "--optim-maxiter")
                request.optimization.maxiter = parse_basin_integer(value, 1);
            else if (option == "--optim-maxfev")
                request.optimization.maxfev = parse_basin_integer(value, 1);
            else if (option == "--temperature-error-percent")
                temperature_error_percent = parse_basin_number(value);
            else if (option == "--vitrinite-error-percent")
                vitrinite_error_percent = parse_basin_number(value);
            else if (option == "--regularization")
                request.regularization = std::stod(value);
            else if (option == "--residual-tol")
                request.optimization.residual_tolerance = std::stod(value);
            else
                set_basin_forward_option(settings, option, value);
        }
        if (guess1d && (!section_x || section_wells.empty()))
            throw std::invalid_argument(
                "--flux-init-guess1d requires --guess1d-x-coord and at least one --guess1d-well");
        if (!guess1d && (section_x || !section_wells.empty()))
            throw std::invalid_argument("Section options require --flux-init-guess1d");
        if (index < argc)
            throw std::invalid_argument("Unknown option: " + std::string(argv[index]));
        if (temperature_error_percent <= 0.0 || vitrinite_error_percent <= 0.0)
            throw std::invalid_argument("Relative observation errors must be positive");
        const double qmin = flux_min / kMilliwattsPerWatt;
        const double qmax = flux_max / kMilliwattsPerWatt;
        if (!(qmin < qmax))
            throw std::invalid_argument("Expected flux-min < flux-max");
        if (!initial_path.empty() && (initial_average || initial_drop))
            throw std::invalid_argument(
                "--flux-init-csv cannot be combined with --flux-init-aver or --flux-init-diff");
        const double mean = initial_average.value_or(std::midpoint(flux_min, flux_max));
        const double drop = initial_drop.value_or(default_initial_drop_fraction * flux_max -
                                                  default_initial_drop_fraction * flux_min);
        const double oldest = mean + drop / 2;
        const double youngest = mean - drop / 2;
        const double roundoff = std::numeric_limits<double>::epsilon() *
                                std::max(std::abs(flux_min), std::abs(flux_max));
        if (initial_path.empty() &&
            (drop < 0 || mean < flux_min || mean > flux_max ||
             oldest - flux_max > roundoff || flux_min - youngest > roundoff))
            throw std::invalid_argument(
                "--flux-init-diff must be nonnegative and both ends must lie within [flux-min, flux-max]");
        auto stage_start = Clock::now();
        if (PetscInitializeNoArguments() != PETSC_SUCCESS)
            throw std::runtime_error("Cannot initialize PETSc");
        petsc_initialized = true;
        timings.initialization_s = elapsed_seconds(stage_start);
        {
            const auto start = Clock::now();
            const std::filesystem::path input(argv[1]);
            std::filesystem::create_directories(output);
            std::cout << "Reading prepared input data...\n" << std::flush;
            stage_start = Clock::now();
            auto basin_input = BasinInput::read(input);
            auto observations = BasinObservationData::read(input / "observations.csv",
                                                           temperature_error_percent,
                                                           vitrinite_error_percent);
            timings.input_s = elapsed_seconds(stage_start);
            std::cout << "Prepared input read; building epoch grids...\n" << std::flush;
            std::optional<BasinForwardSolver1D> section;
            if (guess1d) {
                stage_start = Clock::now();
                section.emplace(basin_input, *section_x, settings);
                timings.initial_guess_s += elapsed_seconds(stage_start);
            }
            stage_start = Clock::now();
            BasinForwardSolver forward(std::move(basin_input), settings);
            timings.setup_s = elapsed_seconds(stage_start);
            std::cout << "Epoch grids ready; starting inverse problem...\n" << std::flush;
            stage_start = Clock::now();
            if (!initial_path.empty()) {
                auto initial = read_basin_parameters(initial_path, qmin, qmax);
                initial.validate_inverse_flux(initial.values());
                forward.set_parameters(std::move(initial));
            } else {
                const auto& ages = forward.parameter_space().ages_ma();
                const double span = ages.front() - ages.back();
                const double first = std::min(oldest, flux_max) / kMilliwattsPerWatt;
                const double last = std::max(youngest, flux_min) / kMilliwattsPerWatt;
                Eigen::VectorXd initial(forward.parameter_space().values().size());
                for (Eigen::Index i = 0; i < initial.size(); ++i)
                    initial[i] = std::lerp(last, first, (ages[i] - ages.back()) / span);
                forward.set_parameters(BasinParameterSpace(ages, std::move(initial), qmin, qmax));
            }
            if (section) {
                forward.set_parameters(fit_initial_flux_1d(
                    *section, forward.parameter_space(), observations, section_wells,
                    request.optimization, std::cout, request.regularization));
                section.reset();
            }
            request.initial_parameters = forward.parameter_space().values();
            timings.initial_guess_s += elapsed_seconds(stage_start);
            stage_start = Clock::now();
            write_basin_parameters(output / "initial_parameters.csv", forward.parameter_space());
            timings.output_s += elapsed_seconds(stage_start);
            stage_start = Clock::now();
            BasinObjective objective(std::move(forward), std::move(observations));
            timings.setup_s += elapsed_seconds(stage_start);
            const auto points = objective.observations().points();
            int temperature_count = 0, reflectance_count = 0;
            for (const auto& point : points) {
                if (point.kind == BasinObservable::temperature)
                    ++temperature_count;
                else
                    ++reflectance_count;
            }
            std::cout << "Starting inversion: " << request.initial_parameters.size()
                      << " parameters; T observations=" << temperature_count
                      << "; Ro observations=" << reflectance_count << '\n'
                      << std::flush;
            std::ofstream progress(output / "progress.csv");
            progress << "iteration,evaluation,objective,max_normalized_residual,"
                        "temperature_in_tolerance,temperature_count,"
                        "reflectance_in_tolerance,reflectance_count,elapsed_s,"
                        "temperature_rmse_c,temperature_rmse_error_units,"
                        "vitrinite_rmse_pp,vitrinite_rmse_error_units\n"
                     << std::setprecision(17);
            constexpr auto well_header =
                "kind,well,x,z,observed,calculated,error,normalized_residual\n";
            std::ofstream well_history(output / "well_history.csv");
            well_history << "profile," << well_header << std::setprecision(17);
            std::vector<Eigen::VectorXd> flux_history;
            Eigen::VectorXd initial_normalized;
            TrialOutput trial(save_forward ? output : std::filesystem::path{});
            if (save_forward) {
                request.trial_output = trial.directory / "trial";
                objective.forward_solver().set_intermediate_snapshots(settings.intermediate_snapshots);
            }
            stage_start = Clock::now();
            const auto result = solve_basin_inverse(
                objective, request, [&](int iteration, int evaluation, const Eigen::VectorXd& flux,
                                        const Eigen::VectorXd& r, bool selected) {
                    const auto progress_start = Clock::now();
                    const double elapsed = elapsed_seconds(start);
                    const double value = least_squares_objective(r);
                    const auto normalized = objective.observations().residuals_in_error_units(r);
                    const auto [temperature, vitrinite] = fit_metrics(points, normalized);
                    const double max_error = normalized.lpNorm<Eigen::Infinity>();
                    progress << iteration << ',' << evaluation << ',' << value << ',' << max_error
                             << ',' << temperature.within_error << ',' << temperature.count << ','
                             << vitrinite.within_error << ',' << vitrinite.count << ',' << elapsed
                             << ',';
                    write_rmse(progress, temperature, ',');
                    progress << ',';
                    write_rmse(progress, vitrinite, ',');
                    progress << '\n' << std::flush;
                    std::cout << "Iteration " << iteration << ", forward " << evaluation
                              << ": objective=" << value << "; max residual=" << max_error
                              << "; T=" << temperature.within_error << '/' << temperature.count
                              << "; Ro=" << vitrinite.within_error << '/' << vitrinite.count
                              << "; RMSE (native/error units) T=";
                    write_rmse(std::cout, temperature, '/');
                    std::cout << " Ro=";
                    write_rmse(std::cout, vitrinite, '/');
                    std::cout << "; elapsed=" << elapsed << " s\n" << std::flush;
                    flux_history.push_back(flux);
                    write_wells(well_history, points, normalized,
                                "eval_" + std::to_string(evaluation) + ',');
                    well_history.flush();
                    if (!progress || !well_history)
                        throw std::runtime_error("Cannot write inverse history");
                    const bool initial_here =
                        initial_normalized.size() == 0 && flux.isApprox(request.initial_parameters);
                    if (initial_here)
                        initial_normalized = normalized;
                    trial.record(initial_here, selected);
                    timings.progress_s += elapsed_seconds(progress_start);
                });
            timings.optimization_s = elapsed_seconds(stage_start);
            timings.evaluations = objective.evaluation_statistics();

            const auto initial_output = trial.directory / "initial";
            if (initial_normalized.size() == 0) {
                std::cout << "Calculating wells for the initial flux without DDM\n" << std::flush;
                stage_start = Clock::now();
                const auto p = objective.parameter_space().to_normalized(request.initial_parameters);
                auto evaluation = objective.evaluate(p, 0.0, nullptr, 0.0,
                                                     save_forward ? initial_output
                                                                  : std::filesystem::path{});
                initial_normalized =
                    objective.observations().residuals_in_error_units(std::move(evaluation.residuals));
                timings.additional_forward_s += elapsed_seconds(stage_start);
            }

            stage_start = Clock::now();
            const auto& parameters = result.parameters;
            const auto normalized = objective.observations().residuals_in_error_units(result.residuals);
            const auto [temperature, vitrinite] = fit_metrics(points, normalized);
            auto& final_forward = objective.forward_solver();
            final_forward.set_parameters(parameters);
            write_basin_parameters(output / "parameters.csv", final_forward.parameter_space());
            std::ofstream comparison(output / "observations.csv");
            comparison << well_header << std::setprecision(17);
            write_wells(comparison, points, normalized);
            write_wells(well_history, points, initial_normalized, "initial,");
            write_wells(well_history, points, normalized, "final,");

            std::ofstream flux_output(output / "flux_history.csv");
            flux_output << "age_ma,initial";
            for (std::size_t i = 0; i < flux_history.size(); ++i)
                flux_output << ",eval_" << i + 1;
            flux_output << ",final\n" << std::setprecision(17);
            const auto& ages = final_forward.parameter_space().ages_ma();
            for (Eigen::Index i = 0; i < parameters.size(); ++i) {
                flux_output << ages[static_cast<std::size_t>(i)] << ','
                            << request.initial_parameters[i] * kMilliwattsPerWatt;
                for (const auto& flux : flux_history)
                    flux_output << ',' << flux[i] * kMilliwattsPerWatt;
                flux_output << ',' << parameters[i] * kMilliwattsPerWatt << '\n';
            }

            if (save_forward) {
                constexpr auto options = std::filesystem::copy_options::recursive |
                                         std::filesystem::copy_options::overwrite_existing;
                std::filesystem::copy(initial_output, output / "initial_forward", options);
                std::filesystem::copy(trial.result, output / "forward", options);
                std::cout << "Saved initial and final forward fields\n" << std::flush;
            }
            std::ofstream summary(output / "summary.txt");
            write_basin_forward_settings(summary, settings);
            summary << "flux_min=" << flux_min << "\nflux_max=" << flux_max
                    << "\nmethod="
                    << (request.method == BasinInverseMethod::pounders ? "pounders" : "gauss-newton")
                    << "\noptim_maxiter=" << request.optimization.maxiter
                    << "\noptim_maxfev=" << request.optimization.maxfev
                    << "\nresidual_tol=" << request.optimization.residual_tolerance
                    << "\ntemperature_error_percent=" << temperature_error_percent
                    << "\nvitrinite_error_percent=" << vitrinite_error_percent
                    << "\nregularization=" << request.regularization
                    << "\ntermination=" << termination(result.status)
                    << "\nparameters=" << parameters.size() << "\nobservations=" << points.size()
                    << "\nobjective=" << result.objective
                    << "\nmax_normalized_residual=" << normalized.lpNorm<Eigen::Infinity>()
                    << "\ntemperature_in_tolerance=" << temperature.within_error
                    << "\ntemperature_count=" << temperature_count
                    << "\nreflectance_in_tolerance=" << vitrinite.within_error
                    << "\nreflectance_count=" << reflectance_count
                    << "\niterations=" << result.iterations
                    << "\nforward_evaluations=" << result.function_evaluations
                    << "\nelapsed_s=" << elapsed_seconds(start) << '\n';
            std::cout << "Finished: " << termination(result.status)
                      << "; objective=" << result.objective
                      << "; max residual=" << normalized.lpNorm<Eigen::Infinity>()
                      << "; T=" << temperature.within_error << '/' << temperature_count
                      << "; Ro=" << vitrinite.within_error << '/' << reflectance_count
                      << "; RMSE (native/error units) T=";
            write_rmse(std::cout, temperature, '/');
            std::cout << " Ro=";
            write_rmse(std::cout, vitrinite, '/');
            std::cout << '\n' << std::flush;
            summary.close();
            comparison.close();
            progress.close();
            well_history.close();
            flux_output.close();
            if (!summary || !comparison || !progress || !well_history || !flux_output)
                throw std::runtime_error("Cannot write inverse results");
            timings.output_s += elapsed_seconds(stage_start);
        }
        stage_start = Clock::now();
        PetscFinalize();
        petsc_initialized = false;
        timings.initialization_s += elapsed_seconds(stage_start);
        timings.total_s = elapsed_seconds(program_start);
        write_basin_inverse_statistics(std::cout, timings);
        std::ofstream statistics(output / "timings.txt");
        write_basin_inverse_statistics(statistics, timings);
        statistics.close();
        if (!statistics)
            throw std::runtime_error("Cannot write program timing report");
    } catch (const std::exception& error) {
        if (petsc_initialized)
            PetscFinalize();
        std::cerr << "basin_inverse_solver: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
