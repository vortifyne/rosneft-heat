#include "basin/inverse/basin_inverse_solver.hpp"
#include "basin/io/basin_forward_options.hpp"
#include "basin/io/basin_parameters.hpp"
#include "basin/io/basin_statistics.hpp"
#include "basin_1d/inverse/fit_initial_flux_1d.hpp"
#include "numerics/timing.hpp"

#include <algorithm>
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
            auto observations = BasinObservationData::read(input / "observations.csv");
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
            const auto count_within_errors = [points](const Eigen::VectorXd& r) {
                int temperature = 0, reflectance = 0;
                for (std::size_t j = 0; j < points.size(); ++j) {
                    if (std::abs(r[j]) > 1.0)
                        continue;
                    if (points[j].kind == BasinObservable::temperature)
                        ++temperature;
                    else
                        ++reflectance;
                }
                return std::pair{temperature, reflectance};
            };
            std::cout << "Starting inversion: " << request.initial_parameters.size()
                      << " parameters; T observations=" << temperature_count
                      << "; Ro observations=" << reflectance_count << '\n'
                      << std::flush;
            std::ofstream progress(output / "progress.csv");
            progress << "iteration,evaluation,objective,max_normalized_residual,"
                        "temperature_in_tolerance,temperature_count,"
                        "reflectance_in_tolerance,reflectance_count,elapsed_s\n"
                     << std::setprecision(17);
            stage_start = Clock::now();
            const auto result = solve_basin_inverse(
                objective, request, [&](int iteration, int evaluation, const Eigen::VectorXd&,
                                        const Eigen::VectorXd& r) {
                    const auto progress_start = Clock::now();
                    const double elapsed = elapsed_seconds(start);
                    const double value = least_squares_objective(r);
                    const auto normalized = objective.residuals_in_error_units(r);
                    const auto [temperature_inside, reflectance_inside] =
                        count_within_errors(normalized);
                    progress << iteration << ',' << evaluation << ',' << value << ','
                             << normalized.lpNorm<Eigen::Infinity>() << ',' << temperature_inside
                             << ',' << temperature_count << ',' << reflectance_inside << ','
                             << reflectance_count << ',' << elapsed << '\n'
                             << std::flush;
                    std::cout << "Iteration " << iteration << ", forward " << evaluation
                              << ": objective=" << value
                              << "; max residual=" << normalized.lpNorm<Eigen::Infinity>()
                              << "; T=" << temperature_inside << '/' << temperature_count
                              << "; Ro=" << reflectance_inside << '/' << reflectance_count
                              << "; elapsed=" << elapsed << " s\n"
                              << std::flush;
                    timings.progress_s += elapsed_seconds(progress_start);
                });
            timings.optimization_s = elapsed_seconds(stage_start);
            timings.evaluations = objective.evaluation_statistics();
            stage_start = Clock::now();
            const auto& parameters = result.parameters;
            const auto normalized = objective.residuals_in_error_units(result.residuals);
            const auto [temperature_inside, reflectance_inside] = count_within_errors(normalized);
            auto& final_forward = objective.forward_solver();
            final_forward.set_parameters(parameters);
            write_basin_parameters(output / "parameters.csv", final_forward.parameter_space());
            std::ofstream comparison(output / "observations.csv");
            comparison << "kind,well,x,z,observed,calculated,error,normalized_residual\n"
                       << std::setprecision(17);
            Eigen::Index i = 0;
            for (const auto& point : points) {
                const bool temperature = point.kind == BasinObservable::temperature;
                const double observed = point.value - (temperature ? 273.15 : 0.0);
                comparison << (temperature ? "temperature" : "reflectance") << ',' << point.well
                           << ',' << point.x << ',' << point.z << ',' << observed << ','
                           << observed + point.error * normalized[i] << ',' << point.error << ','
                           << normalized[i] << '\n';
                ++i;
            }
            std::ofstream summary(output / "summary.txt");
            write_basin_forward_settings(summary, settings);
            summary << "flux_min=" << flux_min << "\nflux_max=" << flux_max
                    << "\ntermination=" << termination(result.status)
                    << "\nparameters=" << parameters.size() << "\nobservations=" << points.size()
                    << "\nregularization=" << request.regularization
                    << "\nobjective=" << result.objective
                    << "\nmax_normalized_residual=" << normalized.lpNorm<Eigen::Infinity>()
                    << "\ntemperature_in_tolerance=" << temperature_inside
                    << "\ntemperature_count=" << temperature_count
                    << "\nreflectance_in_tolerance=" << reflectance_inside
                    << "\nreflectance_count=" << reflectance_count
                    << "\niterations=" << result.iterations
                    << "\nforward_evaluations=" << result.function_evaluations
                    << "\nelapsed_s=" << elapsed_seconds(start) << '\n';
            std::cout << "Finished: " << termination(result.status)
                      << "; objective=" << result.objective
                      << "; max residual=" << normalized.lpNorm<Eigen::Infinity>()
                      << "; T=" << temperature_inside << '/' << temperature_count
                      << "; Ro=" << reflectance_inside << '/' << reflectance_count << '\n';
            summary.close();
            comparison.close();
            progress.close();
            if (!summary || !comparison || !progress)
                throw std::runtime_error("Cannot write inverse results");
            timings.output_s += elapsed_seconds(stage_start);
            if (save_forward) {
                std::cout << "Saving forward fields for recovered heat flux...\n" << std::flush;
                final_forward.set_intermediate_snapshots(settings.intermediate_snapshots);
                timings.final_forward_s = final_forward.solve(output / "forward").timings.total_s;
                std::cout << "Recovered forward fields saved\n" << std::flush;
            }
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
