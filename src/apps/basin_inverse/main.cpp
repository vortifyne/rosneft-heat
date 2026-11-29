#include "basin/inverse/basin_heat_inverse_solver.hpp"
#include "basin/io/basin_forward_options.hpp"
#include "basin/io/basin_parameters.hpp"
#include "basin/io/basin_statistics.hpp"
#include "basin_1d/inverse/fit_initial_flux_1d.hpp"
#include "numerics/timing.hpp"

#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <petscsys.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr double default_initial_flux = 75.0;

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
    if (argc == 2 && std::string_view(argv[1]) == "--print-defaults") {
        const BasinHeatInverseSolveRequest request;
        write_basin_forward_settings(std::cout, BasinForwardSettings{});
        std::cout << "method="
                  << (request.method == BasinInverseMethod::gauss_newton ? "gauss-newton"
                                                                         : "pounders")
                  << "\ninitial_q=" << default_initial_flux
                  << "\nregularization=" << request.regularization
                  << "\nmaxiter=" << request.optimization.maxiter
                  << "\nmaxfev=" << request.optimization.maxfev
                  << "\nresidual_tol=" << request.optimization.residual_tolerance << '\n';
        return 0;
    }
    if (argc < 3) {
        std::cerr
            << "Usage: basin_inverse_solver <input-dir> <output-dir> "
               "[--method pounders|gauss-newton] [--initial-q mW/m2] [--initial-parameters csv] "
               "[--section-x m --section-well name ...] [--maxiter n] [--maxfev n] "
               "[--regularization alpha] [--residual-tol value] [--save-forward] "
               "[forward options...]\n";
        return 1;
    }
    bool petsc_initialized = false;
    try {
        BasinInverseTimings timings;
        const std::filesystem::path output(argv[2]);
        BasinForwardSettings settings;
        BasinHeatInverseSolveRequest request;
        double initial_flux = default_initial_flux;
        std::optional<double> section_x;
        std::vector<std::string> section_wells;
        bool save_forward = false;
        std::filesystem::path initial_path;
        int index = 3;
        for (; index < argc && std::string_view(argv[index]).starts_with("--"); ++index) {
            const std::string_view option = argv[index];
            if (option == "--save-forward") {
                save_forward = true;
                continue;
            }
            if (++index >= argc)
                throw std::invalid_argument("Missing option value");
            const std::string value(argv[index]);
            if (option == "--initial-q")
                initial_flux = std::stod(value);
            else if (option == "--initial-parameters")
                initial_path = value;
            else if (option == "--section-x")
                section_x = std::stod(value);
            else if (option == "--section-well")
                section_wells.push_back(value);
            else if (option == "--method") {
                if (value == "gauss-newton")
                    request.method = BasinInverseMethod::gauss_newton;
                else if (value == "pounders")
                    request.method = BasinInverseMethod::pounders;
                else
                    throw std::invalid_argument("Expected --method pounders or gauss-newton");
            } else if (option == "--maxiter")
                request.optimization.maxiter = std::stoi(value);
            else if (option == "--maxfev")
                request.optimization.maxfev = std::stoi(value);
            else if (option == "--regularization")
                request.regularization = std::stod(value);
            else if (option == "--residual-tol")
                request.optimization.residual_tolerance = std::stod(value);
            else
                set_basin_forward_option(settings, option, value);
        }
        if ((section_x && section_wells.empty()) || (!section_x && !section_wells.empty()))
            throw std::invalid_argument(
                "1D initialization requires --section-x and at least one --section-well");
        if (index < argc)
            throw std::invalid_argument("Unknown option: " + std::string(argv[index]));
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
            auto observations = BasinHeatObservationData::read(input / "observations.csv");
            timings.input_s = elapsed_seconds(stage_start);
            std::cout << "Prepared input read; building epoch grids...\n" << std::flush;
            std::optional<BasinForwardSolver1D> section;
            if (section_x) {
                stage_start = Clock::now();
                section.emplace(basin_input, *section_x, settings);
                timings.initial_guess_s += elapsed_seconds(stage_start);
            }
            stage_start = Clock::now();
            BasinForwardSolver forward(std::move(basin_input), settings);
            timings.setup_s = elapsed_seconds(stage_start);
            std::cout << "Epoch grids ready; starting inverse problem...\n" << std::flush;
            stage_start = Clock::now();
            if (!initial_path.empty())
                forward.set_parameters(read_basin_parameters(initial_path));
            if (initial_path.empty() || section) {
                Eigen::VectorXd initial(forward.parameter_space().values().size());
                initial.setConstant(initial_flux / 1000.0);
                forward.set_parameters(std::move(initial));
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
            BasinHeatInverseSolver solver(
                BasinObjective(std::move(forward), std::move(observations)));
            timings.setup_s += elapsed_seconds(stage_start);
            auto& objective = solver.objective();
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
            const Eigen::VectorXd parameters =
                solver.solve(request, [&](int iteration, int evaluation, const Eigen::VectorXd&,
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
            const auto& result = solver.optimization_result();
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
            summary << std::setprecision(17) << "termination=" << termination(result.status)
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
