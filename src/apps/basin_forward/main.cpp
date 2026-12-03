#include "basin/basin_snapshot.hpp"
#include "basin/forward/basin_forward_solver.hpp"
#include "basin/io/basin_forward_options.hpp"
#include "basin/io/basin_parameters.hpp"
#include "basin/io/basin_statistics.hpp"
#include "numerics/timing.hpp"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <petscsys.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

class PetscSession {
public:
    explicit PetscSession(double& seconds) : seconds_(seconds) {
        const auto start = Clock::now();
        std::cout << "Initializing PETSc/MPI...\n" << std::flush;
        if (PetscInitializeNoArguments() != PETSC_SUCCESS) {
            throw std::runtime_error("Cannot initialize PETSc");
        }
        std::cout << "PETSc/MPI initialized\n" << std::flush;
        seconds_ += elapsed_seconds(start);
    }
    ~PetscSession() {
        const auto start = Clock::now();
        PetscFinalize();
        seconds_ += elapsed_seconds(start);
    }

private:
    double& seconds_;
};

std::string_view value(int argc, const char* const argv[], int& index) {
    if (++index >= argc)
        throw std::invalid_argument("Missing option value");
    return argv[index];
}

} // namespace

int main(int argc, char* argv[]) {
    const auto program_start = Clock::now();
    // Read the same settings object used by the solver, without starting PETSc.
    if (argc == 2 && std::string_view(argv[1]) == "--print-defaults") {
        write_basin_forward_settings(std::cout, BasinForwardSettings{});
        return EXIT_SUCCESS;
    }
    if (argc < 3) {
        std::cerr << "Usage: basin_forward_solver <input-dir> <output-dir> "
                     "[--dx m] [--dz m] [--dt-ma Ma] [--nonlinear-rtol tolerance] "
                     "[--nonlinear-atol tolerance] [--nonlinear-maxiter n] [--min-cell-height m] "
                     "[--rdp-tol m] [--fgmres-restart m] [--pc ilu|gamg] "
                     "[--ilu-level k] [--pc-reuse none|step] "
                     "[--linear-rtol tolerance] [--linear-atol "
                     "tolerance] [--linear-maxiter n] [--flux-csv csv] "
                     "[--snapshots all|final]\n";
        return EXIT_FAILURE;
    }
    try {
        double initialization_s = 0.0;
        double input_s = 0.0;
        double setup_s = 0.0;
        BasinForwardResult result;
        const std::filesystem::path output_directory(argv[2]);
        {
            BasinForwardSettings settings;
            std::filesystem::path parameters_path;
            int index = 3;
            for (; index < argc && std::string_view(argv[index]).starts_with("--"); ++index) {
                const std::string_view option = argv[index];
                const std::string_view setting = value(argc, argv, index);
                if (option == "--flux-csv")
                    parameters_path = setting;
                else
                    set_basin_forward_option(settings, option, setting);
            }
            if (index < argc)
                throw std::invalid_argument("Unknown option: " + std::string(argv[index]));
            PetscSession petsc(initialization_s);
            const auto input_start = Clock::now();
            std::cout << "Reading prepared input data...\n" << std::flush;
            auto input = BasinInput::read(argv[1]);
            input_s = elapsed_seconds(input_start);
            const auto configs = input.configs();
            std::cout << "Prepared input read; building epoch grids...\n" << std::flush;
            const auto setup_start = Clock::now();
            BasinForwardSolver solver(std::move(input), settings);
            setup_s = elapsed_seconds(setup_start);
            std::cout << "Epoch grids ready; solving forward problem...\n" << std::flush;
            if (!parameters_path.empty())
                solver.set_parameters(read_basin_parameters(parameters_path));
            result = solver.solve(output_directory, [configs](const BasinSnapshot& snapshot) {
                if (snapshot.kind == BasinSnapshot::Kind::after_event)
                    return;
                if (snapshot.kind == BasinSnapshot::Kind::initial) {
                    std::cout << "Starting calculation: age " << snapshot.age_ma << " Ma\n"
                              << std::flush;
                    return;
                }
                const double progress = 100.0 * (configs.front().age_ma - snapshot.age_ma) /
                                        (configs.front().age_ma - configs.back().age_ma);
                std::cout << "Epoch " << snapshot.epoch + 1 << '/' << configs.size() - 1
                          << ", step " << snapshot.step << ": age " << snapshot.age_ma << " Ma; "
                          << progress << "% of model time completed\n"
                          << std::flush;
            });
            std::cout << "timesteps=" << result.timesteps
                      << " nonlinear_iterations=" << result.nonlinear_iterations
                      << " linear_iterations=" << result.linear_iterations << '\n';
        }
        const double program_s = elapsed_seconds(program_start);
        write_basin_statistics(std::cout, result, program_s, initialization_s, input_s, setup_s);
        std::ofstream statistics(output_directory / "timings.txt");
        write_basin_statistics(statistics, result, program_s, initialization_s, input_s, setup_s);
        statistics.close();
        if (!statistics)
            throw std::runtime_error("Cannot write program timing report");
    } catch (const std::exception& error) {
        std::cerr << "basin_forward_solver: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
