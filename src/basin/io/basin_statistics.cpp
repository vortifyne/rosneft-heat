#include "basin/io/basin_statistics.hpp"

#include "basin/forward/basin_forward_solver.hpp"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

double other_seconds(const BasinTimings& timings) {
    return std::max(0.0, timings.total_s - timings.initial_s - timings.grid_s - timings.transfer_s -
                             timings.nonlinear.total_s - timings.easy_ro_s - timings.output_s -
                             timings.sampling_s - timings.ddm.total_s());
}

void write_timing_header(std::ostream& output) {
    output << '\n' << std::left << std::setw(52) << "Stage" << std::right << std::setw(14)
           << "Time, s" << std::setw(11) << "% program" << '\n';
}

void write_timing_row(std::ostream& output, double program_s, int depth, std::string_view label,
                      double seconds) {
    const double percent = program_s > 0.0 ? 100.0 * seconds / program_s : 0.0;
    output << std::left << std::setw(52) << (std::string(2 * depth, ' ') + std::string(label))
           << std::right << std::fixed << std::setw(14) << std::setprecision(6) << seconds
           << std::setw(11) << std::setprecision(2) << percent << '\n';
}

void write_forward_stages(const BasinTimings& t, const auto& row, int depth) {
    const auto& nonlinear = t.nonlinear;
    const auto& linear = nonlinear.linear;
    row(depth, "Initial stationary solve", t.initial_s);
    row(depth, "Geometry, grid and step preparation", t.grid_s);
    row(depth, "State transfer", t.transfer_s);
    row(depth, "Nonlinear solve", nonlinear.total_s);
    row(depth + 1, "Assembly", nonlinear.assembly.total_s());
    row(depth + 2, "Residual", nonlinear.assembly.residual_s);
    row(depth + 2, "Matrix", nonlinear.assembly.matrix_s);
    row(depth + 1, "Linear solve", nonlinear.linear_s);
    if (linear.pc_updates > 0) {
        row(depth + 2, "Preconditioner setup", linear.setup_s);
        row(depth + 2, "Krylov iterations", linear.solve_s);
        row(depth + 2, "Other", std::max(0.0, nonlinear.linear_s - linear.setup_s - linear.solve_s));
    }
    row(depth + 1, "Other",
        std::max(0.0, nonlinear.total_s - nonlinear.assembly.total_s() - nonlinear.linear_s));
    if (t.ddm.total_s() > 0.0) {
        const auto& ddm = t.ddm;
        row(depth, "DDM", ddm.total_s());
        row(depth + 1, "Initial sensitivities", ddm.initial_s);
        row(depth + 1, "Sensitivity propagation", ddm.propagation_s);
        row(depth + 2, "CSC and RHS assembly", ddm.assembly_s);
        row(depth + 2, "UMFPACK factorization", ddm.factorization_s);
        row(depth + 2, "UMFPACK RHS solves and checks", ddm.solve_s);
        row(depth + 2, "Other",
            std::max(0.0, ddm.propagation_s - ddm.assembly_s - ddm.factorization_s - ddm.solve_s));
        row(depth + 1, "Sensitivity transfer", ddm.transfer_s);
    }
    row(depth, "EASY%Ro", t.easy_ro_s);
    if (t.sampling_s > 0.0)
        row(depth, "Observation sampling and Jacobian", t.sampling_s);
    row(depth, "Output", t.output_s);
    row(depth, "Other", other_seconds(t));
}

void write_intervals(const std::filesystem::path& path,
                     std::span<const BasinIntervalStats> intervals) {
    std::ofstream file(path);
    file << "index,epoch,age_begin_ma,age_end_ma,timesteps,nonlinear_iterations,linear_iterations,"
            "total_s,grid_s,transfer_s,nonlinear_s,assembly_s,residual_s,matrix_s,"
            "linear_s,easy_ro_s,output_s,other_s,linear_setup_s,linear_solve_s,pc_updates\n";
    file << std::setprecision(17);
    std::size_t index = 0;
    for (const auto& interval : intervals) {
        const auto& t = interval.timings;
        file << ++index << ',' << interval.epoch + 1 << ',' << interval.age_begin_ma << ','
             << interval.age_end_ma << ',' << interval.timesteps << ','
             << interval.nonlinear_iterations << ',' << interval.linear_iterations << ','
             << t.total_s << ',' << t.grid_s << ',' << t.transfer_s << ',' << t.nonlinear.total_s
             << ',' << t.nonlinear.assembly.total_s() << ',' << t.nonlinear.assembly.residual_s
             << ',' << t.nonlinear.assembly.matrix_s << ',' << t.nonlinear.linear_s << ','
             << t.easy_ro_s << ','
             << t.output_s << ',' << other_seconds(t) << ',' << t.nonlinear.linear.setup_s << ','
             << t.nonlinear.linear.solve_s << ',' << t.nonlinear.linear.pc_updates << '\n';
    }
    file.close();
    if (!file)
        throw std::runtime_error("Cannot write calculation statistics: " + path.string());
}

} // namespace

void write_basin_statistics(std::ostream& output, const BasinForwardResult& result,
                            double program_s, double initialization_s, double input_s,
                            double setup_s) {
    const auto flags = output.flags();
    const auto precision = output.precision();
    const auto percent = [program_s](double seconds) {
        return program_s > 0.0 ? 100.0 * seconds / program_s : 0.0;
    };
    const auto row = [&](int depth, std::string_view label, double seconds) {
        write_timing_row(output, program_s, depth, label, seconds);
    };
    write_timing_header(output);
    const auto& t = result.timings;
    row(0, "Program", program_s);
    row(1, "Initialization and shutdown", initialization_s);
    row(1, "Input", input_s);
    row(1, "Epoch grids and transfer setup", setup_s);
    row(1, "Forward solve", t.total_s);
    write_forward_stages(t, row, 2);
    row(1, "Other", std::max(0.0, program_s - initialization_s - input_s - setup_s - t.total_s));
    output << '\n'
           << std::setw(5) << "Epoch" << std::setw(16) << "Start age, Ma" << std::setw(14)
           << "End age, Ma" << std::setw(6) << "Steps" << std::setw(12) << "Nonlin. it."
           << std::setw(10) << "Lin. it." << std::setw(14) << "Time, s" << std::setw(13)
           << "% program" << '\n';
    for (const auto& epoch : result.epochs) {
        output << std::setw(5) << epoch.epoch + 1 << std::setprecision(3) << std::setw(16)
               << epoch.age_begin_ma << std::setw(14) << epoch.age_end_ma << std::setw(6)
               << epoch.timesteps << std::setw(12) << epoch.nonlinear_iterations << std::setw(10)
               << epoch.linear_iterations << std::setw(14) << std::setprecision(6)
               << epoch.timings.total_s << std::setw(13) << std::setprecision(2)
               << percent(epoch.timings.total_s) << '\n';
    }
    output << "\nTotal timesteps: " << result.timesteps
           << "; nonlinear iterations: " << result.nonlinear_iterations
           << "; linear iterations: " << result.linear_iterations
           << "; preconditioner setups: " << t.nonlinear.linear.pc_updates << '\n';
    output << "Average nonlinear iterations per timestep: "
           << (result.timesteps > 0
                   ? static_cast<double>(result.nonlinear_iterations) / result.timesteps
                   : 0.0)
           << "; linear iterations per nonlinear iteration: "
           << (result.nonlinear_iterations > 0
                   ? static_cast<double>(result.linear_iterations) / result.nonlinear_iterations
                   : 0.0)
           << '\n';
    output.flags(flags);
    output.precision(precision);
}

void write_basin_inverse_statistics(std::ostream& output, const BasinInverseTimings& t) {
    const auto flags = output.flags();
    const auto precision = output.precision();
    const auto row = [&](int depth, std::string_view label, double seconds) {
        write_timing_row(output, t.total_s, depth, label, seconds);
    };
    write_timing_header(output);
    row(0, "Program", t.total_s);
    row(1, "Initialization and shutdown", t.initialization_s);
    row(1, "Input", t.input_s);
    row(1, "Epoch grids, transfers and well setup", t.setup_s);
    row(1, "Initial flux estimate", t.initial_guess_s);
    row(1, "Optimization", t.optimization_s);
    double evaluation_s = 0.0;
    for (std::size_t i = 0; i < t.evaluations.size(); ++i) {
        const auto& evaluation = t.evaluations[i];
        evaluation_s += evaluation.total_s;
        row(2, i == 0 ? "Evaluations without Jacobian" : "Evaluations with Jacobian",
            evaluation.total_s);
        if (evaluation.count == 0)
            continue;
        row(3, "Forward solve", evaluation.forward.timings.total_s);
        write_forward_stages(evaluation.forward.timings, row, 4);
        row(3, "Residual weighting and other objective work",
            std::max(0.0, evaluation.total_s - evaluation.forward.timings.total_s));
    }
    row(2, "Progress output", t.progress_s);
    row(2, "Optimizer work", std::max(0.0, t.optimization_s - evaluation_s - t.progress_s));
    row(1, "Output", t.output_s);
    row(1, "Final forward run and field output", t.final_forward_s);
    row(1, "Other", std::max(0.0, t.total_s - t.initialization_s - t.input_s - t.setup_s -
                                    t.initial_guess_s - t.optimization_s - t.output_s -
                                    t.final_forward_s));
    output << "\nEvaluations without Jacobian: " << t.evaluations[0].count
           << "\nEvaluations with Jacobian: " << t.evaluations[1].count << '\n';
    for (std::size_t i = 0; i < t.evaluations.size(); ++i) {
        const auto& evaluation = t.evaluations[i];
        if (evaluation.count == 0)
            continue;
        const auto& stats = evaluation.forward;
        output << "\nWork for " << evaluation.count
               << (i == 0 ? " evaluations without Jacobian" : " evaluations with Jacobian")
               << ": timesteps=" << stats.timesteps << ", Picard=" << stats.nonlinear_iterations
               << ", FGMRES=" << stats.linear_iterations
               << ", preconditioner setups=" << stats.timings.nonlinear.linear.pc_updates << '\n';
        if (stats.timings.ddm.factorizations > 0)
            output << "Time-stepping DDM factorizations: " << stats.timings.ddm.factorizations
                   << "; right-hand sides: " << stats.timings.ddm.rhs << '\n';
    }
    output.flags(flags);
    output.precision(precision);
}

void write_basin_intervals(const std::filesystem::path& directory,
                           const BasinForwardResult& result) {
    write_intervals(directory / "epochs.csv", result.epochs);
    write_intervals(directory / "timesteps.csv", result.steps);
}
