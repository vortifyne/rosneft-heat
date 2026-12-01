#pragma once

#include "numerics/timing.hpp"

#include <array>
#include <cstddef>

struct DdmTimings {
    double initial_s = 0.0;
    double propagation_s = 0.0;
    double assembly_s = 0.0;
    double factorization_s = 0.0;
    double solve_s = 0.0;
    double transfer_s = 0.0;
    std::size_t factorizations = 0;
    std::size_t rhs = 0;

    [[nodiscard]] double total_s() const noexcept {
        return initial_s + propagation_s + transfer_s;
    }

    DdmTimings& operator+=(const DdmTimings& other) noexcept {
        initial_s += other.initial_s;
        propagation_s += other.propagation_s;
        assembly_s += other.assembly_s;
        factorization_s += other.factorization_s;
        solve_s += other.solve_s;
        transfer_s += other.transfer_s;
        factorizations += other.factorizations;
        rhs += other.rhs;
        return *this;
    }
};

struct BasinTimings {
    double total_s = 0.0;
    double initial_s = 0.0;
    double grid_s = 0.0;
    double transfer_s = 0.0;
    SolverTimings nonlinear{};
    double easy_ro_s = 0.0;
    double output_s = 0.0;
    double sampling_s = 0.0;
    DdmTimings ddm{};

    BasinTimings& operator+=(const BasinTimings& other) noexcept {
        total_s += other.total_s;
        initial_s += other.initial_s;
        grid_s += other.grid_s;
        transfer_s += other.transfer_s;
        nonlinear += other.nonlinear;
        easy_ro_s += other.easy_ro_s;
        output_s += other.output_s;
        sampling_s += other.sampling_s;
        ddm += other.ddm;
        return *this;
    }
};

struct BasinIntervalStats {
    std::size_t epoch = 0;
    double age_begin_ma = 0.0;
    double age_end_ma = 0.0;
    int timesteps = 0;
    int nonlinear_iterations = 0;
    int linear_iterations = 0;
    BasinTimings timings{};
};

struct BasinEvaluationStats {
    int count = 0;
    double total_s = 0.0;
    BasinIntervalStats forward;
};

struct BasinInverseTimings {
    double total_s = 0.0;
    double initialization_s = 0.0;
    double input_s = 0.0;
    double setup_s = 0.0;
    double initial_guess_s = 0.0;
    double optimization_s = 0.0;
    double progress_s = 0.0;
    double output_s = 0.0;
    double additional_forward_s = 0.0;
    // Objective evaluations for residuals alone and for residuals with a Jacobian.
    std::array<BasinEvaluationStats, 2> evaluations{};
};
