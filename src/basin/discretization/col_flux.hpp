#pragma once

#include "basin/mesh/col_grid.hpp"
#include "numerics/algebra/vector.hpp"

#include <array>
#include <limits>
#include <span>

struct HeatBoundaryData {
    std::function<double(Point2D)> T_surf;  // Surface temperature [K].
    std::function<double(Point2D)> q_basal; // Inward flux per horizontal projection [W/m^2].
};

// Reconstruct interface temperatures from the two half-cell thermal resistances.
void interpolate_horizontal_temperature(const ColGrid& grid, std::span<const double> T,
                                        std::span<const double> lambda, const HeatBoundaryData& bc,
                                        std::span<double> node_T);

[[nodiscard]] Eigen::MatrixXd horizontal_face_sensitivities(const ColGrid& grid,
                                                            std::span<const double> lambda,
                                                            const Eigen::MatrixXd& cell_S,
                                                            const Vector& dq_deta);

struct VerticalFactors {
    double half_height, upward, downward;
};

// Reuse the half-heights for this grid while updating the vertical slopes at each temperature.
void update_vertical_factors(const ColGrid& grid, std::span<const double> lambda,
                             std::vector<VerticalFactors>& factors);

// Integrated flux through one conductive face, oriented out of P.
// Four temperature columns in order: P, N, vertical neighbour of P, vertical neighbour of N.
struct ConductiveFace {
    static constexpr auto absent = std::numeric_limits<std::size_t>::max();
    std::array<std::size_t, 4> cells{absent, absent, absent, absent};
    std::array<double, 4> a{};

    ConductiveFace(const ColGrid& grid, const VerticalSubface& face);
    explicit ConductiveFace(const HorizontalFace& face);
    ConductiveFace(const ColGrid& grid, const VerticalBoundaryFace& surface);
    explicit ConductiveFace(const ColCell& top);

    void update(std::span<const double> lambda, std::span<const VerticalFactors> vertical);
    double flux(std::span<const double> T, const HeatBoundaryData& bc) const;
    double basal_derivative() const noexcept;

private:
    struct VerticalSample {
        Point2D point{};
        bool upward = false;
        bool basal = false;
        double boundary_weight = 0.0;
    };
    void select_sample(const ColGrid& grid, int side, bool upward);
    double length_, d_P_ = 0.0, d_N_ = 0.0, offset_ = 0.0;
    Point2D surface_{};
    bool horizontal_ = false;
    std::array<VerticalSample, 2> samples_{};
};
