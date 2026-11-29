#include "basin/discretization/col_flux.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

void update_vertical_factors(const ColGrid& grid, std::span<const double> lambda,
                             std::vector<VerticalFactors>& factors) {
    if (factors.empty()) {
        factors.reserve(grid.cells.size());
        for (const auto& cell : grid.cells) {
            const double h = 0.5 * cell.height();
            if (!(h > 0))
                throw std::runtime_error("Invalid vertical sample height");
            factors.push_back({h, cell.upward ? 0.0 : 1.0 / h, 0.0});
        }
    }
    for (const auto& f : grid.horizontal_faces) {
        const auto p = f.upper_cell, n = f.lower_cell;
        const double denominator =
            lambda[n] * factors[p].half_height + lambda[p] * factors[n].half_height;
        if (!(denominator > 0))
            throw std::runtime_error("Invalid horizontal conductance");
        const double inverse = 1.0 / denominator;
        factors[p].downward = lambda[n] * inverse;
        factors[n].upward = lambda[p] * inverse;
    }
    for (auto p : grid.bottom_cells)
        factors[p].downward = -1.0 / lambda[p];
}

ConductiveFace::ConductiveFace(const ColGrid& grid, const VerticalSubface& f)
    : length_(f.length()) {
    const auto& p = grid.cells[f.left_cell];
    const auto& n = grid.cells[f.right_cell];
    cells[0] = p.index;
    cells[1] = n.index;
    d_P_ = 0.5 * p.width();
    d_N_ = 0.5 * n.width();
    if (!(d_P_ > 0 && d_N_ > 0 && p.center().x < f.x && f.x < n.center().x))
        throw std::runtime_error("Invalid nonmatching vertical-interface geometry");
    const double dz = n.center().z - p.center().z;
    offset_ = std::abs(dz);
    // Keep the upper neighbours in the ILU pattern when the correction is zero.
    select_sample(grid, 0, dz >= 0);
    select_sample(grid, 1, dz <= 0);
}

ConductiveFace::ConductiveFace(const HorizontalFace& f) : length_(f.length), horizontal_(true) {
    cells[0] = f.upper_cell;
    cells[1] = f.lower_cell;
}

ConductiveFace::ConductiveFace(const ColGrid& grid, const VerticalBoundaryFace& f)
    : length_(f.length()), surface_{f.x, f.center_z()} {
    const auto& p = grid.cells[f.cell];
    cells[0] = p.index;
    const auto center = p.center();
    const double dx = surface_.x - center.x, dz = surface_.z - center.z;
    if (!(dx * f.outward_x > 0))
        throw std::runtime_error("Invalid vertical surface-step geometry");
    d_P_ = 0.5 * p.width();
    if (std::abs(dz) > 1e-14 * std::max({1.0, p.height(), std::abs(center.z)})) {
        offset_ = std::abs(dz);
        select_sample(grid, 0, dz > 0);
    }
}

ConductiveFace::ConductiveFace(const ColCell& top)
    : length_(top.width()), d_P_(0.5 * top.height()), surface_{top.center().x, top.z_top} {
    cells[0] = top.index;
}

void ConductiveFace::select_sample(const ColGrid& grid, int side, bool upward) {
    const auto& cell = grid.cells[cells[side]];
    const auto neighbour = upward ? cell.upward : cell.downward;
    auto& sample = samples_[side];
    sample.upward = upward;
    if (neighbour) {
        cells[2 + side] = *neighbour;
    } else {
        sample.point = {cell.center().x, upward ? cell.z_top : cell.z_bottom};
        sample.basal = !upward;
    }
}

void ConductiveFace::update(std::span<const double> lambda,
                            std::span<const VerticalFactors> vertical) {
    const double lp = lambda[cells[0]];
    if (horizontal_) {
        a[0] = length_ * lp * vertical[cells[0]].downward;
        a[1] = -a[0];
        return;
    }
    double G, B_P, B_N = 0;
    if (cells[1] != absent) {
        const double ln = lambda[cells[1]];
        const double denominator = ln * d_P_ + lp * d_N_;
        if (!(denominator > 0))
            throw std::runtime_error("Invalid face conductance");
        const double inverse = 1.0 / denominator;
        G = length_ * lp * ln * inverse;
        const double correction = G * offset_ * inverse;
        B_P = correction * ln * d_P_;
        B_N = -correction * lp * d_N_;
    } else {
        G = length_ * lp / d_P_;
        B_P = G * offset_;
    }
    a[0] = G;
    a[1] = -G;
    if (offset_ == 0)
        return;

    // Each correction multiplies (T_i - T_V) / h_i; eliminate the face temperature T_V.
    for (int side = 0; side < 2 && cells[side] != absent; ++side) {
        const double B = side == 0 ? B_P : B_N;
        auto& sample = samples_[side];
        const auto neighbour = cells[2 + side];
        const auto& factors = vertical[cells[side]];
        const double c = B * (sample.upward ? factors.upward : factors.downward);
        if (!sample.basal)
            a[side] += c;
        if (neighbour != absent)
            a[2 + side] = -c;
        else
            sample.boundary_weight = sample.basal ? c : -c;
    }
}

double ConductiveFace::flux(std::span<const double> T, const HeatBoundaryData& bc) const {
    const double other = cells[1] == absent ? bc.T_surf(surface_) : T[cells[1]];
    if (offset_ == 0)
        return a[0] * (T[cells[0]] - other);
    double F = a[0] * T[cells[0]] + a[1] * other;
    for (int side = 0; side < 2 && cells[side] != absent; ++side) {
        const auto& s = samples_[side];
        if (cells[2 + side] != absent)
            F += a[2 + side] * T[cells[2 + side]];
        else
            F += s.boundary_weight * (s.basal ? bc.q_basal(s.point) : bc.T_surf(s.point));
    }
    return F;
}

double ConductiveFace::basal_derivative() const noexcept {
    double slope = 0;
    for (const auto& s : samples_)
        if (s.basal)
            slope += s.boundary_weight;
    return slope;
}

void interpolate_horizontal_temperature(const ColGrid& grid, std::span<const double> T,
                                        std::span<const double> lambda, const HeatBoundaryData& bc,
                                        std::span<double> node_T) {
    for (const auto& column : grid.columns) {
        const auto offset = column.front() + grid.cells[column.front()].column;
        const auto& top = grid.cells[column.front()];
        node_T[offset] = bc.T_surf({top.center().x, top.z_top});
        for (std::size_t row = 1; row < column.size(); ++row) {
            const auto& a = grid.cells[column[row - 1]];
            const auto& b = grid.cells[column[row]];
            const double ra = 0.5 * a.height() / lambda[a.index];
            const double rb = 0.5 * b.height() / lambda[b.index];
            node_T[offset + row] = std::lerp(T[a.index], T[b.index], ra / (ra + rb));
        }
        const auto& bottom = grid.cells[column.back()];
        node_T[offset + column.size()] =
            T[bottom.index] + bc.q_basal({bottom.center().x, bottom.z_bottom}) * 0.5 *
                                  bottom.height() / lambda[bottom.index];
    }
}

Eigen::MatrixXd horizontal_face_sensitivities(const ColGrid& grid, std::span<const double> lambda,
                                              const Eigen::MatrixXd& cell_S,
                                              const Eigen::VectorXd& dq_deta) {
    if (cell_S.rows() != static_cast<Eigen::Index>(grid.cells.size()) ||
        cell_S.cols() != dq_deta.size())
        throw std::invalid_argument("Invalid cell sensitivity dimensions");
    const auto cells = grid.cells.size();
    const auto faces = cells + grid.columns.size();
    Eigen::MatrixXd face_S(faces, cell_S.cols());
    // With frozen conductivity, each column uses the ordinary reconstruction with differentiated
    // BCs.
    for (Eigen::Index j = 0; j < cell_S.cols(); ++j) {
        const HeatBoundaryData bc{.T_surf = [](Point2D) { return 0.0; },
                                  .q_basal = [dq = dq_deta[j]](Point2D) { return dq; }};
        ::interpolate_horizontal_temperature(grid, {cell_S.col(j).data(), cells}, lambda, bc,
                                             {face_S.col(j).data(), faces});
    }
    return face_S;
}
