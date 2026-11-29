#include "basin/discretization/col_heat_system.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

ColHeatSystem::ColHeatSystem(const ColGrid& grid, std::span<const double> lambda,
                             std::span<const double> A, HeatBoundaryData bc,
                             std::span<const double> rho_c)
    : grid_(&grid), lambda_(lambda.begin(), lambda.end()), A_(A.begin(), A.end()),
      rho_c_(rho_c.begin(), rho_c.end()), bc_(std::move(bc)) {
    if (lambda.size() != grid.cells.size() || A.size() != grid.cells.size() ||
        (!rho_c.empty() && rho_c.size() != grid.cells.size())) {
        throw std::invalid_argument("Nonmatching-column field sizes do not match the grid");
    }
    if (!bc_.T_surf || !bc_.q_basal) {
        throw std::invalid_argument("Nonmatching-column boundary functions must be set");
    }
    prepare_faces();
}

ColHeatSystem::ColHeatSystem(const ColGrid& grid, std::span<const double> phi,
                             std::span<const LithotypeProperties* const> lithotypes,
                             FluidProperties fluid, HeatBoundaryData bc)
    : grid_(&grid), phi_(phi), lithotypes_(lithotypes), fluid_(fluid), lambda_(grid.cells.size()),
      A_(grid.cells.size()), rho_c_(grid.cells.size()), bc_(std::move(bc)) {
    if (phi.size() != grid.cells.size() || lithotypes.size() != grid.cells.size()) {
        throw std::invalid_argument("Nonmatching-column material sizes do not match the grid");
    }
    if (!bc_.T_surf || !bc_.q_basal) {
        throw std::invalid_argument("Nonmatching-column boundary functions must be set");
    }
    prepare_faces();
}

void ColHeatSystem::assemble_newton_matrix(const Eigen::VectorXd&, Matrix&) const {
    throw std::invalid_argument("Column-grid heat system currently supports Picard only");
}

void ColHeatSystem::interpolate_horizontal_temperature(const Eigen::VectorXd& T,
                                                       const HeatBoundaryData& boundaries,
                                                       std::span<double> node_T) const {
    double seconds = 0.0;
    update_coefficients(T, seconds);
    ::interpolate_horizontal_temperature(*grid_, {T.data(), static_cast<std::size_t>(T.size())},
                                         lambda_, boundaries, node_T);
}

Eigen::MatrixXd ColHeatSystem::horizontal_face_sensitivities(const Eigen::VectorXd& T,
                                                             const Eigen::MatrixXd& cell_S,
                                                             const Eigen::VectorXd& dq_deta) const {
    double seconds = 0.0;
    update_coefficients(T, seconds);
    return ::horizontal_face_sensitivities(*grid_, lambda_, cell_S, dq_deta);
}

Eigen::Index ColHeatSystem::size() const noexcept {
    return static_cast<Eigen::Index>(grid_->cells.size());
}

void ColHeatSystem::prepare_faces() {
    areas_.reserve(grid_->cells.size());
    for (const auto& cell : grid_->cells)
        areas_.push_back(cell.area());
    interior_.reserve(grid_->vertical_subfaces.size() + grid_->horizontal_faces.size());
    for (const auto& f : grid_->vertical_subfaces)
        interior_.emplace_back(*grid_, f);
    for (const auto& f : grid_->horizontal_faces)
        interior_.emplace_back(f);

    surface_.reserve(grid_->surface_vertical_faces.size() + grid_->top_cells.size());
    for (const auto& f : grid_->surface_vertical_faces)
        surface_.emplace_back(*grid_, f);
    for (auto p : grid_->top_cells)
        surface_.emplace_back(grid_->cells[p]);
}

void ColHeatSystem::update_coefficients(const Eigen::VectorXd& T, double& property_s) const {
    if (T.size() != size())
        throw std::invalid_argument("Nonmatching-column solution size does not match the grid");
    if (coefficients_ready_ && (lithotypes_.empty() || cached_T_ == T))
        return;
    coefficients_ready_ = false;
    if (!lithotypes_.empty()) {
        const auto start = Clock::now();
        update_thermal_fields({T.data(), static_cast<std::size_t>(T.size())}, phi_, lithotypes_,
                              fluid_, lambda_, rho_c_, A_);
        property_s += elapsed_seconds(start);
        cached_T_ = T;
    }
    update_vertical_factors(*grid_, lambda_, vertical_);
    for (auto& f : interior_)
        f.update(lambda_, vertical_);
    for (auto& f : surface_)
        f.update(lambda_, vertical_);
    coefficients_ready_ = true;
}

void ColHeatSystem::assemble_residual(const Eigen::VectorXd& T, Eigen::VectorXd& r) const {
    update_coefficients(T, property_timings_.residual_s);
    const std::span<const double> values{T.data(), static_cast<std::size_t>(T.size())};
    r.resize(size());
    for (const auto& cell : grid_->cells)
        r[cell.index] = -A_[cell.index] * areas_[cell.index];
    for (const auto& face : interior_) {
        const double F = face.flux(values, bc_);
        r[face.cells[0]] += F;
        r[face.cells[1]] -= F;
    }
    for (const auto& face : surface_)
        r[face.cells[0]] += face.flux(values, bc_);
    for (auto P : grid_->bottom_cells) {
        const auto& cell = grid_->cells[P];
        r[P] -= bc_.q_basal({cell.center().x, cell.z_bottom}) * cell.width();
    }
}

void ColHeatSystem::assemble_residual(double, const Eigen::VectorXd& T,
                                      const Eigen::VectorXd& dT_dt, Eigen::VectorXd& r) const {
    if (dT_dt.size() != size()) {
        throw std::invalid_argument("Column-grid temperature derivative size does not match");
    }
    assemble_residual(T, r);
    add_accumulation_residual(dT_dt, r);
}

void ColHeatSystem::assemble_matrix(const Eigen::VectorXd& T, Matrix& M) const {
    assemble_matrix(T, 0.0, M);
}

void ColHeatSystem::assemble_matrix(NonlinearMethod method, double, const Eigen::VectorXd& T,
                                    const Eigen::VectorXd& dT_dt, double alpha, Matrix& M) const {
    if (method != NonlinearMethod::picard) {
        throw std::invalid_argument("Column-grid heat system currently supports Picard only");
    }
    if (dT_dt.size() != size() || !std::isfinite(alpha) || alpha < 0.0) {
        throw std::invalid_argument("Invalid column-grid derivative or BDF shift");
    }
    assemble_matrix(T, alpha, M);
}

void ColHeatSystem::assemble_matrix(const Eigen::VectorXd& T, double alpha, Matrix& M) const {
    if (auto* csr = std::get_if<CsrMatrix>(&M))
        assemble_sparse_matrix(T, alpha, *csr);
    else if (auto* csc = std::get_if<CscMatrix>(&M))
        assemble_sparse_matrix(T, alpha, *csc);
    else
        throw std::invalid_argument("Column-grid heat system requires a sparse matrix");
}

template <class Sparse>
void ColHeatSystem::assemble_sparse_matrix(const Eigen::VectorXd& T, double alpha,
                                           Sparse& M) const {
    update_coefficients(T, property_timings_.matrix_s);
    const auto entries = [&](auto add) {
        for (const auto& f : interior_) {
            for (int j = 0; j < 4; ++j) {
                const auto col = f.cells[j];
                if (col == ConductiveFace::absent)
                    continue;
                add(f.cells[0], col, f.a[j]);
                add(f.cells[1], col, -f.a[j]);
            }
        }
        for (const auto& f : surface_) {
            add(f.cells[0], f.cells[0], f.a[0]);
            if (f.cells[2] != ConductiveFace::absent)
                add(f.cells[0], f.cells[2], f.a[2]);
        }
        if (!rho_c_.empty())
            for (const auto& cell : grid_->cells)
                add(cell.index, cell.index, alpha * areas_[cell.index] * rho_c_[cell.index]);
    };

    using StorageIndex = typename Sparse::StorageIndex;
    auto* pattern = std::get_if<Sparse>(&pattern_);
    if (slots_.empty() || !pattern) {
        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(8 * interior_.size() + 2 * surface_.size() + areas_.size());
        entries([&](std::size_t row, std::size_t col, double value) {
            triplets.emplace_back(static_cast<StorageIndex>(row), static_cast<StorageIndex>(col),
                                  value);
        });
        slots_.clear();
        pattern = &pattern_.emplace<Sparse>(size(), size());
        pattern->setFromTriplets(triplets.begin(), triplets.end());
        slots_.reserve(triplets.size());
        for (const auto& e : triplets)
            slots_.push_back(static_cast<StorageIndex>(&pattern->coeffRef(e.row(), e.col()) -
                                                       pattern->valuePtr()));
    }
    // Callers may pass a fresh matrix, or reuse one filled by another system.
    if (M.rows() != size() || M.cols() != size() || !M.isCompressed() ||
        M.nonZeros() != pattern->nonZeros() ||
        !std::equal(pattern->outerIndexPtr(), pattern->outerIndexPtr() + size() + 1,
                    M.outerIndexPtr()) ||
        !std::equal(pattern->innerIndexPtr(), pattern->innerIndexPtr() + pattern->nonZeros(),
                    M.innerIndexPtr()))
        M = *pattern;
    auto* values = M.valuePtr();
    std::fill_n(values, M.nonZeros(), 0.0);
    std::size_t pos = 0;
    entries([&](std::size_t, std::size_t, double value) { values[slots_[pos++]] += value; });
}

Eigen::MatrixXd ColHeatSystem::assemble_ddm_step(const Eigen::VectorXd& T, double dt,
                                                 const Eigen::MatrixXd& previous,
                                                 const Eigen::VectorXd& dq_deta,
                                                 CscMatrix& matrix) const {
    if (!(dt > 0.0) || !std::isfinite(dt) || previous.rows() != size() ||
        previous.cols() != dq_deta.size() || dq_deta.size() == 0 || rho_c_.empty())
        throw std::invalid_argument("Invalid BDF1 sensitivity dimensions, capacity or timestep");
    const double alpha = 1.0 / dt;
    const Eigen::VectorXd basal = assemble_ddm_matrix(T, alpha, matrix);
    Eigen::MatrixXd rhs(size(), previous.cols());
    for (const auto& cell : grid_->cells) {
        const auto i = cell.index;
        rhs.row(i) =
            alpha * areas_[i] * rho_c_[i] * previous.row(i) + basal[i] * dq_deta.transpose();
    }
    return rhs;
}

Eigen::VectorXd ColHeatSystem::assemble_ddm_matrix(const Eigen::VectorXd& T, double alpha,
                                                   CscMatrix& matrix) const {
    // Picard matrix freezes coefficients at T; use Newton matrix for exact derivatives.
    assemble_sparse_matrix(T, alpha, matrix);

    Eigen::VectorXd basal(size());
    basal.setZero();
    for (const auto cell : grid_->bottom_cells)
        basal[cell] += grid_->cells[cell].width();

    for (const auto& f : interior_) {
        const double slope = f.basal_derivative();
        basal[f.cells[0]] -= slope;
        basal[f.cells[1]] += slope;
    }
    for (const auto& f : surface_)
        basal[f.cells[0]] -= f.basal_derivative();
    return basal;
}

void ColHeatSystem::add_accumulation_residual(const Eigen::VectorXd& dT_dt,
                                              Eigen::VectorXd& r) const {
    if (rho_c_.empty()) {
        return;
    }
    for (const auto& cell : grid_->cells) {
        const auto i = cell.index;
        r[i] += areas_[i] * rho_c_[i] * dT_dt[i];
    }
}
