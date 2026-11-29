#include "basin/postprocessing/energy_rates.hpp"

#include "basin/discretization/col_flux.hpp"
#include "basin/mesh/col_grid.hpp"

#include <cstddef>

EnergyRates energy_rates(const ColGrid& grid, std::span<const double> T,
                         std::span<const double> lambda, std::span<const double> A,
                         const HeatBoundaryData& bc) {
    EnergyRates result;
    std::vector<VerticalFactors> vertical;
    update_vertical_factors(grid, lambda, vertical);
    for (const auto& face : grid.surface_vertical_faces) {
        ConductiveFace flux(grid, face);
        flux.update(lambda, vertical);
        result.surface_outflow += flux.flux(T, bc);
    }
    for (const std::size_t cell_index : grid.top_cells) {
        const ColCell& cell = grid.cells[cell_index];
        const double transmissibility = lambda[cell_index] * cell.width() / (0.5 * cell.height());
        result.surface_outflow +=
            transmissibility * (T[cell_index] - bc.T_surf({cell.center().x, cell.z_top}));
    }
    for (const std::size_t cell_index : grid.bottom_cells) {
        const ColCell& cell = grid.cells[cell_index];
        result.basal_inflow += bc.q_basal({cell.center().x, cell.z_bottom}) * cell.width();
    }
    for (const ColCell& cell : grid.cells) {
        result.source += A[cell.index] * cell.area();
    }
    return result;
}
