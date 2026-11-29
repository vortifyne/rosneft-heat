#include "basin/discretization/col_heat_system.hpp"
#include "basin/geometry/basin_geometry.hpp"

#include <gtest/gtest.h>
#include <vector>

TEST(ColHeatSystem, KeepsZeroMpfaEntriesForAlignedCenters) {
    const BasinGeometry geometry{
        .x = {0.0, 1.0, 2.0}, .z = {{0.0, 0.0, 0.0}, {2.0, 2.0, 2.0}}, .layers = {{1, 0.0, 2.0}}};
    const auto grid = make_col_grid(geometry, geometry.x, 1.0);
    const std::vector<double> lambda(grid.cells.size(), 2.0), source(grid.cells.size(), 0.0);
    const ColHeatSystem system(
        grid, lambda, source,
        {.T_surf = [](Point2D) { return 300.0; }, .q_basal = [](Point2D) { return 0.0; }});
    const Eigen::VectorXd T = Eigen::VectorXd::Constant(system.size(), 300.0);
    Matrix matrix = CsrMatrix{};
    system.assemble_matrix(T, matrix);

    const auto& csr = std::get<CsrMatrix>(matrix);
    for (std::size_t column : {0U, 1U}) {
        const auto row = grid.columns[column].back();
        const auto neighbour = static_cast<Eigen::Index>(grid.columns[1 - column].front());
        CsrMatrix::InnerIterator entry(csr, row);
        while (entry && entry.col() < neighbour)
            ++entry;
        ASSERT_TRUE(entry);
        EXPECT_EQ(entry.col(), neighbour);
        EXPECT_DOUBLE_EQ(entry.value(), 0.0);
    }
}
