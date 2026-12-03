#include "basin/geometry/basin_geometry.hpp"
#include "basin/mesh/col_field_transfer.hpp"
#include "basin/mesh/col_grid.hpp"
#include "basin/physics/easy_ro.hpp"

#include <array>
#include <gtest/gtest.h>
#include <vector>

TEST(ColFieldTransfer, SurvivingSidesKeepIndependentHistoriesAfterLayerDisappears) {
    const BasinGeometry geometry{.x = {0.0, 1.0},
                                 .z = {{0.0, 0.0}, {1.0, 1.0}, {2.0, 2.0}, {3.0, 3.0}},
                                 .layers = {{7, 0.0, 2.0}, {5, 0.0, 2.0}, {2, 0.0, 2.0}}};
    const auto source = make_col_grid(geometry, geometry.x, 2.0);
    auto collapsed = geometry;
    collapsed.z[1] = collapsed.z[2] = {1.5, 1.5};
    const auto target = make_col_grid(collapsed, collapsed.x, 2.0);
    ASSERT_EQ(source.cells.size(), 3);
    ASSERT_EQ(target.cells.size(), 2);
    const std::array histories{1.0, 2.0, 10.0, 20.0, 3.0, 4.0};
    ASSERT_EQ(source.maturity_node_count, histories.size());
    auto next = interpolate_reaction_integrals(source, target, histories, 1, -1);
    ASSERT_EQ(next, (std::vector{1.0, 2.0, 3.0, 4.0}));

    const EasyRoModel model({.A = 1.0e13, .Rg = 8.314, .E = {142351.2}, .f = {0.03}});
    const std::array T{450.0, 450.0, 450.0, 450.0};
    model.advance(T, T, 0.0, 1.0e6, std::array{0.0, 0.0, 0.0, 0.0}, next);
    EXPECT_GT(next[1], 2.0);
    EXPECT_GT(next[2], 3.0);
    EXPECT_NEAR(next[2] - next[1], 1.0, 1e-12);
}
