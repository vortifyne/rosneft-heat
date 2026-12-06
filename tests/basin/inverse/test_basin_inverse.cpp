#include "basin/basin_snapshot.hpp"
#include "basin/inverse/basin_inverse_solver.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <vector>

namespace {

void write_file(const std::filesystem::path& path, const char* text) {
    std::ofstream(path) << text;
}

std::filesystem::path small_problem() {
    const auto path = std::filesystem::temp_directory_path() /
                      ("basin-inverse-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(path);
    write_file(path / "configurations.csv", "age_ma\n20\n10\n0\n");
    write_file(
        path / "layers.csv",
        "age_ma,layer_id,layer_name,x,z_top,z_bottom,lithotype,porosity_top,porosity_bottom\n"
        "20,1,rock,0,0,2000,1,0.1,0.1\n20,1,rock,2000,0,2000,1,0.1,0.1\n"
        "10,1,rock,0,0,2000,1,0.1,0.1\n10,1,rock,2000,0,2000,1,0.1,0.1\n"
        "0,1,rock,0,0,2000,1,0.1,0.1\n0,1,rock,2000,0,2000,1,0.1,0.1\n");
    write_file(path / "boundaries.csv",
               "age_ma,kind,x,value_si\n"
               "20,surface_temperature,0,283.15\n20,surface_temperature,2000,283.15\n"
               "10,surface_temperature,0,283.15\n10,surface_temperature,2000,283.15\n"
               "0,surface_temperature,0,283.15\n0,surface_temperature,2000,283.15\n");
    write_file(path / "lithotypes.csv",
               "code,name,solid_density,conductivity_20,specific_heat_20,heat_production\n"
               "1,rock,2600,2.5,900,0\n");
    write_file(path / "kinetics.csv", "preexponential,activation_energy,weight,gas_constant\n"
                                      "1e13,190000,0.4,8.314\n1e13,210000,0.6,8.314\n");
    return path;
}

BasinForwardSettings small_settings() {
    return {.dx = 1000.0, .dz = 200.0, .dt_ma = 2.5};
}

} // namespace

class BasinInverseSolver : public testing::TestWithParam<PreconditionerType> {};

TEST_P(BasinInverseSolver, RecoversKnownFluxHistoryFromSyntheticTemperatureAndReflectance) {
    const auto path = small_problem();
    auto settings = small_settings();
    settings.linear_solver.preconditioner = GetParam();
    BasinForwardSolver forward(BasinInput::read(path), settings);
    const Eigen::VectorXd known = Eigen::Vector2d(0.09, 0.06);
    forward.set_parameters(BasinParameterSpace({20, 0}, known));
    forward.set_intermediate_snapshots(false);
    std::vector<BasinObservation> points;
    (void)forward.solve([&](const BasinSnapshot& snapshot) {
        for (const auto index : snapshot.grid.top_cells) {
            const auto& cell = snapshot.grid.cells[index];
            points.push_back({.kind = BasinObservable::temperature,
                              .well = "surface",
                              .x = cell.center().x,
                              .z = cell.z_top,
                              .value = 283.15,
                              .error = 0.2});
        }
        for (const auto& cell : snapshot.grid.cells) {
            const auto center = cell.center();
            points.push_back({.kind = BasinObservable::temperature,
                              .well = "synthetic",
                              .x = center.x,
                              .z = center.z,
                              .value = snapshot.T[cell.index],
                              .error = 0.02 * (snapshot.T[cell.index] - 273.15)});
            const auto node = cell.maturity_top;
            const double Ro = 0.5 * (snapshot.Ro[node] + snapshot.Ro[node + 1]);
            points.push_back({.kind = BasinObservable::reflectance,
                              .well = "synthetic",
                              .x = center.x,
                              .z = center.z,
                              .value = Ro,
                              .error = 0.02 * Ro});
        }
    });
    BasinObjective objective(std::move(forward), BasinObservationData(std::move(points)));
    BasinInverseSolveRequest request{.initial_parameters = Eigen::VectorXd::Constant(2, 0.075)};
    request.optimization = {
        .gatol = 1e-10, .grtol = 1e-10, .gttol = 1e-10, .maxiter = 100, .maxfev = 400};
    int evaluations = 0;
    int last_iteration = 0;
    const auto result = solve_basin_inverse(
        objective, request, [&](int iteration, int evaluation, const Eigen::VectorXd&,
                                const Eigen::VectorXd& r, bool) {
            EXPECT_GE(iteration, last_iteration);
            last_iteration = iteration;
            EXPECT_EQ(evaluation, ++evaluations);
            EXPECT_EQ(r.size(), objective.observations().size());
        });
    const auto& found = result.parameters;
    EXPECT_LT((found - known).lpNorm<Eigen::Infinity>(), 5e-4);
    EXPECT_LT(result.residuals.lpNorm<Eigen::Infinity>(), 1e-3);
    EXPECT_EQ(evaluations, result.function_evaluations);
    EXPECT_GT(last_iteration, 0);
    EXPECT_LE(last_iteration, result.iterations);
    EXPECT_LE(evaluations, 401);
    for (Eigen::Index i = 1; i < found.size(); ++i)
        EXPECT_LE(found[i], found[i - 1]);
    std::filesystem::remove_all(path);
}

INSTANTIATE_TEST_SUITE_P(Preconditioners, BasinInverseSolver,
                         testing::Values(PreconditionerType::ilu, PreconditionerType::gamg));
