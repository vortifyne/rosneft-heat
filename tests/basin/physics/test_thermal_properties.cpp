#include "basin/physics/thermal_properties.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>

namespace {

constexpr FluidProperties kFluid{
    .lambda = 0.7,
    .rho = 1040.0,
    .c = 4184.0,
};

struct ReferenceCase {
    int code;
    double rho_s;
    double lambda20;
    double c20;
    double A_s;
    double T;
    double phi;
    double lambda_s;
    double c_s;
    double effective_conductivity;
    double rho_c;
    double effective_heat_production;
};

// Conductivities use the organizer's Sekiguchi coefficients after mixing the phases.
constexpr std::array kReferenceCases = {
    ReferenceCase{1001, 2200, 6.5, 862.5, 1.2399999999999999e-08, 273.14999999999998, 0,
                  6.925772000220392, 821.96249999999998, 6.925772000220392, 1808317.5,
                  1.2399999999999999e-08},
    ReferenceCase{1001, 2200, 6.5, 862.5, 1.2399999999999999e-08, 373.14999999999998,
                  0.20000000000000001, 5.2519417731748632, 996.05036249999978, 3.5403685023418712,
                  2623320.6379999993, 9.9199999999999988e-09},
    ReferenceCase{1001, 2200, 6.5, 862.5, 1.2399999999999999e-08, 473.14999999999998,
                  0.40000000000000002, 4.2856377965976966, 1127.3979000000002, 2.2731643145613911,
                  3228709.2280000001, 7.4399999999999991e-09},
    ReferenceCase{1002, 2790, 4.2000000000000002, 862.5, 2.9420000000000003e-07, 273.14999999999998,
                  0, 4.4155048208521332, 821.96249999999998, 4.4155048208521332, 2293275.375,
                  2.9420000000000003e-07},
    ReferenceCase{1002, 2790, 4.2000000000000002, 862.5, 2.9420000000000003e-07, 373.14999999999998,
                  0.20000000000000001, 3.5678541949772482, 996.05036249999978, 2.6416601365857568,
                  3093456.4090999993, 2.3536000000000001e-07},
    ReferenceCase{1002, 2790, 4.2000000000000002, 862.5, 2.9420000000000003e-07, 473.14999999999998,
                  0.40000000000000002, 3.0785045839496146, 1127.3979000000002, 1.9506796224512755,
                  3627808.0846000002, 1.7652e-07},
    ReferenceCase{1003, 2720, 3.9500000000000002, 854.10000000000002, 7.0340000000000001e-07,
                  273.14999999999998, 0, 4.1426496926599317, 813.95730000000003, 4.1426496926599317,
                  2213963.8560000001, 7.0340000000000001e-07},
    ReferenceCase{1003, 2720, 3.9500000000000002, 854.10000000000002, 7.0340000000000001e-07,
                  373.14999999999998, 0.20000000000000001, 3.3848011973470729, 986.34969809999984,
                  2.5386980657989904, 3016568.9430655995, 5.6271999999999995e-07},
    ReferenceCase{1003, 2720, 3.9500000000000002, 854.10000000000002, 7.0340000000000001e-07,
                  473.14999999999998, 0.40000000000000002, 2.9472944521400404, 1116.4180248,
                  1.9117621213514215, 3562538.2164735999, 4.2203999999999999e-07},
    ReferenceCase{1004, 2700, 1.6399999999999999, 862.5, 2.0341999999999995e-06, 273.14999999999998,
                  0, 1.6214683081639829, 821.96249999999998, 1.6214683081639829, 2219298.75,
                  2.0341999999999995e-06},
    ReferenceCase{1004, 2700, 1.6399999999999999, 862.5, 2.0341999999999995e-06, 373.14999999999998,
                  0.20000000000000001, 1.6933914992442503, 996.05036249999978, 1.5053820955988664,
                  3021740.7829999994, 1.6273599999999998e-06},
    ReferenceCase{1004, 2700, 1.6399999999999999, 862.5, 2.0341999999999995e-06, 473.14999999999998,
                  0.40000000000000002, 1.7349128342195752, 1127.3979000000002, 1.4864865347534673,
                  3566928.5980000002, 1.2205199999999997e-06},
    ReferenceCase{1005, 2720, 2.0499999999999998, 908.5, 9.6069999999999997e-07, 273.14999999999998,
                  0, 2.0689507183991944, 865.80049999999994, 2.0689507183991944, 2354977.3599999999,
                  9.6069999999999997e-07},
    ReferenceCase{1005, 2720, 2.0499999999999998, 908.5, 9.6069999999999997e-07, 373.14999999999998,
                  0.20000000000000001, 1.9935984153577382, 1049.1730484999998, 1.7033279292368881,
                  3153272.5535359997, 7.6855999999999999e-07},
    ReferenceCase{1005, 2720, 2.0499999999999998, 908.5, 9.6069999999999997e-07, 473.14999999999998,
                  0.40000000000000002, 1.9500974503872768, 1187.5257880000001, 1.5742079858104394,
                  3678586.0860160002, 5.7641999999999992e-07},
};

void expect_near_reference(const double actual, const double expected) {
    const double tolerance = 5.0e-13 * std::max(1.0, std::abs(expected));
    EXPECT_NEAR(actual, expected, tolerance);
}

LithotypeProperties lithotype_from(const ReferenceCase& reference) {
    return {
        .code = reference.code,
        .rho_s = reference.rho_s,
        .lambda20 = reference.lambda20,
        .c20 = reference.c20,
        .A_s = reference.A_s,
    };
}

} // namespace

TEST(ThermalProperties, MatchesReferenceValuesForAllLithotypes) {
    for (const ReferenceCase& reference : kReferenceCases) {
        const LithotypeProperties lithotype = lithotype_from(reference);
        expect_near_reference(sekiguchi_conductivity(reference.T, lithotype.lambda20),
                              reference.lambda_s);
        expect_near_reference(waples_heat_capacity(reference.T, lithotype.c20), reference.c_s);

        const ThermalProperties effective =
            thermal_properties(reference.T, reference.phi, lithotype, kFluid);
        expect_near_reference(effective.lambda, reference.effective_conductivity);
        expect_near_reference(effective.rho_c, reference.rho_c);
        expect_near_reference(effective.A, reference.effective_heat_production);
    }
}

TEST(ThermalProperties, EvaluatesPreallocatedCellFields) {
    const std::array lithotypes = {lithotype_from(kReferenceCases[0]),
                                   lithotype_from(kReferenceCases[4]),
                                   lithotype_from(kReferenceCases[8])};
    const std::array<const LithotypeProperties*, 3> cell_lithotypes = {
        &lithotypes[0], &lithotypes[1], &lithotypes[2]};
    const std::array T = {kReferenceCases[0].T, kReferenceCases[4].T, kReferenceCases[8].T};
    const std::array phi = {kReferenceCases[0].phi, kReferenceCases[4].phi, kReferenceCases[8].phi};
    std::array<double, 3> lambda{};
    std::array<double, 3> rho_c{};
    std::array<double, 3> A{};

    update_thermal_fields(T, phi, cell_lithotypes, kFluid, lambda, rho_c, A);

    const std::array references = {kReferenceCases[0], kReferenceCases[4], kReferenceCases[8]};
    for (std::size_t index = 0; index < references.size(); ++index) {
        expect_near_reference(lambda[index], references[index].effective_conductivity);
        expect_near_reference(rho_c[index], references[index].rho_c);
        expect_near_reference(A[index], references[index].effective_heat_production);
    }
}
