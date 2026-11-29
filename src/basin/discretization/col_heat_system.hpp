#pragma once

#include "basin/discretization/col_flux.hpp"
#include "basin/physics/thermal_properties.hpp"
#include "numerics/nonlinear/nonlinear_system.hpp"
#include "numerics/time/semi_discrete_system.hpp"
#include "numerics/timing.hpp"

#include <span>

class ColHeatSystem final : public SemiDiscreteSystem, public NonlinearSystem {
public:
    ColHeatSystem(const ColGrid& grid, std::span<const double> lambda, std::span<const double> A,
                  HeatBoundaryData bc, std::span<const double> rho_c = {});

    // Material identities are fixed for an epoch, porosity and geometry for a step.
    // The caller keeps the supplied material arrays alive during assembly.
    ColHeatSystem(const ColGrid& grid, std::span<const double> phi,
                  std::span<const LithotypeProperties* const> lithotypes, FluidProperties fluid,
                  HeatBoundaryData bc);

    [[nodiscard]] Eigen::Index size() const noexcept;

    bool has_fixed_matrix_pattern() const noexcept override {
        return true;
    }

    [[nodiscard]] const AssemblyTimings& property_timings() const noexcept {
        return property_timings_;
    }

    void assemble_residual(const Eigen::VectorXd& T, Eigen::VectorXd& r) const override;
    void assemble_matrix(const Eigen::VectorXd& T, Matrix& M) const;

    // Assemble K + alpha*M at T and return the basal forcing -dR/dq.
    [[nodiscard]] Eigen::VectorXd assemble_ddm_matrix(const Eigen::VectorXd& T, double alpha,
                                                      CscMatrix& matrix) const;
    [[nodiscard]] Eigen::MatrixXd assemble_ddm_step(const Eigen::VectorXd& T, double dt,
                                                    const Eigen::MatrixXd& previous,
                                                    const Eigen::VectorXd& dq_deta,
                                                    CscMatrix& matrix) const;

    void interpolate_horizontal_temperature(const Eigen::VectorXd& T,
                                            const HeatBoundaryData& boundaries,
                                            std::span<double> node_T) const;

    [[nodiscard]] Eigen::MatrixXd
    horizontal_face_sensitivities(const Eigen::VectorXd& T, const Eigen::MatrixXd& cell_S,
                                  const Eigen::VectorXd& dq_deta) const;

    void assemble_residual(double t, const Eigen::VectorXd& T, const Eigen::VectorXd& dT_dt,
                           Eigen::VectorXd& r) const override;
    void assemble_matrix(NonlinearMethod method, double t, const Eigen::VectorXd& T,
                         const Eigen::VectorXd& dT_dt, double alpha, Matrix& M) const override;

private:
    void assemble_picard_matrix(const Eigen::VectorXd& T, Matrix& M) const override {
        assemble_matrix(T, M);
    }
    void assemble_newton_matrix(const Eigen::VectorXd& T, Matrix& M) const override;

    void update_coefficients(const Eigen::VectorXd& T, double& property_s) const;
    void prepare_faces();
    void add_accumulation_residual(const Eigen::VectorXd& dT_dt, Eigen::VectorXd& r) const;
    void assemble_matrix(const Eigen::VectorXd& T, double alpha, Matrix& M) const;
    template <class Sparse>
    void assemble_sparse_matrix(const Eigen::VectorXd& T, double alpha, Sparse& M) const;

    const ColGrid* grid_ = nullptr;
    std::span<const double> phi_;
    std::span<const LithotypeProperties* const> lithotypes_;
    FluidProperties fluid_{};
    mutable std::vector<double> lambda_;
    mutable std::vector<double> A_;
    mutable std::vector<double> rho_c_;
    HeatBoundaryData bc_;
    mutable std::vector<ConductiveFace> interior_, surface_;
    mutable std::vector<VerticalFactors> vertical_;
    std::vector<double> areas_;
    mutable Eigen::VectorXd cached_T_;
    mutable bool coefficients_ready_ = false;
    mutable Matrix pattern_;
    mutable std::vector<CsrMatrix::StorageIndex> slots_;
    mutable AssemblyTimings property_timings_;
};
