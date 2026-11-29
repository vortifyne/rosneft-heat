#include "numerics/time/bdf1.hpp"

#include <cmath>
#include <stdexcept>

namespace {

class Bdf1System final : public NonlinearSystem {
public:
    Bdf1System(const SemiDiscreteSystem& system, const Eigen::VectorXd& previous, double alpha)
        : system_(system), previous_(previous), alpha_(alpha) {}

    void assemble_residual(const Eigen::VectorXd& T, Eigen::VectorXd& r) const override {
        system_.assemble_residual(T, (T - previous_) * alpha_, r);
    }

    void assemble_matrix(const Eigen::VectorXd& T, Matrix& A) const override {
        system_.assemble_matrix(T, alpha_, A);
    }

private:
    const SemiDiscreteSystem& system_;
    const Eigen::VectorXd& previous_;
    double alpha_;
};

} // namespace

NonlinearSolveResult advance_bdf1(const SemiDiscreteSystem& system, double dt, Eigen::VectorXd& T,
                                  NonlinearSolver& solver, const NonlinearSolveRequest& nonlinear,
                                  const LinearSolveRequest& linear) {
    if (!(dt > 0.0) || !std::isfinite(dt) || !std::isfinite(1.0 / dt))
        throw std::invalid_argument("Invalid BDF1 timestep");
    Eigen::VectorXd next = T;
    const auto result = solver.solve(Bdf1System(system, T, 1.0 / dt), next, nonlinear, linear);
    if (result.converged())
        T.swap(next);
    return result;
}
