#include "numerics/optimization/gauss_newton_optimizer.hpp"

#include "numerics/linear/petsc_linear_utils.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <petsctao.h>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using petsc_linear::PetscHandle;

constexpr double kQpTolerance = 1e-8;

struct QuadraticModel {
    Mat hessian;
    Vec gradient;
    Mat order;
    Vec gaps;
};

PetscErrorCode objective_gradient(Tao, Vec step, PetscReal* objective, Vec gradient, void* context) {
    const auto& model = *static_cast<const QuadraticModel*>(context);
    PetscScalar linear, quadratic;
    PetscCall(MatMult(model.hessian, step, gradient));
    PetscCall(VecDot(step, gradient, &quadratic));
    PetscCall(VecDot(step, model.gradient, &linear));
    *objective = PetscRealPart(0.5 * quadratic + linear);
    PetscCall(VecAXPY(gradient, 1.0, model.gradient));
    return PETSC_SUCCESS;
}

PetscErrorCode inequalities(Tao, Vec step, Vec values, void* context) {
    const auto& model = *static_cast<const QuadraticModel*>(context);
    PetscCall(MatMult(model.order, step, values));
    PetscCall(VecAXPY(values, 1.0, model.gaps));
    return PETSC_SUCCESS;
}

PetscErrorCode constant_matrix(Tao, Vec, Mat, Mat, void*) {
    return PETSC_SUCCESS;
}

PetscErrorCode qp_step(const Eigen::MatrixXd& H, Eigen::VectorXd& g, const Eigen::VectorXd& p,
                       double minimum, double maximum, Eigen::VectorXd& step,
                       TaoConvergedReason& reason) {
    const auto n = static_cast<PetscInt>(p.size());
    const auto comm = PETSC_COMM_SELF;
    Eigen::VectorXd differences(n + 1);
    differences[0] = maximum - p[0];
    differences.segment(1, n - 1) = p.head(n - 1) - p.tail(n - 1);
    differences[n] = p[n - 1] - minimum;
    Eigen::VectorXd lo = Eigen::VectorXd::Constant(n, PETSC_NINFINITY);
    Eigen::VectorXd hi = Eigen::VectorXd::Constant(n, PETSC_INFINITY);
    PetscHandle<Mat, MatDestroy> hessian, order;
    PetscHandle<Vec, VecDestroy> x, gradient, lower, upper, gaps, constraints;
    std::vector<PetscInt> indices(static_cast<std::size_t>(n));
    std::iota(indices.begin(), indices.end(), PetscInt{0});
    PetscCall(MatCreateSeqAIJ(comm, n, n, n, nullptr, hessian.out()));
    PetscCall(MatSetOption(hessian.get(), MAT_ROW_ORIENTED, PETSC_FALSE));
    PetscCall(MatSetValues(hessian.get(), n, indices.data(), n, indices.data(), H.data(), INSERT_VALUES));
    PetscCall(MatAssemblyBegin(hessian.get(), MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(hessian.get(), MAT_FINAL_ASSEMBLY));

    PetscCall(MatCreateSeqAIJ(comm, n + 1, n, 2, nullptr, order.out()));
    PetscCall(MatSetValue(order.get(), 0, 0, -1.0, INSERT_VALUES));
    for (PetscInt i = 1; i < n; ++i) {
        const PetscScalar coefficients[] = {1.0, -1.0};
        PetscCall(MatSetValues(order.get(), 1, &i, 2, indices.data() + i - 1, coefficients, INSERT_VALUES));
    }
    PetscCall(MatSetValue(order.get(), n, n - 1, 1.0, INSERT_VALUES));
    PetscCall(MatAssemblyBegin(order.get(), MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(order.get(), MAT_FINAL_ASSEMBLY));

    PetscCall(VecCreateSeqWithArray(comm, 1, n + 1, differences.data(), gaps.out()));
    PetscCall(VecCreateSeq(comm, n + 1, constraints.out()));
    PetscCall(VecCreateSeqWithArray(comm, 1, n, step.data(), x.out()));
    PetscCall(VecCreateSeqWithArray(comm, 1, n, g.data(), gradient.out()));
    PetscCall(VecCreateSeqWithArray(comm, 1, n, lo.data(), lower.out()));
    PetscCall(VecCreateSeqWithArray(comm, 1, n, hi.data(), upper.out()));

    QuadraticModel model{hessian.get(), gradient.get(), order.get(), gaps.get()};
    PetscHandle<Tao, TaoDestroy> tao;
    PetscCall(TaoCreate(comm, tao.out()));
    PetscCall(TaoSetType(tao.get(), TAOPDIPM));
    PetscCall(TaoSetSolution(tao.get(), x.get()));
    PetscCall(TaoSetVariableBounds(tao.get(), lower.get(), upper.get()));
    PetscCall(TaoSetObjectiveAndGradient(tao.get(), nullptr, objective_gradient, &model));
    PetscCall(TaoSetHessian(tao.get(), hessian.get(), hessian.get(), constant_matrix, nullptr));
    PetscCall(TaoSetInequalityConstraintsRoutine(tao.get(), constraints.get(), inequalities, &model));
    PetscCall(TaoSetJacobianInequalityRoutine(tao.get(), order.get(), order.get(), constant_matrix, nullptr));
    PetscCall(TaoSetTolerances(tao.get(), kQpTolerance, 0.0, 0.0));
    PetscCall(TaoSetConstraintTolerances(tao.get(), kQpTolerance, 0.0));

#if defined(PETSC_HAVE_MUMPS)
    KSP ksp;
    PC pc;
    PetscCall(TaoGetKSP(tao.get(), &ksp));
    PetscCall(KSPGetPC(ksp, &pc));
    PetscCall(KSPSetType(ksp, KSPPREONLY));
    PetscCall(PCSetType(pc, PCLU));
    PetscCall(PCFactorSetMatSolverType(pc, MATSOLVERMUMPS));
#endif
    PetscCall(TaoSolve(tao.get()));
    PetscCall(TaoGetConvergedReason(tao.get(), &reason));
    return PETSC_SUCCESS;
}
} // namespace

LeastSquaresSolveResult GaussNewtonOptimizer::solve(const BoundedLeastSquaresProblem& problem,
                                                    const Eigen::VectorXd& initial,
                                                    const LeastSquaresSolveRequest& request,
                                                    const LeastSquaresObserver& observe) {
    problem.validate(initial);
    request.validate();
    const double minimum = problem.lower_bounds[0];
    const double maximum = problem.upper_bounds[0];
    if (initial.size() < 2 || initial.size() >= std::numeric_limits<PetscInt>::max() ||
        (problem.lower_bounds.array() != minimum).any() ||
        (problem.upper_bounds.array() != maximum).any() ||
        !std::is_sorted(initial.data(), initial.data() + initial.size(), std::greater<>{}))
        throw std::invalid_argument("Expected nonincreasing parameters with common bounds");

    Eigen::VectorXd x = initial;
    Eigen::MatrixXd J;
    for (int iteration = 0;; ++iteration) {
        auto [r, within_errors] = problem.evaluate(x, request.residual_tolerance, &J);
        if (r.size() != problem.residual_count || J.rows() != r.size() || J.cols() != x.size())
            throw std::runtime_error("Invalid residual or Jacobian dimensions");
        const double objective = least_squares_objective(r);
        if (!std::isfinite(objective) || !J.allFinite())
            throw std::runtime_error("Non-finite least-squares evaluation");
        const int evaluations = iteration + 1;
        if (observe)
            observe(iteration, evaluations, x, r, true);
        const auto finish = [&](LeastSquaresStatus status) {
            return LeastSquaresSolveResult{status,    std::move(x), std::move(r),
                                           objective, iteration,    evaluations};
        };
        if (within_errors)
            return finish(LeastSquaresStatus::within_errors);
        if (iteration >= request.maxiter || evaluations >= request.maxfev)
            return finish(LeastSquaresStatus::limit_reached);

        Eigen::VectorXd g = J.transpose() * r;
        const Eigen::MatrixXd H = J.transpose() * J;
        if (!g.allFinite() || !H.allFinite())
            return finish(LeastSquaresStatus::failed);
        Eigen::VectorXd step = Eigen::VectorXd::Zero(x.size());
        TaoConvergedReason reason;
        if (qp_step(H, g, x, minimum, maximum, step, reason) != PETSC_SUCCESS || reason <= 0)
            return finish(LeastSquaresStatus::failed);

        Eigen::VectorXd next = x + step;
        if (!next.allFinite())
            return finish(LeastSquaresStatus::failed);
        double upper = maximum;
        for (Eigen::Index i = 0; i < next.size(); ++i) {
            const double feasible = std::clamp(next[i], minimum, upper);
            if (std::abs(next[i] - feasible) > kQpTolerance)
                return finish(LeastSquaresStatus::failed);
            upper = next[i] = feasible;
        }
        x.swap(next);
    }
}
