#include "numerics/linear/fgmres.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

struct HessenbergQR {
    explicit HessenbergQR(int m) : H(m + 1, m), cosine(m), sine(m), rhs(m + 1) {}

    double rotate_column(int j) {
        auto h = H.col(j);
        for (int i = 0; i < j; ++i) {
            const double upper = h[i], lower = h[i + 1];
            h[i] = cosine[i] * upper + sine[i] * lower;
            h[i + 1] = -sine[i] * upper + cosine[i] * lower;
        }
        const double diagonal = std::hypot(h[j], h[j + 1]);
        if (diagonal == 0.0 || !std::isfinite(diagonal))
            return diagonal;
        cosine[j] = h[j] / diagonal;
        sine[j] = h[j + 1] / diagonal;
        h[j] = diagonal;
        h[j + 1] = 0.0;
        rhs[j + 1] = -sine[j] * rhs[j];
        rhs[j] *= cosine[j];
        return diagonal;
    }

    void back_substitute(int k) {
        for (int j = k - 1; j >= 0; --j) {
            rhs[j] /= H(j, j);
            rhs.head(j) -= H.col(j).head(j) * rhs[j];
        }
    }

    Eigen::MatrixXd H;
    Eigen::VectorXd cosine, sine, rhs;
};

} // namespace

LinearSolveResult FGMRES::solve(const Matrix& A, const Eigen::VectorXd& b, Eigen::VectorXd& x,
                                const LinearSolveRequest& request) {
    const auto n = b.size();
    const auto* csr = std::get_if<CsrMatrix>(&A);
    if (n == 0 || !csr || csr->rows() != n || csr->cols() != n || x.size() != n || !x.allFinite() ||
        request.maxiter < 0 || request.restart <= 0 || !std::isfinite(request.rtol) ||
        request.rtol < 0 || !std::isfinite(request.atol) || request.atol < 0) {
        return {LinearSolveStatus::invalid_input, 0, std::numeric_limits<double>::infinity()};
    }

    const auto& matrix = *csr;
    Eigen::VectorXd solution = x;
    Eigen::VectorXd residual = b - matrix * solution;
    double beta = residual.norm();
    const double tolerance = std::max(request.atol, request.rtol * b.norm());

    const int m = static_cast<int>(std::min<decltype(n)>({request.restart, n, request.maxiter}));
    Eigen::MatrixXd V(n, m + 1), Z(n, m);
    HessenbergQR qr(m);
    auto& H = qr.H;
    Eigen::VectorXd w(n);

    LinearTimings timings;
    if (pc_ && request.update_preconditioner && beta > tolerance && m > 0) {
        const auto start = Clock::now();
        try {
            pc_->setup(matrix);
        } catch (const std::runtime_error&) {
            timings.setup_s = elapsed_seconds(start);
            return {LinearSolveStatus::factorization_failed, 0, beta, timings};
        }
        timings.setup_s = elapsed_seconds(start);
        timings.pc_updates = 1;
    }
    const auto start = Clock::now();
    int iterations = 0;
    while (beta > tolerance && iterations < request.maxiter) {
        V.col(0) = residual / beta;
        qr.rhs[0] = beta;
        int k = 0;
        for (int j = 0; j < m && iterations < request.maxiter; ++j) {
            ++iterations;
            if (pc_) {
                try {
                    pc_->apply(matrix, V.col(j), Z.col(j));
                } catch (const std::runtime_error&) {
                    timings.solve_s = elapsed_seconds(start);
                    return {LinearSolveStatus::factorization_failed, iterations, beta, timings};
                }
            } else {
                Z.col(j) = V.col(j);
            }
            w = matrix * Z.col(j);

            for (int i = 0; i <= j; ++i) {
                H(i, j) = V.col(i).dot(w);
                w -= H(i, j) * V.col(i);
            }
            const double next_norm = w.norm();
            H(j + 1, j) = next_norm;

            const double diagonal = qr.rotate_column(j);
            if (!std::isfinite(diagonal)) {
                timings.solve_s = elapsed_seconds(start);
                return {LinearSolveStatus::nonfinite_solution, iterations, beta, timings};
            }
            if (diagonal == 0.0)
                break;
            k = j + 1;
            if (std::abs(qr.rhs[k]) <= tolerance || next_norm == 0.0)
                break;
            V.col(j + 1) = w / next_norm;
        }

        if (k == 0) {
            timings.solve_s = elapsed_seconds(start);
            return {LinearSolveStatus::solve_failed, iterations, beta, timings};
        }
        qr.back_substitute(k);
        solution += Z.leftCols(k) * qr.rhs.head(k);
        residual = b - matrix * solution;
        beta = residual.norm();
    }

    timings.solve_s = elapsed_seconds(start);
    if (!std::isfinite(beta)) {
        return {LinearSolveStatus::nonfinite_solution, iterations, beta, timings};
    }
    if (beta > tolerance) {
        return {LinearSolveStatus::maxiter, iterations, beta, timings};
    }
    x.swap(solution);
    return {LinearSolveStatus::converged, iterations, beta, timings};
}
