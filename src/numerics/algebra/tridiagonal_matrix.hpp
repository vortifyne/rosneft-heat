#pragma once

#include <Eigen/Core>
#include <span>
#include <stdexcept>
#include <vector>

// Fixed band: lower[i] = A(i+1,i), upper[i] = A(i,i+1).
class TridiagonalMatrix {
public:
    using Index = Eigen::Index;

    Index rows() const noexcept {
        return static_cast<Index>(diagonal_.size());
    }

    std::span<double> lower() noexcept {
        return lower_;
    }
    std::span<double> diagonal() noexcept {
        return diagonal_;
    }
    std::span<double> upper() noexcept {
        return upper_;
    }
    std::span<const double> lower() const noexcept {
        return lower_;
    }
    std::span<const double> diagonal() const noexcept {
        return diagonal_;
    }
    std::span<const double> upper() const noexcept {
        return upper_;
    }

    void resize(Index n) {
        if (n < 0)
            throw std::invalid_argument("Tridiagonal matrix size must be nonnegative");
        diagonal_.resize(n);
        lower_.resize(n > 0 ? n - 1 : 0);
        upper_.resize(lower_.size());
    }
    Eigen::VectorXd operator*(const Eigen::VectorXd& x) const {
        Eigen::VectorXd result(rows());
        for (Index i = 0; i < rows(); ++i)
            result[i] = diagonal_[i] * x[i];
        for (Index i = 0; i + 1 < rows(); ++i) {
            result[i] += upper_[i] * x[i + 1];
            result[i + 1] += lower_[i] * x[i];
        }
        return result;
    }

private:
    std::vector<double> lower_, diagonal_, upper_;
};
