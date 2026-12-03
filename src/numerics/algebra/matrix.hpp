#pragma once

#include "numerics/algebra/tridiagonal_matrix.hpp"

#include <Eigen/SparseCore>
#include <variant>

using CsrMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;
using CscMatrix = Eigen::SparseMatrix<double, Eigen::ColMajor>;
using Matrix = std::variant<CsrMatrix, CscMatrix, TridiagonalMatrix>;
