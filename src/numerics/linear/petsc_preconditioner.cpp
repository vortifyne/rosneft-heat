#include "numerics/linear/petsc_preconditioner.hpp"

#include "numerics/linear/petsc_linear_utils.hpp"

#include <petscpc.h>

#include <algorithm>
#include <cassert>

using petsc_linear::check;
using petsc_linear::PetscHandle;

namespace {

bool update_matrix(Mat matrix, const CsrMatrix& csr) {
    PetscInt rows = 0;
    const PetscInt* offsets = nullptr;
    const PetscInt* columns = nullptr;
    PetscBool available = PETSC_FALSE;
    check(MatGetRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &rows, &offsets, &columns, &available));
    if (!available)
        return false;
    const auto nnz = csr.nonZeros();
    const bool same_pattern = rows == csr.rows() && offsets[rows] == nnz &&
                              std::equal(offsets, offsets + rows + 1, csr.outerIndexPtr()) &&
                              (nnz == 0 || std::equal(columns, columns + nnz, csr.innerIndexPtr()));
    check(MatRestoreRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &rows, &offsets, &columns, &available));
    if (!same_pattern)
        return false;

    PetscScalar* values = nullptr;
    check(MatSeqAIJGetArrayWrite(matrix, &values));
    std::copy_n(csr.valuePtr(), nnz, values);
    check(MatSeqAIJRestoreArrayWrite(matrix, &values));
    return true;
}

} // namespace

struct PetscPreconditioner::Impl {
    PetscHandle<Mat, MatDestroy> matrix;
    PetscHandle<PC, PCDestroy> pc;
    PetscHandle<Vec, VecDestroy> input;
    PetscHandle<Vec, VecDestroy> output;
    PetscInt size = 0;
};

PetscPreconditioner::PetscPreconditioner(PreconditionerType type, int levels)
    : type_(type), levels_(levels) {}
PetscPreconditioner::~PetscPreconditioner() = default;

void PetscPreconditioner::setup(const CsrMatrix& A) {
    assert(A.isCompressed() && A.rows() == A.cols() && A.rows() > 0);
    try {
        if (!impl_) {
            PetscBool initialized = PETSC_FALSE;
            check(PetscInitialized(&initialized));
            if (!initialized)
                throw std::logic_error("PetscPreconditioner requires an active PETSc session");
            impl_ = std::make_unique<Impl>();
            check(PCCreate(PETSC_COMM_SELF, impl_->pc.out()));
            const auto pc = impl_->pc.get();
            check(PCSetType(pc, type_ == PreconditionerType::gamg ? PCGAMG : PCILU));
            if (type_ == PreconditionerType::ilu) {
                check(PCFactorSetLevels(pc, levels_));
                check(PCSetErrorIfFailure(pc, PETSC_TRUE));
            }
        }
        auto& work = *impl_;
        const auto pc = work.pc.get();
        if (work.size != A.rows()) {
            if (work.size != 0)
                check(PCReset(pc));
            work.matrix.reset();
            work.input.reset();
            work.output.reset();
            work.size = static_cast<PetscInt>(A.rows());
            check(VecCreateSeqWithArray(PETSC_COMM_SELF, 1, work.size, nullptr, work.input.out()));
            check(VecCreateSeqWithArray(PETSC_COMM_SELF, 1, work.size, nullptr, work.output.out()));
        }
        if (!work.matrix.get() || !update_matrix(work.matrix.get(), A)) {
            work.matrix.reset();
            petsc_linear::create_matrix(A, work.matrix.out());
            check(PCSetOperators(pc, work.matrix.get(), work.matrix.get()));
        }
        check(PCSetUp(pc));
        // GAMG's eigenvalue estimate uses a fixed number of Krylov iterations.
        PCFailedReason reason = PC_NOERROR;
        check(PCGetFailedReason(pc, &reason));
        if (reason != PC_NOERROR)
            throw std::runtime_error("PETSc preconditioner setup failed");
    } catch (...) {
        impl_.reset();
        throw;
    }
}

void PetscPreconditioner::apply(Eigen::Ref<const Eigen::VectorXd> v, Eigen::Ref<Eigen::VectorXd> z) {
    if (!impl_ || v.size() != impl_->size || z.size() != impl_->size)
        throw std::runtime_error("PETSc preconditioner and vector sizes must match");

    const auto input = impl_->input.get();
    const auto output = impl_->output.get();
    check(VecPlaceArray(input, v.data()));
    const auto placed = VecPlaceArray(output, z.data());
    if (placed != PETSC_SUCCESS) {
        check(VecResetArray(input));
        check(placed);
    }
    const auto applied = PCApply(impl_->pc.get(), input, output);
    const auto reset_output = VecResetArray(output);
    const auto reset_input = VecResetArray(input);
    check(applied);
    check(reset_output);
    check(reset_input);
    if (type_ == PreconditionerType::gamg) {
        PCFailedReason reason = PC_NOERROR;
        check(PCGetFailedReason(impl_->pc.get(), &reason));
        if (reason != PC_NOERROR)
            throw std::runtime_error("PETSc GAMG application failed");
    }
}
