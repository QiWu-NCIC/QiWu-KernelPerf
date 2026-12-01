#include <qiwu/spmv_plugin.cuh>
#include <cusparse.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr int block = KERNELPERF_CUSPARSE_BLOCK_SIZE;
constexpr auto direction = KERNELPERF_CUSPARSE_BLOCK_DIRECTION;
constexpr int64_t max_index = std::numeric_limits<int32_t>::max();
#if defined(QIWU_SPMV_FP64)
constexpr auto convert = cusparseDcsr2bsr;
constexpr auto multiply = cusparseDbsrmv;
#else
constexpr auto convert = cusparseScsr2bsr;
constexpr auto multiply = cusparseSbsrmv;
#endif

void check(cusparseStatus_t status, const char* operation) {
    if (status != CUSPARSE_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + cusparseGetErrorString(status));
    }
}

template <typename T>
void allocate(T*& pointer, int64_t count) {
    qiwu_spmv_check_cuda(cudaMalloc(&pointer, count * sizeof(T)), "allocate BSR buffer");
}
}  // namespace

struct QiwuSpmvStorage {
    cusparseHandle_t handle = nullptr;
    cusparseMatDescr_t descriptor = nullptr;
    int* offsets = nullptr;
    int* columns = nullptr;
    QiwuSpmvScalar* values = nullptr;
    QiwuSpmvScalar* padded_x = nullptr;
    QiwuSpmvScalar* padded_y = nullptr;
    int rows = 0, cols = 0, block_rows = 0, block_cols = 0, blocks = 0;

    ~QiwuSpmvStorage() {
        cudaFree(padded_y);
        cudaFree(padded_x);
        cudaFree(values);
        cudaFree(columns);
        cudaFree(offsets);
        if (descriptor) cusparseDestroyMatDescr(descriptor);
        if (handle) cusparseDestroy(handle);
    }
};

extern "C" QiwuSpmvStorage* qiwu_spmv_preprocess(
    const QiwuSpmvCsrInput* input, const QiwuSpmvExecutionContext*, cudaStream_t stream
) noexcept(false) {
    if (!input || input->rows <= 0 || input->cols <= 0 || input->nnz <= 0) {
        throw std::runtime_error("BSR requires nonempty CSR input");
    }
    const auto block_rows = (input->rows + block - 1) / block;
    const auto block_cols = (input->cols + block - 1) / block;
    if (block_rows * block > max_index || block_cols * block > max_index || input->nnz > max_index) {
        throw std::runtime_error("index_limit_guard: padded BSR dimensions exceed int32");
    }
    auto s = std::make_unique<QiwuSpmvStorage>();
    s->rows = input->rows;
    s->cols = input->cols;
    s->block_rows = block_rows;
    s->block_cols = block_cols;
    check(cusparseCreate(&s->handle), "create BSR handle");
    check(cusparseSetStream(s->handle, stream), "set BSR stream");
    check(cusparseCreateMatDescr(&s->descriptor), "create BSR descriptor");
    check(cusparseSetMatIndexBase(s->descriptor, CUSPARSE_INDEX_BASE_ZERO), "set BSR index base");
    allocate(s->offsets, block_rows + 1);
    check(cusparseXcsr2bsrNnz(s->handle, direction, s->rows, s->cols, s->descriptor,
        input->device_row_offsets, input->device_column_indices, block, s->descriptor,
        s->offsets, &s->blocks), "count BSR blocks");
    const int64_t slots = static_cast<int64_t>(s->blocks) * block * block;
    if (slots > max_index) {
        throw std::runtime_error("index_limit_guard: BSR scalar offsets exceed int32");
    }
    if (slots <= 0) throw std::runtime_error("cuSPARSE returned no BSR blocks");
    allocate(s->columns, s->blocks);
    allocate(s->values, slots);
    check(convert(s->handle, direction, s->rows, s->cols, s->descriptor, input->device_values,
        input->device_row_offsets, input->device_column_indices, block, s->descriptor,
        s->values, s->offsets, s->columns), "convert CSR to BSR");
    if (s->cols % block) {
        allocate(s->padded_x, block_cols * block);
        qiwu_spmv_check_cuda(cudaMemsetAsync(s->padded_x + s->cols, 0,
            (block_cols * block - s->cols) * sizeof(QiwuSpmvScalar), stream), "zero BSR tail");
    }
    if (s->rows % block) allocate(s->padded_y, block_rows * block);
    qiwu_spmv_check_cuda(cudaStreamSynchronize(stream), "finish BSR conversion");
    return s.release();
}

extern "C" void qiwu_spmv_solve(
    QiwuSpmvStorage* s, const QiwuSpmvExecutionContext* context, cudaStream_t stream
) noexcept(false) {
    if (!s || !context) throw std::runtime_error("invalid BSR execution context");
    check(cusparseSetStream(s->handle, stream), "set BSR stream");
    const QiwuSpmvScalar alpha = 1, beta = 0;
    if (s->padded_x) {
        qiwu_spmv_check_cuda(cudaMemcpyAsync(s->padded_x, context->device_x,
            s->cols * sizeof(QiwuSpmvScalar), cudaMemcpyDeviceToDevice, stream), "pad BSR input");
    }
    check(multiply(s->handle, direction, CUSPARSE_OPERATION_NON_TRANSPOSE,
        s->block_rows, s->block_cols, s->blocks, &alpha, s->descriptor, s->values, s->offsets,
        s->columns, block, s->padded_x ? s->padded_x : context->device_x, &beta,
        s->padded_y ? s->padded_y : context->device_y), "cuSPARSE BSR SpMV");
    if (s->padded_y) {
        qiwu_spmv_check_cuda(cudaMemcpyAsync(context->device_y, s->padded_y,
            s->rows * sizeof(QiwuSpmvScalar), cudaMemcpyDeviceToDevice, stream), "trim BSR output");
    }
}

extern "C" void qiwu_spmv_destroy(QiwuSpmvStorage* storage, cudaStream_t stream) noexcept(false) {
    const auto status = cudaStreamSynchronize(stream);
    delete storage;
    qiwu_spmv_check_cuda(status, "synchronize before BSR destroy");
}
