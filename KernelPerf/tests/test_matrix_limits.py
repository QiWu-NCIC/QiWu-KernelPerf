import pytest

from kernelperf.benchmark import BenchmarkDriverError, benchmark_registry_from_config
from kernelperf.matrix_limits import csr_index_limit_error
from kernelperf.models import JobRecord, MatrixCase


@pytest.mark.parametrize("dimension", ["rows", "cols", "nnz"])
def test_int32_boundary(dimension):
    values = {"rows": 2**31 - 1, "cols": 2**31 - 1, "nnz": 2**31 - 1}
    assert csr_index_limit_error(**values) is None
    values[dimension] += 1
    assert f"{dimension}=2147483648" in csr_index_limit_error(**values)


@pytest.mark.parametrize("suite", ["spmv", "spmm"])
def test_unsupported_matrix_records_setup_failure_without_compilation(suite, monkeypatch):
    benchmark = benchmark_registry_from_config("config/benchmarks.json").get(suite)
    operator = benchmark.operators()[0]
    matrix = MatrixCase(matrix_id="large", name="large", rows=2, cols=2, nnz=2**31)
    job = JobRecord(generator_id="test", backends=["test"], suites=[suite], kernels=[])

    def unexpected_compilation(*args):
        pytest.fail("unsupported matrix must be rejected before compilation")

    monkeypatch.setattr(benchmark, "_executable", unexpected_compilation)
    if suite == "spmv":
        with pytest.raises(BenchmarkDriverError, match="unsupported signed int32 CSR index range"):
            benchmark.run_case(None, job, operator, matrix, None)
    else:
        captured = []
        monkeypatch.setattr(benchmark, "_failed_result",
                            lambda *args: captured.append((args[-2], args[-1])) or args[-1])
        results = benchmark.run_case(None, job, operator, matrix, None)
        assert [rhs for rhs, _ in captured] == [1, 2, 4, 8, 16, 32, 64, 128]
        assert len(results) == 8
        assert all(isinstance(error, BenchmarkDriverError) for error in results)
        assert all("unsupported signed int32 CSR index range" in str(error) for error in results)
