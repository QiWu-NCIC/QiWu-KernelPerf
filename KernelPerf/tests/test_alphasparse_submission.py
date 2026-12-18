from __future__ import annotations

import json
from pathlib import Path

from kernelperf.benchmark import benchmark_registry_from_config
from kernelperf.models import KernelArtifact, SourceFile


def test_alphasparse_csr_candidates_use_managed_lifecycle():
    root = Path("submissions/spmv/alphasparse")
    files = []
    for path in root.rglob("*"):
        if not path.is_file() or path.name in {
            "submission.json", "CMakeLists.txt", "README-QIWU-PLUGIN.md"
        } or "include" in path.parts or "examples" in path.parts:
            continue
        raw = path.read_bytes()
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            content = raw.decode("gb18030")
        files.append(SourceFile(path=path.relative_to(root).as_posix(), content=content))
    driver = benchmark_registry_from_config("config/benchmarks.json").get("spmv")
    operator = driver.operators()[0]
    for name in ("scalar", "vector", "adaptive", "merge", "line_enhance", "flat1", "flat4", "flat8"):
        kernel = KernelArtifact(
            name=f"alphasparse-{name}",
            language="cuda",
            entrypoint="qiwu_spmv_plugin",
            source_files=files,
            entry_source=f"variants/{name}.cu",
            metadata={
                "operator_id": operator.op_id,
                "base_format": "csr",
                "build_profile": "alphasparse-cuda",
            },
        )
        driver.validate_submission(type("Request", (), {
            "suites": ["spmv"],
            "dataset_id": "dataset",
            "operator_ids": [operator.op_id],
            "kernels": [kernel],
        })())
        source = driver._source(kernel, operator)
        assert "int main()" in source
        assert "qiwu_spmv_preprocess" in source
        assert "#include <qiwu/spmv_plugin.cuh>" in source
        variant = next(item.content for item in files if item.path == f"variants/{name}.cu")
        assert "KERNELPERF_ALPHASPARSE_ALGORITHM" in variant

    adapter = next(item.content for item in files if item.path == "adapter.cu")
    assert "clear_output(storage, stream);" in adapter
    assert "if (context && context->reset_output)" in adapter


def test_alphasparse_standalone_cmake_has_a_repository_default_entry():
    cmake = Path("submissions/spmv/alphasparse/CMakeLists.txt").read_text()
    assert 'set(QIWU_PLUGIN_ENTRY "variants/vector.cu")' in cmake
    assert "CUDA::cusparse" not in cmake


def test_alphasparse_provenance_matches_upstream_base_and_adaptive_patch():
    root = Path("submissions/spmv/alphasparse")
    submission = json.loads((root / "submission.json").read_text(encoding="utf-8"))
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))

    assert submission["upstream"]["repository"] == provenance["repository"]
    assert submission["upstream"]["commit"] == provenance["commit"]
    assert "adaptive" in provenance["algorithms"]
    assert any("row block" in patch for patch in provenance["upstream_patches"])


def test_alphasparse_adaptive_fast_load_stays_within_the_row_block():
    root = Path("submissions/spmv/alphasparse/upstream")
    for backend in ("cuda", "hip"):
        source = (root / backend / "kernel/level2/alphasparse_spmv_csr_adaptive.h").read_text(
            encoding="utf-8"
        )
        assert "const T block_end = csr_row_ptr[stop_row];" in source
        assert "col + BLOCK_SIZE - WG_SIZE < block_end" in source


def test_alphasparse_flat_handles_rows_crossing_aligned_nnz_boundaries():
    root = Path("submissions/spmv/alphasparse/upstream")
    for backend in ("cuda", "hip"):
        source = (root / backend / "kernel/level2/alphasparse_spmv_csr_flat.h").read_text(
            encoding="utf-8"
        )
        assert "csr_row_ptr[block_end_row] <= block_end_ind" in source
        assert "csr_row_ptr[block_end_row + 1] > block_end_ind" in source
        assert "% nnz_per_block" not in source


def test_alphasparse_prepass_grid_covers_final_output_scaling_thread():
    root = Path("submissions/spmv/alphasparse")
    upstream = root / "upstream"
    prepass_sources = (
        upstream / "cuda/kernel/level2/alphasparse_spmv_csr_flat.h",
        upstream / "hip/kernel/level2/alphasparse_spmv_csr_flat.h",
        upstream / "hip/kernel/level2/alphasparse_spmv_csr_acc.h",
    )
    for path in prepass_sources:
        source = path.read_text(encoding="utf-8")
        assert "ceildivT<T>(nwarps + m + 1, BLOCK_SIZE)" in source

    adapter = (root / "adapter.cu").read_text(encoding="utf-8")
    assert "ceildivT(blocks + rows + 1, block_size)" in adapter


def test_alphasparse_prepass_grid_regression_at_exact_block_boundary():
    # The prepass writes nwarps + 1 partition entries and scales m output
    # rows. Its inclusive gid range therefore needs nwarps + m + 1 threads.
    # This case makes the old expression exactly one thread short.
    rows = 511
    nwarps = 1
    block_size = 512
    old_threads = nwarps + rows
    required_threads = nwarps + rows + 1

    assert old_threads == block_size
    assert (old_threads + block_size - 1) // block_size == 1
    assert (required_threads + block_size - 1) // block_size == 2


def test_spmv_validates_the_output_from_the_timed_call_sequence():
    source = Path("benchmarks/spmv/template.cu").read_text(encoding="utf-8")
    timed_stop = source.index('"record solve stop"')
    validate_stage = source.index('stage = "validate";')
    output_copy = source.index('"copy timed output for validation"')

    assert timed_stop < validate_stage < output_copy
    assert "reset y sentinel" not in source
    assert "context.reset_output = true" not in source
    assert source.index("for (int iteration = 0; iteration < iterations; ++iteration)") < validate_stage


def test_alphasparse_merge_guards_segment_end_and_terminal_output_row():
    root = Path("submissions/spmv/alphasparse/upstream")
    for backend in ("cuda", "hip"):
        source = (root / backend / "kernel/level2/alphasparse_spmv_csr_merge_ginkgo.h").read_text(
            encoding="utf-8"
        )
        assert "start_x < block_num_rows ? shared_row_ptrs[start_x] : T{}" in source
        assert "row_i < num_rows && start_y < block_num_nnz" in source
        assert "if (start_x == block_num_rows || ind < temp_row_ptr)" in source
        assert "if (head && row_i < num_rows)" in source


def test_alphasparse_atomic_add_preserves_fp32_subnormals():
    root = Path("submissions/spmv/alphasparse/upstream")
    for backend in ("cuda", "hip"):
        helper = (root / backend / "kernel/level2/qiwu_atomic_add.h").read_text(
            encoding="utf-8"
        )
        flat = (root / backend / "kernel/level2/alphasparse_spmv_csr_flat.h").read_text(
            encoding="utf-8"
        )
        merge = (root / backend / "kernel/level2/alphasparse_spmv_csr_merge_ginkgo.h").read_text(
            encoding="utf-8"
        )
        assert "atomicCAS" in helper
        assert "qiwu_atomic_add_preserve_subnormal" in flat
        assert "qiwu_atomic_add_preserve_subnormal" in merge


def test_alphasparse_submission_can_select_native_hip():
    from kernelperf.submissions import load_submission_artifacts

    artifacts = load_submission_artifacts(
        Path("submissions/spmv/alphasparse"),
        operator_id="spmv.csr.fp32",
        language="hip",
    )
    assert artifacts
    assert all(artifact.language == "hip" for artifact in artifacts)


def test_hipsparse_submission_selects_hip_name_and_profile():
    from kernelperf.submissions import load_submission_artifacts

    artifacts = load_submission_artifacts(
        Path("submissions/spmv/cusparse"),
        operator_id="spmv.csr.fp32",
        configuration_ids=["csr-default"],
        language="hip",
    )
    assert len(artifacts) == 1
    assert artifacts[0].name == "hipSPARSE CSR DEFAULT"
    assert artifacts[0].metadata["build_profile"] == "hipsparse-hip"
