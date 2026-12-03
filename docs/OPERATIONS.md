# Maintainer Operations

`KernelPerf/kernelperf` is the evaluator and scheduler. `KernelPerf/submissions`
contains reviewed plugins. `KernelPerf/data` is ignored runtime state.
`databank/public/data` is the versioned CSV catalog. `databank/public/source`
is an ignored build directory generated from canonical submissions.

## Evaluate and publish

From `KernelPerf/`, evaluate every reviewed submission for one platform and
dataset with the parameterized regression runner:

```bash
python scripts/run_regression.py \
  --config config/private/service-a100.json \
  --backend A100-SXM4-80GB \
  --dataset-id suitesparse_sample_100
```

Use `--submission` and repeated `--operator` options to narrow a run. The
portable `config/service.json` is only a local example; platform profiles are
kept under the ignored `config/private/` directory. Isolate
long sweeps with independent SQLite and export directories; preserve rows for
failed matrices. Exports are written below
`KernelPerf/data/result_exports/<suite>/<backend>/<dataset>/`.

For the fixed CSR SpMM campaign, run the checkpointed driver inside `tmux` or
one Slurm allocation:

```bash
python scripts/run_spmm_campaign.py \
  --config config/private/service-h100.json \
  --backend H100-SXM5-80GB \
  --dataset-id suitesparse_sample_100 \
  --campaign-id h100-spmm-p0-20260922-v1 \
  --phase all
```

The campaign ID deterministically identifies its jobs. The runner verifies a
source/protocol/dataset/worker fingerprint, checkpoints after each matrix,
exports partial CSVs, and skips existing `(candidate-group,configuration,matrix,N)`
rows on restart.
Exit code 75 means the time budget or a termination signal produced a safe
checkpoint and the same command can resume.

Copy accepted results into the matching databank scope. Use
`npm run add:spmv -- <file.csv>` for a single public result, or
`--candidate` for a configuration sweep. For a CSV pull request, first run
`npm run check:result-submissions`; import the accepted inbox file with a
generated standalone package, then remove the inbox copy:

```bash
cd databank
npm run prepare:sources
npm run check:result-submissions
npm run add:spmv -- result-submissions/spmv/<file.csv> \
  --source-dir public/source/baselines/<submission>
rm result-submissions/spmv/<file.csv>
```

Use `npm run add:spmm -- <file.csv> --source-dir
public/source/spmm-baselines/<submission>` for reviewed SpMM CSVs. Keep each
RHS count and dense layout in its own CSV and run `npm run audit:spmm` after
import.

Then run:

```bash
cd databank
npm run audit:spmv
npm run build
```

Commit CSV files and JSON indexes together. Before local development, audits or
deployment, the databank scripts generate standalone source packages from
`KernelPerf/submissions`; the browser then performs GFLOP/s, efficiency,
geometric-mean, coverage and BEST calculation from the GitHub-hosted CSV files.

## Platform notes

Use the private worker profiles under `KernelPerf/config/private/` and record
the exact worker label, CUDA toolkit or HIP runtime version, dataset manifest
hash, commit SHA, configuration IDs and pass/fail
counts. Credentials, temporary fallback profiles and downloaded matrix archives
stay outside Git. Use a Slurm GPU allocation on platforms whose login node has
no GPU, and give parallel batches independent SQLite and export paths.

## A100 FP32 cuSPARSE expansion

Use `KernelPerf/config/campaigns/a100_cusparse_expansion.json` with
`KernelPerf/scripts/run_spmv_campaign.py` on two A100 workers. Use the
original SuiteSparse expanded-input dataset and CUDA 13.4.1. Provide an
independent database and export root per shard, and bind each worker and
`--exclusive-gpu-uuid` to the same physical GPU. The guard discards timings
that overlap an observed foreign CUDA client; discarded attempts are logged
and the case is rerun before advancing to the next one.

After both shards finish, run `node scripts/prepare-submission-sources.mjs`
from `databank/`, then use `scripts/import-a100-cusparse-expansion.py` with the
two candidate export directories in shard-index order, the new content-addressed
cuSPARSE `plugin.json` and a report path. The importer verifies complete matrix
and configuration coverage and updates only the A100 FP32 candidate pool and
its `cuSPARSE BEST` leaderboard row. The report records the actual winning
configuration for each matrix.

Run `python scripts/publish-a100-cusparse-spmv.py` from `databank/` to publish
all measured BSR configurations and the single SELL configuration with the
highest solve-only FP32/FP64 efficiency geometric mean in each A100 dataset.
SELL must meet the leaderboard's 90% passing coverage in both precisions.
Other SELL configurations remain in the candidate pool and in the per-matrix
BEST selection. BSR has measurements only in FP32, so its entries are visible
without an aggregate FP32/FP64 rank. The publisher replaces the A100 sample100
cuSPARSE catalog by matching matrix IDs to the full CUDA 13.4.1 sweep, keeping
the measured timings and failures. The new configurations are available in
FP32 only; FP64 retains its existing CUDA 13.4.1 configuration set.

Existing measurements referencing the previous cuSPARSE source hash still
resolve to the exact package generated from commit `6c6c3532`. That package
is retained alongside the current package generated from the submission.

Run `npm run audit:all` and `python scripts/publish-a100-cusparse-spmv.py --check`
before committing the CSV files and their indexes together.
