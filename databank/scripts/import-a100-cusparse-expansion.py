"""Import both complete A100 FP32 expansion shards and recompute cuSPARSE BEST."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import math
from pathlib import Path

BACKEND = 'A100-SXM4-80GB'
DATASET = 'suitesparse_all'
OPERATOR = 'spmv.csr.fp32'
DTYPE = 'fp32'
METHOD_PREFIX = 'cuSPARSE-CUDA-13.4.1-'
ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def in_scope(row):
    return (row['backend_id'], row['dataset_id'], row['operator_id'], row['dtype']) == (
        BACKEND, DATASET, OPERATOR, DTYPE)


def as_csv(header, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=header, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def validate(rows, config, expected):
    seen = set()
    for row in rows:
        matrix = row['matrix_id']
        if matrix not in expected or matrix in seen:
            raise ValueError(f'{config}: unexpected or duplicate matrix {matrix}')
        seen.add(matrix)
        if not in_scope(row) or row['schema_version'] != '2' or row['configuration_id'] != config \
                or row['candidate_group'] != 'cusparse' or row['selection_role'] != 'candidate' \
                or row['base_format'] != config.split('-', 1)[0] \
                or not row['method_id'].startswith(METHOD_PREFIX):
            raise ValueError(f'{config}/{matrix}: incompatible result identity')
        if row['status'] == 'pass':
            ms = float(row['solve_ms'])
            if not math.isfinite(ms) or ms <= 0 or row['failure_reason']:
                raise ValueError(f'{config}/{matrix}: bad passing row')
        elif row['status'] not in {'fail', 'error'} or not row['failure_reason'].strip():
            raise ValueError(f'{config}/{matrix}: invalid failure record')
        elif ('compile' in row['failure_reason'].lower() or 'cuda driver version' in row['failure_reason'].lower()):
            raise ValueError(f'{config}/{matrix}: investigate toolchain failure before import')
    if seen != expected:
        raise ValueError(f'{config}: {len(seen)}/{len(expected)} matrix IDs')
    if not any(row['status'] == 'pass' for row in rows):
        raise ValueError(f'{config}: no passing measurements')


def record(rows, relative, text, source):
    winner = rows[0]
    entry = {key: winner[key] for key in (
        'submission_id', 'method_id', 'method_name', 'configuration_id', 'candidate_group',
        'selection_role', 'selected_from', 'base_format', 'operator_id', 'dtype',
        'backend_id', 'hardware', 'dataset_id', 'source_kind',
    )}
    passed = sum(row['status'] == 'pass' for row in rows)
    return {**entry, 'path': relative, 'peak_gflops': float(winner['peak_gflops']),
            'created_at': max(row['timestamp'] for row in rows), **source,
            'csv_sha256': sha256(text).hexdigest(), 'total': len(rows), 'passed': passed,
            'failed': len(rows) - passed}


def prepare(root, shards, source_manifest, report):
    public = root / 'databank/public'
    kernel = root / 'KernelPerf'
    manifest = load(kernel / 'config/datasets/suitesparse_all.json')
    matrix_ids = [row['matrix_id'] for row in manifest]
    expected = set(matrix_ids)
    if len(expected) != len(matrix_ids):
        raise ValueError('official manifest has duplicate matrix IDs')
    expansion = set(load(kernel / 'config/campaigns/a100_cusparse_expansion.json')
                    ['backends'][BACKEND]['spmv'][0]['configuration_ids'])
    safe_source = source_manifest.relative_to(public).as_posix()
    source_plugin = load(source_manifest)
    sweep = load(kernel / 'submissions/spmv/cusparse/sweep_manifest.json')
    if source_plugin.get('configurations') != sweep:
        raise ValueError('source package does not describe the measured configuration manifest')
    source = {'source_sha256': source_plugin['source_sha256'], 'source_manifest': safe_source}
    candidate_index = public / 'data/candidate-pool/index.json'
    public_index = public / 'data/index.json'
    candidate_catalog, public_catalog = map(load, (candidate_index, public_index))
    def scoped(entry):
        return in_scope(entry) and entry['candidate_group'] == 'cusparse'
    old_entries = {entry['configuration_id']: entry for entry in candidate_catalog['submissions']
                   if scoped(entry) and entry['configuration_id'] not in expansion}
    expected_old = {row['configuration_id'] for row in sweep} - expansion
    if old_entries.keys() != expected_old:
        raise ValueError('existing A100 FP32 cuSPARSE candidate pool is incomplete')
    public_best, = [entry for entry in public_catalog['submissions'] if scoped(entry)
                    and entry['method_id'] == 'cusparse-best']
    best_path = public / public_best['path']
    best_header, old_best = read(best_path)
    old_best_by_id = {row['matrix_id']: row for row in old_best}
    if public_best.get('csv_sha256') and sha256(best_path.read_bytes()).hexdigest() != public_best['csv_sha256']:
        raise ValueError('existing cuSPARSE BEST CSV hash disagrees')
    if set(old_best_by_id) != expected or len(old_best_by_id) != len(old_best):
        raise ValueError('existing cuSPARSE BEST matrix IDs disagree with the official manifest')

    by_config = {}
    for config, entry in old_entries.items():
        previous_path = public / entry['path']
        if entry.get('csv_sha256') and sha256(previous_path.read_bytes()).hexdigest() != entry['csv_sha256']:
            raise ValueError(f'existing archive CSV hash disagrees for {config}')
        header, rows = read(previous_path)
        if set(header) != set(best_header):
            raise ValueError(f'archived candidate schema mismatch: {previous_path}')
        validate(rows, config, expected)
        by_config[config] = rows

    combined = {config: [] for config in expansion}
    for index, shard in enumerate(shards):
        shard_expected = set(matrix_ids[index::2])
        seen = set()
        for path in sorted(shard.rglob('*.csv')):
            header, rows = read(path)
            if not rows:
                raise ValueError(f'empty shard csv {path}')
            if all(row['selection_role'] == 'best' for row in rows):
                continue  # KernelPerf also exports an interim shard-only rollup.
            config = rows[0]['configuration_id']
            if config not in expansion or config in seen or set(header) != set(best_header):
                raise ValueError(f'unexpected shard CSV {path}')
            validate(rows, config, shard_expected)
            seen.add(config)
            combined[config].extend(rows)
        if seen != expansion:
            raise ValueError(f'shard {index} missing configurations: {sorted(expansion - seen)}')

    updates = {}
    candidate_entries = []
    metadata = {r['matrix_id']: r for r in manifest}
    for config, rows in sorted(combined.items()):
        validate(rows, config, expected)
        for row in rows:
            previous = metadata[row['matrix_id']]
            if (int(row['rows']), int(row['cols'])) != (previous['rows'], previous['cols']):
                raise ValueError(f"matrix dimensions disagree for {row['matrix_id']}")
        rows.sort(key=lambda row: row['matrix_id'])
        method = rows[0]['method_id']
        if any(row['method_id'] != method or row['method_name'] != rows[0]['method_name'] for row in rows):
            raise ValueError(f'{config}: shard method mismatch')
        for row in rows:
            row['submission_id'] = f'full-{BACKEND}-{DTYPE}-{config}'
        relative = f'data/candidate-pool/spmv/{BACKEND}/{DATASET}/{method}-{BACKEND}-{DATASET}-{DTYPE}.csv'
        text = as_csv(best_header, rows)
        updates[public / relative] = text
        candidate_entries.append(record(rows, relative, text, source))
        by_config[config] = rows

    winners = {}
    for config in sorted(by_config):
        for row in by_config[config]:
            if row['status'] != 'pass':
                continue
            prior = winners.get(row['matrix_id'])
            if prior is None or float(row['solve_ms']) < float(prior['solve_ms']):
                winners[row['matrix_id']] = row
    selected_from = ','.join(sorted(by_config))
    best_rows, ratios = [], []
    newly_winning, newly_passing = Counter(), 0
    selected_rows = []
    for matrix in sorted(expected):
        prior = old_best_by_id[matrix]
        winner = winners.get(matrix)
        if prior['status'] == 'pass':
            if not winner or float(winner['solve_ms']) > float(prior['solve_ms']) + 1e-9:
                raise ValueError(f'expanded BEST slower than previous BEST: {matrix}')
            ratios.append(float(prior['solve_ms']) / float(winner['solve_ms']))
        elif winner:
            newly_passing += 1
        if winner and winner['configuration_id'] in expansion:
            newly_winning[winner['configuration_id']] += 1
        selected_rows.append({'matrix_id': matrix, 'selected_configuration_id':
                              winner['configuration_id'] if winner else '',
                              'previous_solve_ms': prior['solve_ms'] if prior['status'] == 'pass' else '',
                              'expanded_solve_ms': winner['solve_ms'] if winner else ''})
        best_rows.append({**(winner or prior), **{key: public_best[key] for key in (
            'submission_id', 'method_id', 'method_name', 'selection_role', 'base_format', 'source_kind',
            'configuration_id', 'candidate_group')}, 'selected_from': selected_from})
    updates[best_path] = as_csv(best_header, best_rows)
    new_best = record(best_rows, public_best['path'], updates[best_path], source)
    for catalog, path, entries in ((candidate_catalog, candidate_index, candidate_entries),
                                    (public_catalog, public_index, [new_best])):
        replacing = {entry['path'] for entry in entries}
        catalog['submissions'] = sorted([entry for entry in catalog['submissions']
                                        if entry['path'] not in replacing] + entries,
                                       key=lambda entry: entry['path'])
        catalog['generated_at'] = datetime.now(timezone.utc).isoformat()
        updates[path] = (json.dumps(catalog, indent=2, ensure_ascii=False) + '\n').encode()
    report_value = dict(matrices=len(expected), candidate_configurations=len(by_config),
                        new_configurations=len(combined), new_rows=sum(map(len, combined.values())),
                        new_pass_rows=sum(entry['passed'] for entry in candidate_entries),
                        best_passing=new_best['passed'], newly_passing=newly_passing,
                        new_winners=dict(newly_winning), paired_matrices=len(ratios),
                        speedup_vs_previous=math.exp(sum(math.log(r) for r in ratios)/len(ratios)),
                        updated_files=sorted(path.relative_to(root).as_posix() for path in updates))
    updates[report.with_name('selected-configurations.csv')] = as_csv(list(selected_rows[0]), selected_rows)
    updates[report] = (json.dumps(report_value, indent=2) + '\n').encode()
    return updates, report_value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=ROOT)
    parser.add_argument('--shard', type=Path, required=True, action='append')
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if len(args.shard) != 2:
        parser.error('provide exactly two --shard directories, in shard-index order')
    updates, report = prepare(args.repo.resolve(), args.shard, args.source_manifest.resolve(), args.report)
    for path, data in updates.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f'.{path.name}.tmp')
        temporary.write_bytes(data)
        temporary.replace(path)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
