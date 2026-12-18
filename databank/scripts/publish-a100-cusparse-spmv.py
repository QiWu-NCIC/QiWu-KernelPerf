"""Publish the A100 cuSPARSE sweep and project CUDA 13.4.1 onto sample100."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BACKEND = 'A100-SXM4-80GB'
FULL = 'suitesparse_all'
PREFIX = 'cuSPARSE-CUDA-13.4.1-'
SAMPLE = 'suitesparse_sample_100'
DTYPES = ('fp32', 'fp64')


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        return reader.fieldnames, list(reader)


def as_csv(header, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=header, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def record(rows, path, text, source):
    first = rows[0]
    entry = {key: first[key] for key in (
        'submission_id', 'method_id', 'method_name', 'configuration_id', 'candidate_group',
        'selection_role', 'selected_from', 'base_format', 'operator_id', 'dtype',
        'backend_id', 'hardware', 'dataset_id', 'source_kind',
    )}
    passed = sum(row['status'] == 'pass' for row in rows)
    return {**entry, 'path': path, 'peak_gflops': float(first['peak_gflops']),
            'created_at': max(row['timestamp'] for row in rows), **source,
            'csv_sha256': sha256(text).hexdigest(), 'total': len(rows), 'passed': passed,
            'failed': len(rows) - passed}


def scoped(entry, dataset):
    return (entry['backend_id'] == BACKEND and entry['dataset_id'] == dataset
            and entry['candidate_group'] == 'cusparse'
            and entry['dtype'] in DTYPES
            and entry['operator_id'] == f"spmv.csr.{entry['dtype']}")


def indexed(entries, dataset):
    result = {}
    for entry in entries:
        if scoped(entry, dataset):
            key = (entry['dtype'], entry['configuration_id'])
            if key in result:
                raise ValueError(f'{dataset}: duplicate entry {key}')
            result[key] = entry
    return result


def replace_entries(entries, in_scope, replacements):
    pending = {entry['path']: entry for entry in replacements}
    result = []
    for entry in entries:
        if not in_scope(entry):
            result.append(entry)
        elif entry['path'] in pending:
            result.append(pending.pop(entry['path']))
    return result + [pending[path] for path in sorted(pending)]


def gm(numbers):
    return math.exp(math.fsum(map(math.log, numbers)) / len(numbers))


def sell_winner(candidates, expected_count, exclusions):
    scores = defaultdict(list)
    for (dtype, config), (entry, _, rows) in candidates.items():
        if entry['base_format'] != 'sell':
            continue
        excluded = exclusions.get(dtype, ())
        passing = [float(row['operations']) / (float(row['solve_ms']) * float(row['peak_gflops']) * 1e6)
                   for row in rows if row['status'] == 'pass' and row['matrix_id'] not in excluded
                   and float(row['operations']) > 0 and float(row['solve_ms']) > 0]
        if len(passing) / (expected_count - len(excluded)) >= 0.9:
            scores[config].append(gm(passing))
    eligible = {config: gm(values) for config, values in scores.items() if len(values) == len(DTYPES)}
    if not eligible:
        raise ValueError('no SELL configuration meets the leaderboard coverage in both precisions')
    winner = min(eligible, key=lambda config: (-eligible[config], config))
    return winner, eligible[winner]


def publish(root, check):
    public = root / 'databank/public'
    kernel = root / 'KernelPerf'
    paths = {kind: public / name for kind, name in (
        ('public', 'data/index.json'), ('pool', 'data/candidate-pool/index.json'))}
    catalogs = {kind: load(path) for kind, path in paths.items()}
    pool, leaderboard = (catalogs[kind]['submissions'] for kind in ('pool', 'public'))
    manifests = {dataset: {row['matrix_id']: row for row in
                           load(kernel / f'config/datasets/{dataset}.json')}
                 for dataset in (FULL, SAMPLE)}
    exclusions = {spec['dataset_id']: {dtype: set(rule['matrix_ids']) for dtype, rule in
                  spec.get('comparison_exclusions', {}).get('spmv', {}).items()}
                  for spec in load(kernel / 'config/datasets.json')}
    if len(manifests[SAMPLE]) != 100 or not manifests[SAMPLE].keys() <= manifests[FULL].keys():
        raise ValueError('sample100 must contain 100 distinct matrices from the full sweep')
    configs = {row['configuration_id'] for row in
               load(kernel / 'submissions/spmv/cusparse/sweep_manifest.json')}
    old_public = {dataset: indexed(leaderboard, dataset) for dataset in (FULL, SAMPLE)}
    full_pool = indexed(pool, FULL)
    configurations_by_dtype = {
        dtype: {configuration for candidate_dtype, configuration in full_pool
                if candidate_dtype == dtype}
        for dtype in DTYPES
    }
    if configurations_by_dtype['fp32'] != configurations_by_dtype['fp64']:
        fp32_only = sorted(configurations_by_dtype['fp32'] - configurations_by_dtype['fp64'])
        fp64_only = sorted(configurations_by_dtype['fp64'] - configurations_by_dtype['fp32'])
        raise ValueError(
            'A100 cuSPARSE full sweep must contain paired FP32 and FP64 configurations; '
            f'FP32-only={fp32_only}, FP64-only={fp64_only}'
        )
    if not configurations_by_dtype['fp32'] <= configs:
        raise ValueError('full candidate catalog contains configurations outside the cuSPARSE manifest')

    def verified_full(entry, *, best=False):
        path = public / entry['path']
        if entry.get('csv_sha256') and sha256(path.read_bytes()).hexdigest() != entry['csv_sha256']:
            raise ValueError(f'CSV hash mismatch: {path}')
        header, rows = read(path)
        if len(rows) != len(manifests[FULL]) or {r['matrix_id'] for r in rows} != manifests[FULL].keys():
            raise ValueError(f'incomplete matrix coverage: {path}')
        for row in rows:
            if any(row[key] != entry[key] for key in ('method_id', 'configuration_id', 'dtype', 'dataset_id')):
                raise ValueError(f'inconsistent row identity: {path}')
            if not best and not row['method_id'].startswith(PREFIX):
                raise ValueError(f'expected CUDA 13.4.1 candidate: {path}')
            if row['matrix_id'] in manifests[SAMPLE]:
                matrix = manifests[SAMPLE][row['matrix_id']]
                # The input manifest and the evaluator can count explicit zeros differently.
                if any(int(row[key]) != matrix[key] for key in ('rows', 'cols')):
                    raise ValueError(f'sample100 matrix shape mismatch: {row["matrix_id"]}')
        return entry, header, rows

    full = {key: verified_full(entry) for key, entry in full_pool.items()}
    if check:
        sample_pool = indexed(pool, SAMPLE)
        if sample_pool.keys() != full_pool.keys():
            raise ValueError('sample100 candidate configurations do not match the full sweep')
        for key, (_, _, full_rows) in full.items():
            sample_entry = sample_pool[key]
            _, sample_rows = read(public / sample_entry['path'])
            expected_ids = manifests[SAMPLE].keys()
            if len(sample_rows) != len(expected_ids) or {row['matrix_id'] for row in sample_rows} != expected_ids:
                raise ValueError(f'incomplete sample100 projection: {sample_entry["path"]}')
            full_sample_rows = {row['matrix_id']: row for row in full_rows
                                if row['matrix_id'] in expected_ids}
            for row in sample_rows:
                source = full_sample_rows[row['matrix_id']]
                for field in ('configuration_id', 'dtype'):
                    if row[field] != source[field]:
                        raise ValueError(
                            f'sample100 projection mismatch for {row["matrix_id"]} '
                            f'in {sample_entry["path"]}: {field}'
                        )
        print(f'validated {len(full_pool)} paired full and sample100 candidates')
        return

    full_best = {key: verified_full(entry, best=True) for key, entry in old_public[FULL].items()
                 if entry['method_id'] == 'cusparse-best'}
    if {key[0] for key in full_best} != set(DTYPES):
        raise ValueError('missing full BEST in one or both precisions')
    for (dtype, _), (entry, _, _) in full_best.items():
        if set(entry['selected_from'].split(',')) != {conf for dt, conf in full if dt == dtype}:
            raise ValueError(f'full BEST selection scope does not match the {dtype} candidates')

    def projection(item):
        entry, header, rows = item
        subset = [{**row, 'dataset_id': SAMPLE,
                   'submission_id': f"sample100-{BACKEND}-{row['dtype']}-{row['configuration_id']}"}
                  for row in rows if row['matrix_id'] in manifests[SAMPLE]]
        return entry, header, subset

    sample = {key: projection(item) for key, item in full.items()}
    updates = {}

    def export(item, dataset, kind):
        entry, header, rows = item
        method, dtype = entry['method_id'], entry['dtype']
        path = f'data/{kind}/spmv/{BACKEND}/{dataset}/{method}-{BACKEND}-{dataset}-{dtype}.csv'
        text = as_csv(header, rows)
        updates[public / path] = text
        return record(rows, path, text, {key: entry[key] for key in ('source_sha256', 'source_manifest')
                                         if key in entry})

    published = []
    for dataset, candidates in ((FULL, full), (SAMPLE, sample)):
        winner, score = sell_winner(candidates, len(manifests[dataset]), exclusions.get(dataset, {}))
        print(f'{dataset}: {winner}, dual-precision efficiency {score:.8g}')
        for key, item in candidates.items():
            _, config = key
            if item[0]['base_format'] == 'sell' and config != winner:
                continue
            old = old_public[dataset].get(key)
            if (dataset == FULL and old and old['method_id'] == item[0]['method_id']):
                if (public / old['path']).read_bytes() != (public / item[0]['path']).read_bytes():
                    raise ValueError(f"public full result differs from its candidate: {old['path']}")
                published.append(old)
            else:
                published.append(export(item, dataset, 'results'))
    for item in full_best.values():
        published.extend((item[0], export(projection(item), SAMPLE, 'results')))

    def in_scope(entry):
        return scoped(entry, FULL) or scoped(entry, SAMPLE)

    sample_pool = [export(item, SAMPLE, 'candidate-pool') for item in sample.values()]
    removed = {entry['path'] for entry in leaderboard if in_scope(entry)} | {
        entry['path'] for entry in pool if scoped(entry, SAMPLE)}
    catalogs['public']['submissions'] = replace_entries(leaderboard, in_scope, published)
    catalogs['pool']['submissions'] = replace_entries(pool, lambda entry: scoped(entry, SAMPLE), sample_pool)
    referenced = {entry['path'] for catalog in catalogs.values() for entry in catalog['submissions']}
    for kind, catalog in catalogs.items():
        updates[paths[kind]] = (json.dumps(catalog, indent=2, ensure_ascii=False) + '\n').encode()
    stale = [public / path for path in sorted(removed - referenced)]
    if any(not path.resolve().is_relative_to(public.resolve()) for path in stale):
        raise ValueError('stale result path is outside the public directory')
    changes = {path: text for path, text in updates.items() if not path.exists() or path.read_bytes() != text}
    if check:
        if changes or stale:
            raise ValueError(f'publication is out of date: {len(changes)} files to update, {len(stale)} to remove')
        return
    for path, text in changes.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f'.{path.name}.tmp')
        temp.write_bytes(text)
        temp.replace(path)
    for path in stale:
        path.unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=ROOT)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    publish(args.repo.resolve(), args.check)
