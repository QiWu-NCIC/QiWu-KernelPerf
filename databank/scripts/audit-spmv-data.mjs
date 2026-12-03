import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";
import { validateFailureReason } from "./failure-reason.mjs";

const root = path.resolve(process.argv[2] || "public");
const failures = [];
const repositoryRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const datasetSpecs = JSON.parse(
  fs.readFileSync(path.join(repositoryRoot, "KernelPerf", "config", "datasets.json"), "utf8"),
);
const datasetMatrixCounts = new Map(
  datasetSpecs
    .filter((dataset) => Number.isInteger(dataset.matrix_count))
    .map((dataset) => [dataset.dataset_id, dataset.matrix_count]),
);
const manifest = JSON.parse(fs.readFileSync(path.join(root, "data", "index.json"), "utf8"));
if (manifest.schema_version !== 2 || manifest.result_schema !== "kernelperf-spmv-v2") {
  failures.push("manifest schema is not kernelperf-spmv-v2");
}
const candidateManifest = JSON.parse(fs.readFileSync(
  path.join(root, "data", "candidate-pool", "index.json"), "utf8",
));
if (candidateManifest.schema_version !== 2
    || candidateManifest.result_schema !== "kernelperf-spmv-v2") {
  failures.push("candidate manifest schema is not kernelperf-spmv-v2");
}
const required = new Set([
  ...["coo", "csr", "csc"].flatMap((format) =>
    ["default", "alg1", "alg2"].map((algorithm) => `${format}-${algorithm}`)),
  ...[1, 2, 4, 8, 16, 32, 64, 128].flatMap((c) =>
    ["default", "alg1"].map((algorithm) => `sell-c${c}-${algorithm}`)),
  "sell-nrows-default", "sell-nrows-alg1",
]);
const expansion = JSON.parse(fs.readFileSync(path.join(repositoryRoot,
  "KernelPerf", "config", "campaigns", "a100_cusparse_expansion.json"), "utf8"));
const expansionIds = new Set(expansion.backends["A100-SXM4-80GB"].spmv[0].configuration_ids);
const canonicalBackend = (value) => /ict-a100/i.test(String(value || ""))
  ? "A100-SXM4-80GB" : value;
const datasetOf = (value) => String(value || "unknown");
const operatorOf = (value) => String(value || "spmv").split(".")[0] || "spmv";
const isExpansionScope = (entry) => entry.backend_id === "A100-SXM4-80GB"
  && ["suitesparse_all", "suitesparse_sample_100"].includes(entry.dataset_id) && entry.dtype === "fp32"
  && entry.operator_id === "spmv.csr.fp32";
const publishedExpansion = new Set((manifest.submissions || []).filter((entry) =>
  entry.method_id === "cusparse-best" && isExpansionScope(entry)
  && String(entry.selected_from || "").split(",").some((id) => expansionIds.has(id)))
  .map((entry) => entry.dataset_id));
const requiredForEntry = (entry) => (isExpansionScope(entry) && publishedExpansion.has(entry.dataset_id))
  ? new Set([...required, ...expansionIds]) : required;
const publicRoot = root;
const safeRelativePath = (value) => {
  const text = String(value || "");
  const parts = text.split("/");
  return Boolean(text) && !text.includes("\\")
    && !parts.some((part) => !part || part === "." || part === "..");
};
function walkCsv(directory) {
  if (!fs.existsSync(directory)) return [];
  return fs.readdirSync(directory, { withFileTypes: true }).flatMap((item) => {
    const file = path.join(directory, item.name);
    if (item.isDirectory()) return walkCsv(file);
    return item.name.endsWith(".csv") ? [file] : [];
  });
}
function parseCsv(text) {
  const result = [];
  let row = [];
  let value = "";
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (character === '"') {
      if (quoted && text[index + 1] === '"') {
        value += '"';
        index += 1;
      } else {
        quoted = !quoted;
      }
    } else if (character === "," && !quoted) {
      row.push(value);
      value = "";
    } else if ((character === "\n" || character === "\r") && !quoted) {
      if (character === "\r" && text[index + 1] === "\n") index += 1;
      row.push(value);
      if (row.some((cell) => cell.trim())) result.push(row);
      row = [];
      value = "";
    } else {
      value += character;
    }
  }
  if (quoted) throw new Error("CSV contains an unterminated quoted field");
  if (value || row.length) {
    row.push(value);
    if (row.some((cell) => cell.trim())) result.push(row);
  }
  return result;
}
const checkedFailureReasons = new Set();
function readCsv(file) {
  const [headers = [], ...rows] = parseCsv(fs.readFileSync(file, "utf8"));
  if (!checkedFailureReasons.has(file)) {
    checkedFailureReasons.add(file);
    const statusIndex = headers.indexOf("status");
    const reasonIndex = headers.indexOf("failure_reason");
    if (reasonIndex < 0) failures.push(`missing failure reason column: ${file}`);
    else {
      for (const [index, row] of rows.entries()) {
        try {
          validateFailureReason({ status: row[statusIndex], failure_reason: row[reasonIndex] });
        } catch (error) {
          failures.push(`${file}:${index + 2}: ${error.message}`);
          break;
        }
      }
    }
  }
  return { headers, rows };
}
const publicKeys = new Set();
const publicPaths = new Set();
const sourceManifests = new Set();
for (const entry of manifest.submissions || []) {
  const key = `${operatorOf(entry.operator_id)}|${entry.method_id}|${entry.backend_id}|${entry.dataset_id}|${entry.dtype}`;
  if (publicKeys.has(key)) failures.push(`duplicate public key: ${key}`);
  publicKeys.add(key);
  if (!safeRelativePath(entry.path)) failures.push(`unsafe public CSV path: ${entry.path}`);
  const file = path.join(publicRoot, entry.path.replaceAll("/", path.sep));
  publicPaths.add(path.resolve(file));
  if (!fs.existsSync(file)) failures.push(`missing public CSV: ${entry.path}`);
  const expectedPrefix = `data/results/${operatorOf(entry.operator_id)}/${canonicalBackend(entry.backend_id)}/${datasetOf(entry.dataset_id)}/`;
  if (!entry.path.startsWith(expectedPrefix)) failures.push(`public CSV is outside dataset scope: ${entry.path}`);
  if (/smoke/i.test(entry.path) || /generated\//i.test(entry.path)) failures.push(`temporary public entry: ${entry.path}`);
  if (!entry.source_manifest) failures.push(`missing source manifest: ${key}`);
  else if (!safeRelativePath(entry.source_manifest)) {
    failures.push(`unsafe source manifest path: ${entry.source_manifest}`);
  } else sourceManifests.add(entry.source_manifest);
  // Historical exports may omit the evaluation hash; validate it when present
  // without inventing provenance for older records.
  if (entry.source_sha256 && !/^[0-9a-f]{63,64}$/.test(entry.source_sha256)) {
    failures.push(`invalid evaluated source hash: ${key}`);
  }
  if (/^alphasparselib-csr-best$/i.test(entry.method_id) && entry.base_format !== "manual-selection") {
    failures.push(`AlphaSparseLib BEST base format is not manual-selection: ${entry.path}`);
  }
}
const requiredPluginFiles = [
  "CMakeLists.txt",
  "README-QIWU-PLUGIN.md",
  "include/qiwu/spmv_plugin.cuh",
  "examples/standalone.cu",
];
for (const relativeManifest of sourceManifests) {
  const manifestFile = path.join(publicRoot, relativeManifest.replaceAll("/", path.sep));
  if (!fs.existsSync(manifestFile)) {
    failures.push(`missing source manifest file: ${relativeManifest}`);
    continue;
  }
  const source = JSON.parse(fs.readFileSync(manifestFile, "utf8"));
  if (source.kind !== "qiwu-spmv-source-plugin") {
    failures.push(`source is not a standalone plugin: ${relativeManifest}`);
  }
  if (!/^[0-9a-f]{64}$/.test(source.source_sha256 || "")) {
    failures.push(`source has no content hash: ${relativeManifest}`);
  }
  const files = new Set(source.files || []);
  for (const configuration of source.configurations || []) {
    if (!configuration.configuration_id || !files.has(configuration.entry_source)) {
      failures.push(`invalid source configuration: ${relativeManifest}`);
    }
  }
  for (const requiredFile of requiredPluginFiles) {
    if (!files.has(requiredFile)) failures.push(`source package lacks ${requiredFile}: ${relativeManifest}`);
  }
  const sourceRoot = path.dirname(manifestFile);
  const digest = crypto.createHash("sha256");
  for (const relative of [...files].sort()) {
    const parts = String(relative).split("/");
    if (!relative || String(relative).includes("\\")
        || parts.some((part) => !part || part === "." || part === "..")) {
      failures.push(`unsafe source path: ${relativeManifest}/${relative}`);
      continue;
    }
    const file = path.join(sourceRoot, "files", relative.replaceAll("/", path.sep));
    if (!fs.existsSync(file)) failures.push(`missing source file: ${relativeManifest}/${relative}`);
    else {
      const content = fs.readFileSync(file);
      digest.update(relative);
      digest.update("\0");
      digest.update(content);
      digest.update("\0");
      if (/\.(?:cu|cuh|h|hpp)$/.test(relative)
          && /kernelperf_spmv_|KERNELPERF_SPMV_FP64/.test(content.toString("utf8"))) {
        failures.push(`source package uses removed contract: ${relativeManifest}/${relative}`);
      }
    }
  }
  if (digest.digest("hex") !== source.source_sha256) {
    failures.push(`source content hash mismatch: ${relativeManifest}`);
  }
}
const groups = new Map();
const candidateMinimums = new Map();
const candidatePaths = new Set();
for (const entry of candidateManifest.submissions || []) {
  const file = path.join(publicRoot, entry.path.replaceAll("/", path.sep));
  candidatePaths.add(path.resolve(file));
  if (entry.candidate_group !== "cusparse" || !requiredForEntry(entry).has(entry.configuration_id)) continue;
  if (!fs.existsSync(file)) { failures.push(`missing candidate CSV: ${entry.path}`); continue; }
  const { headers, rows } = readCsv(file);
  const schemaIndex = headers.indexOf("schema_version");
  if (!headers.includes("solve_only_efficiency_percent")) {
    failures.push(`missing solve-only efficiency column: ${entry.path}`);
  }
  if (!headers.includes("failure_reason")) {
    failures.push(`missing failure reason column: ${entry.path}`);
  }
  if (rows.some((row) => row[schemaIndex] !== "2")) failures.push(`invalid schema row: ${entry.path}`);
  const matrixIndex = headers.indexOf("matrix_id");
  const statuses = headers.indexOf("status");
  const solveIndex = headers.indexOf("solve_ms");
  const passing = rows.filter((row) => row[statuses] === "pass" && Number(row[solveIndex]) > 0);
  // Coverage is a ranking policy, not a CSV validity requirement. Complete
  // sweeps may contain failed cases; those rows still belong in BEST selection.
  const expectedCount = datasetMatrixCounts.get(entry.dataset_id);
  if (!expectedCount) {
    failures.push(`unknown candidate dataset size: ${entry.dataset_id}`);
    continue;
  }
  if (rows.length !== expectedCount || rows.some((row) => row[matrixIndex]?.startsWith("generated/"))) {
    failures.push(`incomplete candidate: ${entry.backend_id}/${entry.dtype}/${entry.configuration_id}`);
    continue;
  }
  const key = `${operatorOf(entry.operator_id)}|${canonicalBackend(entry.backend_id)}|${datasetOf(entry.dataset_id)}|${entry.dtype}`;
  const expectedPrefix = `data/candidate-pool/${operatorOf(entry.operator_id)}/${canonicalBackend(entry.backend_id)}/${datasetOf(entry.dataset_id)}/`;
  if (!entry.path.startsWith(expectedPrefix)) failures.push(`candidate CSV is outside dataset scope: ${entry.path}`);
  const ids = rows.map((row) => row[matrixIndex]).sort();
  const minimums = candidateMinimums.get(key) || new Map();
  for (const row of rows) {
    const matrix = row[matrixIndex];
    if (row[statuses] !== "pass" || Number(row[solveIndex]) <= 0) continue;
    const solve = Number(row[solveIndex]);
    if (!minimums.has(matrix) || solve < minimums.get(matrix)) minimums.set(matrix, solve);
  }
  candidateMinimums.set(key, minimums);
  const previous = groups.get(key);
  if (previous && previous.join("\n") !== ids.join("\n")) {
    failures.push(`matrix-set mismatch: ${key}/${entry.configuration_id}`);
  } else if (!previous) groups.set(key, ids);
}
const publicCandidateMinimums = new Map();
for (const entry of manifest.submissions || []) {
  if (entry.selection_role !== "candidate") continue;
  const file = path.join(publicRoot, entry.path.replaceAll("/", path.sep));
  if (!fs.existsSync(file)) continue;
  const { headers, rows } = readCsv(file);
  const matrixIndex = headers.indexOf("matrix_id");
  const statusIndex = headers.indexOf("status");
  const solveIndex = headers.indexOf("solve_ms");
  const key = [
    operatorOf(entry.operator_id), canonicalBackend(entry.backend_id),
    datasetOf(entry.dataset_id), entry.dtype, entry.candidate_group,
  ].join("|");
  const minimums = publicCandidateMinimums.get(key) || new Map();
  for (const row of rows) {
    if (row[statusIndex] !== "pass") continue;
    const matrix = row[matrixIndex];
    const solve = Number(row[solveIndex]);
    if (!matrix || !Number.isFinite(solve) || solve <= 0) continue;
    if (!minimums.has(matrix) || solve < minimums.get(matrix)) minimums.set(matrix, solve);
  }
  publicCandidateMinimums.set(key, minimums);
}
for (const entry of manifest.submissions || []) {
  if (entry.method_id !== "cusparse-best") continue;
  const file = path.join(publicRoot, entry.path.replaceAll("/", path.sep));
  if (!fs.existsSync(file)) continue;
  const { headers, rows } = readCsv(file);
  const schemaIndex = headers.indexOf("schema_version");
  const baseFormatIndex = headers.indexOf("base_format");
  if (!headers.includes("solve_only_efficiency_percent")) {
    failures.push(`missing solve-only efficiency column: ${entry.path}`);
  }
  if (!headers.includes("failure_reason")) {
    failures.push(`missing failure reason column: ${entry.path}`);
  }
  const isCusparseCsrBest = entry.method_id === "cusparse-csr-best";
  if (entry.base_format !== "manual-selection" && !isCusparseCsrBest) {
    failures.push(`cuSPARSE BEST base format is not manual-selection: ${entry.path}`);
  }
  const matrixIndex = headers.indexOf("matrix_id");
  const solveIndex = headers.indexOf("solve_ms");
  const statusIndex = headers.indexOf("status");
  const candidateKey = `${operatorOf(entry.operator_id)}|${canonicalBackend(entry.backend_id)}|${datasetOf(entry.dataset_id)}|${entry.dtype}`;
  const minimums = candidateMinimums.get(candidateKey)
    || publicCandidateMinimums.get(`${candidateKey}|cusparse`);
  for (const row of rows) {
    if (row[schemaIndex] !== "2") failures.push(`invalid schema row: ${entry.path}`);
    if (row[baseFormatIndex] !== "manual-selection" && !(isCusparseCsrBest && row[baseFormatIndex] === "csr")) {
      failures.push(`cuSPARSE BEST row base format is not manual-selection: ${entry.path}`);
    }
    const expected = minimums?.get(row[matrixIndex]);
    if (row[statusIndex] !== "pass") {
      if (expected !== undefined) {
        failures.push(`BEST failed despite a passing candidate: ${entry.backend_id}/${entry.dtype}/${row[matrixIndex]}`);
      }
      continue;
    }
    if (expected === undefined || Math.abs(Number(row[solveIndex]) - expected) > 1e-9) {
      failures.push(`BEST is not candidate minimum: ${entry.backend_id}/${entry.dtype}/${row[matrixIndex]}`);
    }
  }
}
for (const entry of manifest.submissions || []) {
  if (!/^alphasparselib-csr-best$/i.test(entry.method_id)) continue;
  const file = path.join(publicRoot, entry.path.replaceAll("/", path.sep));
  if (!fs.existsSync(file)) continue;
  const { headers, rows } = readCsv(file);
  const baseFormatIndex = headers.indexOf("base_format");
  if (rows.some((row) => row[baseFormatIndex] !== "manual-selection")) {
    failures.push(`AlphaSparseLib BEST row base format is not manual-selection: ${entry.path}`);
  }
  if (entry.dataset_id !== "suitesparse_all") continue;
  const candidateKey = [operatorOf(entry.operator_id), canonicalBackend(entry.backend_id),
    datasetOf(entry.dataset_id), entry.dtype, "AlphaSparseLib-CSR"].join("|");
  const matrixIndex = headers.indexOf("matrix_id");
  const statusIndex = headers.indexOf("status");
  const solveIndex = headers.indexOf("solve_ms");
  for (const row of rows) {
    const expected = publicCandidateMinimums.get(candidateKey)?.get(row[matrixIndex]);
    if (row[statusIndex] === "pass") {
      if (expected === undefined || Math.abs(expected - Number(row[solveIndex])) > 1e-9) {
        failures.push(`AlphaSparse BEST is not candidate minimum: ${entry.backend_id}/${entry.dtype}/${row[matrixIndex]}`);
      }
    } else if (expected !== undefined) {
      failures.push(`AlphaSparse BEST failed despite a passing candidate: ${entry.backend_id}/${entry.dtype}/${row[matrixIndex]}`);
    }
  }
}
const observedCandidateScopes = new Map();
for (const entry of candidateManifest.submissions || []) {
  if (entry.candidate_group !== "cusparse") continue;
  const key = `${operatorOf(entry.operator_id)}|${canonicalBackend(entry.backend_id)}|${datasetOf(entry.dataset_id)}|${entry.dtype}`;
  if (!observedCandidateScopes.has(key)) observedCandidateScopes.set(key, new Set());
  observedCandidateScopes.get(key).add(entry.configuration_id);
}
for (const [key, configurations] of observedCandidateScopes) {
  const [operator, backend, dataset, dtype] = key.split("|");
  const expected = requiredForEntry({ backend_id: backend, dataset_id: dataset, dtype,
    operator_id: `${operator}.csr.${dtype}` });
  if ([...configurations].some((value) => !expected.has(value))) {
    failures.push(`unknown candidate configuration: ${key}`);
  }
  const publishesBest = (manifest.submissions || []).some((entry) =>
    entry.method_id === "cusparse-best" && operatorOf(entry.operator_id) === operator
      && canonicalBackend(entry.backend_id) === backend && datasetOf(entry.dataset_id) === dataset
      && entry.dtype === dtype,
  );
  if (publishesBest && (expected.size !== configurations.size
      || [...expected].some((value) => !configurations.has(value)))) {
    failures.push(`BEST uses incomplete candidate scope: ${key} (${configurations.size}/${expected.size})`);
  }
}
for (const file of walkCsv(path.join(publicRoot, "data", "results", "spmv"))) {
  if (!checkedFailureReasons.has(file)) readCsv(file);
  if (!publicPaths.has(path.resolve(file))) failures.push(`unindexed public CSV: ${file}`);
}
for (const file of walkCsv(path.join(publicRoot, "data", "candidate-pool"))) {
  if (!checkedFailureReasons.has(file)) readCsv(file);
  if (!candidatePaths.has(path.resolve(file))) failures.push(`unindexed candidate CSV: ${file}`);
}
const result = {
  public_submissions: (manifest.submissions || []).length,
  public_by_backend: (manifest.submissions || []).reduce((counts, entry) => {
    counts[entry.backend_id] = (counts[entry.backend_id] || 0) + 1;
    return counts;
  }, {}),
  cusparse_candidates_per_backend_dtype: required.size,
  failures,
};
console.log(JSON.stringify(result, null, 2));
if (failures.length) process.exitCode = 1;
