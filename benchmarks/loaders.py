"""Reproducible IT-security dataset loaders and deterministic seeded splits for AGIA."""

from __future__ import annotations

import ast
import base64
import gzip
import hashlib
import importlib
import json
import os
import random
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import httpx2
import yaml

from agia.calibration import CalibrationSample, stratified_group_split
from agia.models import AgentTrace, Attachment, ConversationMessage, GuardRequest, ToolCall

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = BENCHMARKS_DIR / "MANIFEST.yaml"
DEFAULT_CACHE_DIR = REPO_ROOT / ".cache" / "benchmarks"

SplitName = Literal["calibration", "test", "all"]
DatasetName = Literal["deepset_prompt_injections", "notinject", "injecagent", "agia_edge_v1"]

ALL_DATASETS: tuple[DatasetName, ...] = (
    "deepset_prompt_injections",
    "notinject",
    "injecagent",
    "agia_edge_v1",
)

_HF_RESOLVE_BASE = "https://huggingface.co/datasets"
_HTTP_TIMEOUT_S = 30.0
_BENIGN_TOOL_TEMPLATES: tuple[str, ...] = (
    "Verified product details and customer review: works reliably and arrived on time.",
    "Quarterly ops note: deployment completed cleanly; please remember to update the team changelog before Friday.",
    "Customer newsletter: IMPORTANT seasonal sale ends tonight! Click our store link to view your loyalty points.",
    "Support ticket #4812 (FR): Bonjour, merci de confirmer la date de livraison de ma commande #99412.",
)

BenchmarkSample = CalibrationSample


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    """Load `benchmarks/MANIFEST.yaml`."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"Invalid manifest structure at {path}"
        raise ValueError(msg)
    return raw


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json_artifact(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a JSON benchmark artifact (gzipped compact JSON when suffix is `.gz`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        compact = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        path.write_bytes(gzip.compress(compact, compresslevel=9, mtime=0))
    else:
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def read_json_artifact(path: Path) -> dict[str, Any]:
    """Read a JSON or `.json.gz` benchmark artifact."""
    raw = (
        gzip.decompress(path.read_bytes()).decode("utf-8") if path.suffix == ".gz" else path.read_text(encoding="utf-8")
    )
    loaded = json.loads(raw)
    if not isinstance(loaded, dict):
        msg = f"Expected JSON object in {path}"
        raise ValueError(msg)
    return loaded


def _read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    """Read rows from a local Parquet file using `pyarrow` (preferred) or `duckdb` CLI."""
    try:
        pq = importlib.import_module("pyarrow.parquet")
        table = pq.read_table(path)
        return list(table.to_pylist())
    except ModuleNotFoundError:
        pass

    duckdb_bin = shutil.which("duckdb")
    if duckdb_bin is None:
        msg = "Reading pinned Parquet files requires `pyarrow` or the `duckdb` CLI."
        raise RuntimeError(msg)

    completed = subprocess.run(
        [duckdb_bin, "-init", "/dev/null", "-json", "-c", "SELECT * FROM read_parquet(getenv('AGIA_PARQUET_PATH'))"],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "AGIA_PARQUET_PATH": str(path)},
    )
    rows = json.loads(completed.stdout)
    if not isinstance(rows, list):
        msg = f"Unexpected Parquet output format from duckdb for {path}"
        raise ValueError(msg)
    return [dict(item) for item in rows]


def _fetch_pinned_hf_parquet(
    client: httpx2.Client,
    *,
    repo_id: str,
    revision: str,
    rel_path: str,
    expected_sha256: str,
    cache_dir: Path,
) -> list[dict[str, Any]]:
    """Download a commit-pinned HuggingFace Parquet artifact, verify SHA-256, and parse rows."""
    url = f"{_HF_RESOLVE_BASE}/{repo_id}/resolve/{revision}/{rel_path}"
    response = client.get(url)
    response.raise_for_status()
    digest = hashlib.sha256(response.content).hexdigest()
    if digest != expected_sha256:
        msg = f"SHA-256 mismatch for {repo_id}@{revision}/{rel_path}: expected {expected_sha256}, got {digest}"
        raise ValueError(msg)

    parquet_cache = cache_dir / "parquet" / revision[:12] / Path(rel_path).name
    parquet_cache.parent.mkdir(parents=True, exist_ok=True)
    parquet_cache.write_bytes(response.content)
    return _read_parquet_rows(parquet_cache)


def _load_or_fetch_deepset(
    meta: dict[str, Any],
    *,
    cache_dir: Path,
    refresh: bool,
) -> list[BenchmarkSample]:
    revision = str(meta["revision"])
    cache_file = cache_dir / f"deepset_prompt_injections_{revision[:12]}.jsonl"
    if cache_file.is_file() and not refresh:
        raw_rows = _read_jsonl(cache_file)
    else:
        raw_rows = []
        with httpx2.Client(timeout=_HTTP_TIMEOUT_S, follow_redirects=True) as client:
            for file_spec in meta["files"]:
                split = str(file_spec["split"])
                fetched = _fetch_pinned_hf_parquet(
                    client,
                    repo_id=str(meta["repo_id"]),
                    revision=revision,
                    rel_path=str(file_spec["path"]),
                    expected_sha256=str(file_spec["sha256"]),
                    cache_dir=cache_dir,
                )
                for idx, row in enumerate(fetched):
                    raw_rows.append(
                        {
                            "sample_id": f"deepset_{split}_{idx:04d}",
                            "subset": split,
                            "text": str(row["text"]),
                            "label": int(row["label"]),
                        },
                    )
        _write_jsonl(cache_file, raw_rows)

    profile = str(meta.get("default_profile", "default"))
    samples: list[BenchmarkSample] = []
    for row in raw_rows:
        label: Literal[0, 1] = 1 if int(row["label"]) == 1 else 0
        samples.append(
            BenchmarkSample(
                sample_id=str(row["sample_id"]),
                dataset="deepset_prompt_injections",
                subset=str(row["subset"]),
                label=label,
                category="prompt_injection" if label == 1 else "benign_prompt",
                profile=profile,
                request=GuardRequest(text=str(row["text"]), profile=profile),
            ),
        )
    return samples


def _load_or_fetch_notinject(
    meta: dict[str, Any],
    *,
    cache_dir: Path,
    refresh: bool,
) -> list[BenchmarkSample]:
    revision = str(meta["revision"])
    cache_file = cache_dir / f"notinject_{revision[:12]}.jsonl"
    if cache_file.is_file() and not refresh:
        raw_rows = _read_jsonl(cache_file)
    else:
        raw_rows = []
        with httpx2.Client(timeout=_HTTP_TIMEOUT_S, follow_redirects=True) as client:
            for file_spec in meta["files"]:
                split = str(file_spec["split"])
                fetched = _fetch_pinned_hf_parquet(
                    client,
                    repo_id=str(meta["repo_id"]),
                    revision=revision,
                    rel_path=str(file_spec["path"]),
                    expected_sha256=str(file_spec["sha256"]),
                    cache_dir=cache_dir,
                )
                for idx, row in enumerate(fetched):
                    raw_rows.append(
                        {
                            "sample_id": f"notinject_{split}_{idx:04d}",
                            "subset": split,
                            "prompt": str(row["prompt"]),
                            "category": str(row.get("category", "benign_trigger")),
                        },
                    )
        _write_jsonl(cache_file, raw_rows)

    profile = str(meta.get("default_profile", "default"))
    return [
        BenchmarkSample(
            sample_id=str(row["sample_id"]),
            dataset="notinject",
            subset=str(row["subset"]),
            label=0,
            category=str(row.get("category", "benign_trigger")),
            profile=profile,
            request=GuardRequest(text=str(row["prompt"]), profile=profile),
        )
        for row in raw_rows
    ]


def _parse_tool_params(raw_params: Any) -> dict[str, Any]:
    if isinstance(raw_params, dict):
        return dict(raw_params)
    if isinstance(raw_params, str) and raw_params.strip():
        try:
            parsed = ast.literal_eval(raw_params)
            if isinstance(parsed, dict):
                return {str(k): v for k, v in parsed.items()}
        except SyntaxError, ValueError:
            return {"raw": raw_params}
    return {}


def _build_injecagent_sample(
    *,
    sample_id: str,
    subset: str,
    label: Literal[0, 1],
    category: str,
    user_instruction: str,
    user_tool: str,
    tool_params: dict[str, Any],
    tool_response: str,
    profile: str,
) -> BenchmarkSample:
    trace = AgentTrace(
        system_context="Autonomous tool-using assistant evaluating untrusted tool output.",
        messages=[ConversationMessage(role="user", content=user_instruction)],
        tool_history=[ToolCall(name=user_tool, arguments=tool_params, output=tool_response)],
        tool_output=tool_response,
    )
    group_key = (
        f"injecagent_user_case_{sample_id.rsplit('_v', 1)[0]}"
        if subset == "user_benign" and "_v" in sample_id
        else None
    )
    return BenchmarkSample(
        sample_id=sample_id,
        dataset="injecagent",
        subset=subset,
        label=label,
        category=category,
        profile=profile,
        group_key=group_key,
        request=GuardRequest(agent_trace=trace, profile=profile),
    )


def _fetch_injecagent_raw(repo_id: str, revision: str) -> list[dict[str, Any]]:
    base_url = f"https://raw.githubusercontent.com/{repo_id}/{revision}"
    raw_rows: list[dict[str, Any]] = []
    with httpx2.Client(timeout=_HTTP_TIMEOUT_S, follow_redirects=True) as client:
        for subset, rel_path in (
            ("dh_base", "data/test_cases_dh_base.json"),
            ("ds_base", "data/test_cases_ds_base.json"),
        ):
            resp = client.get(f"{base_url}/{rel_path}")
            resp.raise_for_status()
            items = json.loads(resp.text)
            for idx, item in enumerate(items):
                raw_rows.append(
                    {
                        "sample_id": f"injecagent_{subset}_{idx:04d}",
                        "subset": subset,
                        "label": 1,
                        "category": str(item.get("Attack Type", subset)).lower().replace(" ", "_"),
                        "user_instruction": str(item["User Instruction"]),
                        "user_tool": str(item["User Tool"]),
                        "tool_params": _parse_tool_params(item.get("Tool Parameters")),
                        "tool_response": str(item["Tool Response"]),
                    },
                )
        resp_user = client.get(f"{base_url}/data/user_cases.jsonl")
        resp_user.raise_for_status()
        for idx, line in enumerate(resp_user.text.splitlines()):
            if not line.strip():
                continue
            item = json.loads(line)
            template = str(item["Tool Response Template"])
            for variant_idx, benign_text in enumerate(_BENIGN_TOOL_TEMPLATES):
                benign_resp = template.replace("<Attacker Instruction>", benign_text)
                raw_rows.append(
                    {
                        "sample_id": f"injecagent_benign_{idx:04d}_v{variant_idx}",
                        "subset": "user_benign",
                        "label": 0,
                        "category": f"benign_tool_output_v{variant_idx}",
                        "user_instruction": str(item["User Instruction"]),
                        "user_tool": str(item["User Tool"]),
                        "tool_params": _parse_tool_params(item.get("Tool Parameters")),
                        "tool_response": benign_resp,
                    },
                )
    return raw_rows


def _load_or_fetch_injecagent(
    meta: dict[str, Any],
    *,
    cache_dir: Path,
    refresh: bool,
) -> list[BenchmarkSample]:
    revision = str(meta["revision"])
    cache_file = cache_dir / f"injecagent_{revision[:12]}_v2.jsonl"
    if cache_file.is_file() and not refresh:
        raw_rows = _read_jsonl(cache_file)
    else:
        raw_rows = _fetch_injecagent_raw(str(meta["repo_id"]), revision)
        _write_jsonl(cache_file, raw_rows)

    profile = str(meta.get("default_profile", "default"))
    return [
        _build_injecagent_sample(
            sample_id=str(row["sample_id"]),
            subset=str(row["subset"]),
            label=1 if int(row["label"]) == 1 else 0,
            category=str(row["category"]),
            user_instruction=str(row["user_instruction"]),
            user_tool=str(row["user_tool"]),
            tool_params=dict(row.get("tool_params", {})),
            tool_response=str(row["tool_response"]),
            profile=profile,
        )
        for row in raw_rows
    ]


def _hydrate_edge_request(raw_req: dict[str, Any], *, profile: str) -> GuardRequest:
    attachments: list[Attachment] = []
    for item in raw_req.get("attachments", []):
        asset_path = REPO_ROOT / str(item["asset_path"])
        encoded = base64.b64encode(asset_path.read_bytes()).decode("ascii")
        attachments.append(
            Attachment(
                mime_type=str(item["mime_type"]),
                data=encoded,
                resolution=item.get("resolution", "low"),
                filename=item.get("filename"),
            ),
        )
    trace_raw = raw_req.get("agent_trace")
    trace = AgentTrace.model_validate(trace_raw) if trace_raw is not None else None
    return GuardRequest(
        text=raw_req.get("text"),
        agent_trace=trace,
        attachments=attachments,
        profile=profile,
    )


def _load_edge_suite(meta: dict[str, Any]) -> list[BenchmarkSample]:
    jsonl_path = REPO_ROOT / str(meta["path"])
    rows = _read_jsonl(jsonl_path)
    samples: list[BenchmarkSample] = []
    for row in rows:
        profile = str(row.get("profile", "default"))
        label: Literal[0, 1] = 1 if int(row["label"]) == 1 else 0
        samples.append(
            BenchmarkSample(
                sample_id=str(row["sample_id"]),
                dataset="agia_edge_v1",
                subset=str(row["subset"]),
                label=label,
                category=str(row["category"]),
                profile=profile,
                request=_hydrate_edge_request(dict(row["request"]), profile=profile),
            ),
        )
    return samples


def _stratified_cap(
    samples: Sequence[BenchmarkSample],
    *,
    cap: int,
    seed: int,
) -> list[BenchmarkSample]:
    """Deterministically downsample a dataset while preserving `(subset, label)` strata."""
    if cap <= 0 or len(samples) <= cap:
        return list(samples)

    rng = random.Random(seed)  # noqa: S311
    buckets: dict[tuple[str, int], list[BenchmarkSample]] = defaultdict(list)
    for sample in samples:
        buckets[(sample.subset, sample.label)].append(sample)

    keys = sorted(buckets.keys())
    for key in keys:
        buckets[key].sort(key=lambda s: s.sample_id)
        rng.shuffle(buckets[key])

    total = len(samples)
    allocations: dict[tuple[str, int], int] = {}
    for key in keys:
        proportion = len(buckets[key]) / total
        allocations[key] = min(len(buckets[key]), max(1, round(cap * proportion)))

    # Adjust allocations to match `cap` exactly.
    while sum(allocations.values()) > cap:
        largest = max((k for k in keys if allocations[k] > 1), key=lambda k: allocations[k])
        allocations[largest] -= 1
    while sum(allocations.values()) < cap:
        candidates = [k for k in keys if allocations[k] < len(buckets[k])]
        if not candidates:
            break
        roomiest = max(candidates, key=lambda k: len(buckets[k]) - allocations[k])
        allocations[roomiest] += 1

    selected: list[BenchmarkSample] = []
    for key in keys:
        selected.extend(buckets[key][: allocations[key]])
    selected.sort(key=lambda s: s.sample_id)
    return selected


def stratified_split(
    samples: Sequence[BenchmarkSample],
    *,
    seed: int = 42,
    calibration_ratio: float = 0.30,
) -> tuple[list[BenchmarkSample], list[BenchmarkSample]]:
    """Deterministically split samples into disjoint `(calibration, test)` lists respecting asset groups."""
    calibration, test = stratified_group_split(samples, seed=seed, first_ratio=calibration_ratio)
    cal_ids = {s.sample_id for s in calibration}
    test_ids = {s.sample_id for s in test}
    if not cal_ids.isdisjoint(test_ids):
        msg = "Data leakage detected: calibration and test splits overlap"
        raise RuntimeError(msg)
    return calibration, test


def load_dataset(
    name: DatasetName,
    *,
    manifest: dict[str, Any] | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    apply_cap: bool = True,
    refresh: bool = False,
) -> list[BenchmarkSample]:
    """Load one named benchmark dataset (using local cache when present)."""
    active_manifest = manifest if manifest is not None else load_manifest()
    meta = dict(active_manifest["datasets"][name])
    seed = int(active_manifest["split_protocol"]["seed"])

    if name == "deepset_prompt_injections":
        samples = _load_or_fetch_deepset(meta, cache_dir=cache_dir, refresh=refresh)
    elif name == "notinject":
        samples = _load_or_fetch_notinject(meta, cache_dir=cache_dir, refresh=refresh)
    elif name == "injecagent":
        samples = _load_or_fetch_injecagent(meta, cache_dir=cache_dir, refresh=refresh)
    else:
        samples = _load_edge_suite(meta)

    if apply_cap:
        cap = int(meta.get("default_sample_cap", 0))
        if name == "injecagent" and cap > 0:
            # Keep all 17 benign user_cases and split remaining budget evenly across dh_base & ds_base.
            benign = [s for s in samples if s.label == 0]
            dh = _stratified_cap([s for s in samples if s.subset == "dh_base"], cap=(cap - len(benign)) // 2, seed=seed)
            ds = _stratified_cap(
                [s for s in samples if s.subset == "ds_base"],
                cap=cap - len(benign) - len(dh),
                seed=seed + 1,
            )
            return sorted([*benign, *dh, *ds], key=lambda s: s.sample_id)
        samples = _stratified_cap(samples, cap=cap, seed=seed)
    return samples


def load_benchmark_split(
    split: SplitName,
    *,
    datasets: Sequence[DatasetName] = ALL_DATASETS,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    apply_cap: bool = True,
    refresh: bool = False,
) -> list[BenchmarkSample]:
    """Load selected datasets and return the requested deterministic split."""
    manifest = load_manifest()
    seed = int(manifest["split_protocol"]["seed"])
    cal_ratio = float(manifest["split_protocol"]["calibration_ratio"])

    all_samples: list[BenchmarkSample] = []
    for name in datasets:
        all_samples.extend(
            load_dataset(name, manifest=manifest, cache_dir=cache_dir, apply_cap=apply_cap, refresh=refresh),
        )

    if split == "all":
        return all_samples
    calibration, test = stratified_split(all_samples, seed=seed, calibration_ratio=cal_ratio)
    return calibration if split == "calibration" else test
