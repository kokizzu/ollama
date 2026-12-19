#!/usr/bin/env python3
"""Plan and safely remove explicitly selected tags from a local Ollama store."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import benchmark_matrix as benchmark


MODEL_STORE = benchmark.MODEL_STORE.resolve()
MANIFEST_ROOT = MODEL_STORE / "manifests"
RUNNER = Path(os.environ.get("OLLAMA_REMOVE_RUNNER", str(benchmark.FORK_BIN))).expanduser()
if not RUNNER.is_absolute():
    RUNNER = (benchmark.ROOT / RUNNER).resolve()


def selected_models() -> list[str]:
    models = [item.strip() for item in os.environ.get("OLLAMA_REMOVE_MODELS", "").split(",") if item.strip()]
    if not models:
        raise ValueError("set OLLAMA_REMOVE_MODELS to an explicit comma-separated tag list")
    if len(models) != len(set(models)):
        raise ValueError("OLLAMA_REMOVE_MODELS contains duplicate tags")
    for model in models:
        path = benchmark.model_manifest_path(model, MODEL_STORE)
        if path is None or not path.resolve().is_relative_to(MANIFEST_ROOT.resolve()):
            raise ValueError(f"invalid or unsafe model tag: {model}")
    return models


def manifest_path(model: str) -> Path:
    path = benchmark.model_manifest_path(model, MODEL_STORE)
    if path is None:
        raise ValueError(f"invalid model tag: {model}")
    return path


def load_manifest(path: Path, require_layers: bool = False) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"invalid Ollama manifest: {path}")
    layers = value.get("layers")
    if layers is None and not require_layers:
        value["layers"] = []
    elif not isinstance(layers, list) or (require_layers and not layers):
        raise ValueError(f"invalid Ollama manifest layers: {path}")
    return value


def manifest_files() -> list[Path]:
    if not MANIFEST_ROOT.is_dir():
        raise FileNotFoundError(f"model manifests are missing: {MANIFEST_ROOT}")
    return sorted(path for path in MANIFEST_ROOT.rglob("*") if path.is_file())


def tag_from_path(path: Path) -> str:
    parts = list(path.relative_to(MANIFEST_ROOT).parts)
    if parts and "." in parts[0]:
        parts.pop(0)
    if not parts:
        return str(path)
    tag = parts.pop()
    if parts and parts[0] == "library":
        parts.pop(0)
    return f"{'/'.join(parts)}:{tag}"


def blob_path(digest: str) -> Path:
    prefix, separator, value = digest.partition(":")
    if prefix != "sha256" or not separator or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"unsupported model layer digest: {digest}")
    return MODEL_STORE / "blobs" / f"{prefix}-{value}"


def layer_references(paths: list[Path]) -> dict[str, set[Path]]:
    references: dict[str, set[Path]] = defaultdict(set)
    for path in paths:
        for layer in load_manifest(path)["layers"]:
            if not isinstance(layer, dict):
                raise ValueError(f"invalid layer entry in manifest: {path}")
            digest = str(layer.get("digest", ""))
            blob_path(digest)
            references[digest].add(path.resolve())
    return references


def format_bytes(value: int) -> str:
    return f"{value / (1024 ** 3):.2f} GiB ({value:,} bytes)"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plan() -> int:
    models = selected_models()
    paths = manifest_files()
    selected_paths = {model: manifest_path(model).resolve() for model in models}
    missing = [model for model, path in selected_paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"selected model tags are not installed: {', '.join(missing)}")

    references = layer_references(paths)
    selected_path_set = set(selected_paths.values())
    reclaimable: dict[str, int] = {}
    print(f"Model store: {MODEL_STORE}")
    print(f"Available before: {format_bytes(shutil.disk_usage(MODEL_STORE).free)}")
    print("Exact removal selection:")
    for model, path in selected_paths.items():
        print(f"  tag: {model}")
        print(f"  manifest (remove): {path}")
        manifest = load_manifest(path, require_layers=True)
        for layer in manifest["layers"]:
            digest = str(layer.get("digest", ""))
            blob = blob_path(digest)
            if not blob.is_file():
                raise FileNotFoundError(f"manifest layer is missing: {blob}")
            actual_size = blob.stat().st_size
            declared_size = int(layer.get("size", actual_size))
            if declared_size != actual_size:
                raise ValueError(f"manifest/blob size mismatch for {digest}: {declared_size} != {actual_size}")
            shared_elsewhere = references[digest] - selected_path_set
            if shared_elsewhere:
                disposition = f"keep (also referenced by {len(shared_elsewhere)} other manifest(s))"
            else:
                disposition = "remove if no concurrent store changes occur"
                reclaimable[digest] = actual_size
            print(f"  layer {layer.get('mediaType', 'unknown')}: {blob} — {format_bytes(actual_size)}; {disposition}")

    print(f"Estimated reclaimable layer data: {format_bytes(sum(reclaimable.values()))}")
    remaining = sorted(tag_from_path(path) for path in paths if path.resolve() not in selected_path_set)
    print(f"Tags retained ({len(remaining)}): {', '.join(remaining)}")
    print("Rollback: re-pull the exact tags from their registry if you later want them back.")
    print("Plan only; no model-store files or running services were changed.")
    return 0


def delete_tag(server: benchmark.OllamaProcess, model: str) -> None:
    request = urllib.request.Request(
        f"{server.base_url}/api/delete",
        data=json.dumps({"model": model}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="DELETE",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        response.read()


def apply() -> int:
    models = selected_models()
    for model in models:
        path = manifest_path(model)
        if not path.is_file():
            raise FileNotFoundError(f"selected model tag disappeared before removal: {model}")
    if not RUNNER.is_file():
        raise FileNotFoundError(f"temporary local Ollama runner is missing: {RUNNER}")

    print(f"Starting a temporary local Ollama process for {MODEL_STORE}; installed service is not used.", flush=True)
    with benchmark.OllamaProcess(RUNNER) as server:
        available = benchmark.get_tags(server)
        missing = [model for model in models if model not in available]
        if missing:
            raise RuntimeError(f"selected tags are not visible to the temporary Ollama process: {', '.join(missing)}")
        for model in models:
            print(f"Removing {model} ...", flush=True)
            delete_tag(server, model)
            if model in benchmark.get_tags(server):
                raise RuntimeError(f"Ollama still lists the model after deletion: {model}")
            print(f"Removed {model}.", flush=True)

    return verify()


def verify() -> int:
    models = selected_models()
    remaining_paths = manifest_files()
    present = [model for model in models if manifest_path(model).is_file()]
    remaining = sorted(tag_from_path(path) for path in remaining_paths)
    print(f"Model store: {MODEL_STORE}")
    print(f"Available now: {format_bytes(shutil.disk_usage(MODEL_STORE).free)}")
    print(f"Selected tags remaining: {', '.join(present) if present else 'none'}")
    print(f"Other tags present ({len(remaining)}): {', '.join(remaining)}")
    if present:
        raise RuntimeError(f"model removal verification failed: {', '.join(present)}")
    return 0


def verify_partials() -> int:
    digests = [item.strip() for item in os.environ.get("OLLAMA_PARTIAL_DIGESTS", "").split(",") if item.strip()]
    if not digests:
        raise ValueError("set OLLAMA_PARTIAL_DIGESTS to explicit sha256 digests")

    blobs_dir = MODEL_STORE / "blobs"
    for digest in digests:
        blob = blob_path(digest)
        partial = blob.with_name(f"{blob.name}-partial")
        if not partial.is_file():
            raise FileNotFoundError(f"selected partial model blob is missing: {partial}")
        actual = sha256_file(partial)
        expected = digest.partition(":")[2]
        size = partial.stat().st_size
        print(f"Partial model blob: {partial}")
        print(f"Size: {format_bytes(size)}")
        print(f"Expected sha256: {expected}")
        print(f"Computed sha256: {actual}")
        print(f"Content hash matches: {'yes' if actual == expected else 'no'}")
        for worker in sorted(blobs_dir.glob(f"{partial.name}-*")):
            print(f"Partial worker state: {worker} ({worker.stat().st_size} bytes)")
    print("Verification only; no model-store files were changed.")
    return 0


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in {"plan", "apply", "verify", "verify-partials"}:
        print(f"usage: {sys.argv[0]} {{plan|apply|verify|verify-partials}}", file=sys.stderr)
        return 2
    try:
        return {"plan": plan, "apply": apply, "verify": verify, "verify-partials": verify_partials}[sys.argv[1]]()
    except (OSError, RuntimeError, ValueError, urllib.error.URLError, json.JSONDecodeError) as error:
        print(f"model-store operation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
