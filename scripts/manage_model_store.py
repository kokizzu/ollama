#!/usr/bin/env python3
"""Plan and safely remove explicitly selected tags from a local Ollama store."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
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


def blob_path(digest: str, model_store: Path = MODEL_STORE) -> Path:
    prefix, separator, value = digest.partition(":")
    if prefix != "sha256" or not separator or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"unsupported model layer digest: {digest}")
    return model_store / "blobs" / f"{prefix}-{value}"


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


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    if not path.parent.is_dir():
        raise FileNotFoundError(f"plan directory is missing: {path.parent}")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as destination:
            temporary_path = Path(destination.name)
            json.dump(value, destination, indent=2, sort_keys=True)
            destination.write("\n")
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def partial_plan_paths(quarantine_root: Path) -> dict[str, Any]:
    digests = [item.strip() for item in os.environ.get("OLLAMA_PARTIAL_DIGESTS", "").split(",") if item.strip()]
    if not digests:
        raise ValueError("set OLLAMA_PARTIAL_DIGESTS to explicit sha256 digests")
    if len(digests) != len(set(digests)):
        raise ValueError("OLLAMA_PARTIAL_DIGESTS contains duplicate digests")

    model_store = MODEL_STORE.resolve()
    blobs_dir = model_store / "blobs"
    entries: list[dict[str, Any]] = []
    destinations: set[Path] = set()
    sources: set[Path] = set()
    for digest in digests:
        blob = blob_path(digest, model_store)
        partial = blob.with_name(f"{blob.name}-partial")
        if not partial.is_file() or partial.is_symlink():
            raise FileNotFoundError(f"selected partial model blob is missing or unsafe: {partial}")
        files = [partial, *sorted(blobs_dir.glob(f"{partial.name}-*"))]
        for source in files:
            if not source.is_file() or source.is_symlink():
                raise ValueError(f"partial worker state is not a regular file: {source}")
            resolved_source = source.resolve()
            if not resolved_source.is_relative_to(blobs_dir.resolve()):
                raise ValueError(f"partial file escapes the model blob directory: {source}")
            destination = quarantine_root / source.name
            if destination in destinations or resolved_source in sources:
                raise ValueError("partial quarantine selection contains duplicate paths")
            destinations.add(destination)
            sources.add(resolved_source)
            metadata = source.stat()
            entries.append(
                {
                    "source": str(resolved_source),
                    "destination": str(destination),
                    "size": metadata.st_size,
                    "mtime_ns": metadata.st_mtime_ns,
                    "sha256": sha256_file(source),
                    "moved": False,
                }
            )

    return {
        "schema_version": 1,
        "state": "planned",
        "model_store": str(model_store),
        "quarantine_root": str(quarantine_root),
        "digests": digests,
        "files": entries,
    }


def load_partial_plan(plan_path: Path, model_store: Path = MODEL_STORE) -> dict[str, Any]:
    plan_path = plan_path.expanduser()
    if plan_path.is_symlink() or not plan_path.is_file():
        raise FileNotFoundError(f"partial quarantine plan is missing or unsafe: {plan_path}")
    plan_path = plan_path.resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("schema_version") != 1:
        raise ValueError(f"unsupported partial quarantine plan: {plan_path}")
    if plan.get("model_store") != str(model_store.resolve()):
        raise ValueError("partial quarantine plan targets a different model store")
    if plan.get("plan_path") != str(plan_path.resolve()):
        raise ValueError("partial quarantine plan was moved or renamed")
    if not isinstance(plan.get("files"), list) or not plan["files"]:
        raise ValueError("partial quarantine plan has no selected files")
    validate_plan_entries(plan, model_store)
    return plan


def validate_plan_entries(plan: dict[str, Any], model_store: Path = MODEL_STORE) -> None:
    model_store = model_store.resolve()
    blobs_dir = (model_store / "blobs").resolve()
    quarantine_root = Path(str(plan.get("quarantine_root", ""))).resolve()
    if quarantine_root.is_relative_to(model_store):
        raise ValueError("quarantine directory must be outside the active model store")
    plan_path = Path(str(plan.get("plan_path", ""))).resolve()
    if plan_path.is_relative_to(model_store) or plan_path.is_relative_to(quarantine_root):
        raise ValueError("partial quarantine plan must be outside the model store and quarantine directory")
    digests = plan.get("digests")
    if not isinstance(digests, list) or not digests or len(digests) != len(set(digests)):
        raise ValueError("partial quarantine plan has invalid digest selection")
    partial_names: set[str] = set()
    for digest in digests:
        blob = blob_path(str(digest), model_store)
        partial = blob.with_name(f"{blob.name}-partial")
        partial_names.add(partial.name)

    planned_sources: set[Path] = set()
    planned_destinations: set[Path] = set()
    for entry in plan["files"]:
        if not isinstance(entry, dict):
            raise ValueError("partial quarantine plan has an invalid file entry")
        source = Path(str(entry.get("source", ""))).resolve()
        destination = Path(str(entry.get("destination", ""))).resolve()
        if source.parent != blobs_dir:
            raise ValueError(f"planned source is outside the blob directory: {source}")
        if not any(source.name == partial_name or source.name.startswith(f"{partial_name}-") for partial_name in partial_names):
            raise ValueError(f"planned source is not one of the selected partial files: {source}")
        if destination.parent != quarantine_root:
            raise ValueError(f"planned destination is outside the quarantine directory: {destination}")
        if destination != quarantine_root / source.name:
            raise ValueError(f"planned destination does not match its source filename: {destination}")
        if source in planned_sources:
            raise ValueError(f"duplicate source path in partial quarantine plan: {source}")
        if destination in planned_destinations:
            raise ValueError(f"duplicate destination path in partial quarantine plan: {destination}")
        planned_sources.add(source)
        planned_destinations.add(destination)


def validate_plan_sources(plan: dict[str, Any], model_store: Path = MODEL_STORE) -> None:
    validate_plan_entries(plan, model_store)
    blobs_dir = (model_store.resolve() / "blobs").resolve()
    expected_sources: set[Path] = set()
    for digest in plan.get("digests", []):
        blob = blob_path(str(digest), model_store.resolve())
        partial = blob.with_name(f"{blob.name}-partial")
        expected_sources.add(partial.resolve())
        expected_sources.update(path.resolve() for path in sorted(blobs_dir.glob(f"{partial.name}-*")))
    planned_sources = {Path(str(entry["source"])).resolve() for entry in plan["files"]}
    if planned_sources != expected_sources:
        raise RuntimeError("partial files changed since planning; create and review a new plan")

    for entry in plan["files"]:
        source = Path(str(entry["source"]))
        metadata = source.stat()
        if source.is_symlink() or metadata.st_size != int(entry["size"]) or metadata.st_mtime_ns != int(entry["mtime_ns"]):
            raise RuntimeError(f"partial file changed since planning: {source}")
        if sha256_file(source) != entry["sha256"]:
            raise RuntimeError(f"partial file content changed since planning: {source}")


def plan_partials() -> int:
    plan_path = Path(os.environ.get("OLLAMA_PARTIAL_PLAN", "")).expanduser()
    quarantine_root = Path(os.environ.get("OLLAMA_PARTIAL_QUARANTINE_ROOT", "")).expanduser()
    if not os.environ.get("OLLAMA_PARTIAL_PLAN") or not os.environ.get("OLLAMA_PARTIAL_QUARANTINE_ROOT"):
        raise ValueError("set OLLAMA_PARTIAL_PLAN and OLLAMA_PARTIAL_QUARANTINE_ROOT")
    if plan_path.exists() or plan_path.is_symlink() or quarantine_root.exists() or quarantine_root.is_symlink():
        raise FileExistsError("partial quarantine plan or destination already exists")
    plan_path = plan_path.resolve()
    quarantine_root = quarantine_root.resolve()
    if quarantine_root.parent.stat().st_dev != (MODEL_STORE / "blobs").stat().st_dev:
        raise ValueError("quarantine destination must be on the model store filesystem")

    plan = partial_plan_paths(quarantine_root)
    model_store = MODEL_STORE.resolve()
    if plan_path.is_relative_to(model_store) or plan_path.is_relative_to(quarantine_root):
        raise ValueError("partial quarantine plan must be outside the model store and quarantine directory")
    plan["plan_path"] = str(plan_path)
    validate_plan_entries(plan, MODEL_STORE)
    write_json_atomic(plan_path, plan)
    print(f"Plan file: {plan_path}")
    print(f"Model store: {plan['model_store']}")
    print(f"Quarantine directory: {quarantine_root}")
    print("Exact reviewed moves:")
    for entry in plan["files"]:
        print(f"  {entry['source']} -> {entry['destination']} ({format_bytes(int(entry['size']))}; sha256 {entry['sha256']})")
    print(f"Total selected files: {len(plan['files'])}")
    print("Plan only; model-store files were not moved.")
    return 0


def quarantine_partials() -> int:
    plan_path = Path(os.environ.get("OLLAMA_PARTIAL_PLAN", "")).expanduser()
    if not os.environ.get("OLLAMA_PARTIAL_PLAN"):
        raise ValueError("set OLLAMA_PARTIAL_PLAN to the reviewed plan file")
    plan = load_partial_plan(plan_path, MODEL_STORE)
    plan_path = plan_path.resolve()
    if plan.get("state") not in {"planned", "quarantining"}:
        raise ValueError(f"partial quarantine plan is not pending: {plan.get('state')}")
    quarantine_root = Path(str(plan["quarantine_root"]))
    if plan.get("state") == "planned":
        validate_plan_sources(plan, MODEL_STORE)
        if quarantine_root.exists() or quarantine_root.is_symlink():
            raise FileExistsError(f"quarantine destination already exists: {quarantine_root}")
        plan["state"] = "quarantining"
        write_json_atomic(plan_path, plan)

    if quarantine_root.is_symlink() or (quarantine_root.exists() and not quarantine_root.is_dir()):
        raise ValueError(f"quarantine destination is not a directory: {quarantine_root}")
    if not quarantine_root.exists():
        quarantine_root.mkdir()
    if quarantine_root.stat().st_dev != (MODEL_STORE / "blobs").stat().st_dev:
        raise ValueError("quarantine destination is not on the model store filesystem")

    expected_destinations = {Path(str(entry["destination"])) for entry in plan["files"]}
    if any(path not in expected_destinations for path in quarantine_root.iterdir()):
        raise ValueError(f"quarantine directory contains unplanned files: {quarantine_root}")
    for entry in plan["files"]:
        source = Path(str(entry["source"]))
        destination = Path(str(entry["destination"]))
        source_exists = source.exists()
        destination_exists = destination.exists()
        if destination.is_symlink():
            raise RuntimeError(f"quarantine destination is a symlink: {destination}")
        if source_exists == destination_exists:
            raise RuntimeError(f"partial file has an ambiguous source/quarantine state: {source}")
        current = source if source_exists else destination
        metadata = current.stat()
        if current.is_symlink() or metadata.st_size != int(entry["size"]) or sha256_file(current) != entry["sha256"]:
            raise RuntimeError(f"partial file changed since planning: {current}")
        if source_exists:
            if metadata.st_mtime_ns != int(entry["mtime_ns"]):
                raise RuntimeError(f"partial file modification time changed since planning: {source}")
            os.replace(source, destination)
        entry["moved"] = True
        write_json_atomic(plan_path, plan)

    plan["state"] = "quarantined"
    write_json_atomic(plan_path, plan)
    print(f"Quarantined {len(plan['files'])} reviewed files under {quarantine_root}")
    print(f"Rollback: make -s model-store-rollback-partials OLLAMA_MODEL_STORE={MODEL_STORE} OLLAMA_PARTIAL_PLAN={plan_path}")
    return 0


def rollback_partials() -> int:
    plan_path = Path(os.environ.get("OLLAMA_PARTIAL_PLAN", "")).expanduser()
    if not os.environ.get("OLLAMA_PARTIAL_PLAN"):
        raise ValueError("set OLLAMA_PARTIAL_PLAN to the quarantine plan file")
    plan = load_partial_plan(plan_path, MODEL_STORE)
    plan_path = plan_path.resolve()
    if plan.get("state") not in {"quarantining", "quarantined"}:
        raise ValueError(f"partial quarantine plan is not recoverable: {plan.get('state')}")

    quarantine_root = Path(str(plan["quarantine_root"]))
    if quarantine_root.is_symlink() or (quarantine_root.exists() and not quarantine_root.is_dir()):
        raise ValueError(f"quarantine destination is not a safe directory: {quarantine_root}")
    if quarantine_root.exists():
        expected_destinations = {Path(str(entry["destination"])) for entry in plan["files"]}
        if any(path not in expected_destinations for path in quarantine_root.iterdir()):
            raise ValueError(f"quarantine directory contains unplanned files: {quarantine_root}")
    for entry in plan["files"]:
        source = Path(str(entry["source"]))
        destination = Path(str(entry["destination"]))
        source_exists = source.exists()
        destination_exists = destination.exists()
        if source_exists == destination_exists:
            raise RuntimeError(f"partial file has an ambiguous source/quarantine state: {source}")
        current = source if source_exists else destination
        metadata = current.stat()
        if current.is_symlink() or metadata.st_size != int(entry["size"]) or sha256_file(current) != entry["sha256"]:
            raise RuntimeError(f"partial content changed since planning: {current}")

    for entry in plan["files"]:
        source = Path(str(entry["source"]))
        destination = Path(str(entry["destination"]))
        if destination.exists():
            os.replace(destination, source)
        entry["moved"] = False
        write_json_atomic(plan_path, plan)
    plan["state"] = "rolled_back"
    write_json_atomic(plan_path, plan)
    if quarantine_root.exists():
        quarantine_root.rmdir()
    print(f"Restored {len(plan['files'])} exact partial files; quarantine directory is empty.")
    return 0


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
    modes = {
        "plan": plan,
        "apply": apply,
        "verify": verify,
        "verify-partials": verify_partials,
        "plan-partials": plan_partials,
        "quarantine-partials": quarantine_partials,
        "rollback-partials": rollback_partials,
    }
    if len(sys.argv) != 2 or sys.argv[1] not in modes:
        print(f"usage: {sys.argv[0]} {{{','.join(modes)}}}", file=sys.stderr)
        return 2
    try:
        return modes[sys.argv[1]]()
    except (OSError, RuntimeError, ValueError, urllib.error.URLError, json.JSONDecodeError) as error:
        print(f"model-store operation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
