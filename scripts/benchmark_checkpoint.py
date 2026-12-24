#!/usr/bin/env python3
"""Make validated atomic snapshots of growing benchmark JSONL files."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = (REPO_ROOT / "benchmarks" / "results").resolve()


def inspect_paths(source, destination, results_root=RESULTS_ROOT):
    source = Path(source)
    destination = Path(destination)
    if not source.is_absolute() or not destination.is_absolute():
        raise ValueError("source and destination must be absolute paths")
    if not source.exists() or not stat.S_ISREG(source.lstat().st_mode):
        raise ValueError("source must be an existing regular file")
    results_root = Path(results_root).resolve(strict=True)
    parent = destination.parent.resolve(strict=True)
    try:
        parent.relative_to(results_root)
    except ValueError as exc:
        raise ValueError(f"destination must be inside {results_root}") from exc
    if destination.is_symlink():
        raise ValueError("destination must not be a symlink")
    if destination.exists() and not stat.S_ISREG(destination.lstat().st_mode):
        raise ValueError("existing destination must be a regular file")
    return source, destination


def plan(source, destination, results_root=RESULTS_ROOT):
    src, dst = inspect_paths(source, destination, results_root)
    src_stat = src.stat()
    dst_stat = dst.stat() if dst.exists() else None
    return {
        "source": str(src),
        "source_size_bytes": src_stat.st_size,
        "destination": str(dst),
        "destination_exists": dst_stat is not None,
        "destination_size_bytes": dst_stat.st_size if dst_stat else None,
        "operation": "copy complete JSONL records to a temporary file, verify, then atomically replace destination",
    }


def snapshot_bytes(source):
    data = Path(source).read_bytes()
    if data and not data.endswith(b"\n"):
        last_newline = data.rfind(b"\n")
        data = data[: last_newline + 1] if last_newline >= 0 else b""
    for line_number, line in enumerate(data.splitlines(), 1):
        try:
            json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on complete line {line_number}: {exc}") from exc
    return data


def apply(source, destination, replace=False, results_root=RESULTS_ROOT):
    details = plan(source, destination, results_root)
    if details["destination_exists"] and not replace:
        raise FileExistsError(f"destination already exists; inspect the plan and use --replace: {destination}")
    data = snapshot_bytes(source)
    dest = Path(destination)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if temporary.read_bytes() != data:
            raise RuntimeError("temporary checkpoint content did not match source snapshot")
        os.replace(temporary, dest)
        directory_fd = os.open(dest.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    details["snapshot_size_bytes"] = len(data)
    details["snapshot_records"] = len(data.splitlines())
    details["snapshot_sha256"] = hashlib.sha256(data).hexdigest()
    details["verified_atomic_copy"] = True
    return details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("plan", "apply"))
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    operation = plan if args.stage == "plan" else apply
    if args.stage == "plan":
        result = operation(args.source, args.destination)
    else:
        result = operation(args.source, args.destination, args.replace)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
