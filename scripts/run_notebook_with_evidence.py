#!/usr/bin/env python3
"""Execute a notebook cell by cell and persist evidence after every cell."""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def run_command(command):
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            check=False,
            text=True,
            timeout=30,
        )
    except Exception as exc:
        return f"{command!r} failed: {exc}\n"
    output = result.stdout
    if result.stderr:
        output += "\nSTDERR:\n" + result.stderr
    return output


def write_system_snapshot(path):
    lines = [
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"cwd: {Path.cwd()}",
        f"python: {sys.executable}",
        f"python_version: {sys.version}",
        f"platform: {platform.platform()}",
        "",
        "environment:",
        json.dumps(
            {
                key: value
                for key, value in os.environ.items()
                if key
                in {
                    "CUDA_VISIBLE_DEVICES",
                    "PYTORCH_CUDA_ALLOC_CONF",
                    "RAY_memory_usage_threshold",
                    "RAY_ADDRESS",
                    "VIRTUAL_ENV",
                    "CONDA_PREFIX",
                }
            },
            indent=2,
            sort_keys=True,
        ),
        "",
        "nvidia-smi:",
        run_command(["nvidia-smi"]),
        "",
        "ray:",
        run_command(
            [
                sys.executable,
                "-c",
                "import ray; print(ray.__version__); print(ray.is_initialized())",
            ]
        ),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def append_log(log_path, message):
    with log_path.open("a", encoding="utf-8") as f:
        f.write(message.rstrip() + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "notebook",
        nargs="?",
        default="notebooks/madewithml.ipynb",
        help="Notebook path to execute.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for the executed notebook and logs.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="Per-cell timeout in seconds.",
    )
    parser.add_argument(
        "--allow-errors",
        action="store_true",
        help="Continue after Python exceptions inside cells.",
    )
    parser.add_argument(
        "--start-cell",
        type=int,
        default=0,
        help="First notebook cell index to execute.",
    )
    parser.add_argument(
        "--stop-cell",
        type=int,
        default=None,
        help="Last notebook cell index to execute, inclusive.",
    )
    args = parser.parse_args()

    notebook_path = Path(args.notebook).resolve()
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = Path(args.output_dir).resolve() if args.output_dir else Path("runs") / "notebook-evidence" / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    executed_path = output_dir / notebook_path.name
    log_path = output_dir / "run.log"
    system_path = output_dir / "system.txt"

    write_system_snapshot(system_path)
    nb = nbformat.read(notebook_path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=args.timeout,
        kernel_name=nb.metadata.get("kernelspec", {}).get("name", "python3"),
        allow_errors=args.allow_errors,
        resources={"metadata": {"path": str(notebook_path.parent)}},
    )

    append_log(log_path, f"notebook: {notebook_path}")
    append_log(log_path, f"executed_notebook: {executed_path}")
    append_log(log_path, f"system_snapshot: {system_path}")

    status = 0
    started_at = time.time()
    try:
        with client.setup_kernel():
            for index, cell in enumerate(nb.cells):
                if index < args.start_cell:
                    continue
                if args.stop_cell is not None and index > args.stop_cell:
                    break
                if cell.get("cell_type") != "code":
                    continue
                source = "".join(cell.get("source", "")).strip().splitlines()
                first_line = source[0] if source else "<empty>"
                append_log(log_path, f"START cell={index} first_line={first_line!r}")
                cell_start = time.time()
                try:
                    client.execute_cell(cell, index)
                except Exception:
                    status = 1
                    append_log(log_path, f"FAILED cell={index}")
                    append_log(log_path, traceback.format_exc())
                    nbformat.write(nb, executed_path)
                    break
                finally:
                    elapsed = time.time() - cell_start
                    append_log(log_path, f"END cell={index} seconds={elapsed:.1f}")
                    nbformat.write(nb, executed_path)
    except Exception:
        status = 1
        append_log(log_path, "KERNEL_OR_RUNNER_FAILURE")
        append_log(log_path, traceback.format_exc())
        nbformat.write(nb, executed_path)

    total = time.time() - started_at
    append_log(log_path, f"FINISHED status={status} seconds={total:.1f}")
    print(f"Evidence directory: {output_dir}")
    print(f"Executed notebook: {executed_path}")
    print(f"Run log: {log_path}")
    print(f"System snapshot: {system_path}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
