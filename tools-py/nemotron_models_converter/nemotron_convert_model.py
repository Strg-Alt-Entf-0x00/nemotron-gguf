#!/usr/bin/env python3
"""Convert this project's NeMo ASR checkpoint with the pinned NVIDIA converter."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONVERTER_DIR = Path(__file__).resolve().parent
UPSTREAM_DIR = CONVERTER_DIR / ".upstream"
SUPPORTED_OUTTYPES = ("q8_0", "q4_k", "f16")


def main() -> int:
    config = json.loads((CONVERTER_DIR / "converter_config.json").read_text(encoding="utf-8"))
    pinned_commit = (CONVERTER_DIR / "UPSTREAM_COMMIT.txt").read_text(encoding="ascii").strip()
    default_output = ROOT / config["output"]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        nargs="?",
        default=str(ROOT / config["source"]),
        help="local .nemo checkpoint or a supported Hugging Face repository ID",
    )
    parser.add_argument(
        "--outfile",
        type=Path,
        help=f"output GGUF path (default: {config['output']})",
    )
    parser.add_argument(
        "--outtype",
        choices=SUPPORTED_OUTTYPES,
        default="q8_0",
        help="weight precision/quantization supported by this runtime (default: q8_0)",
    )
    args = parser.parse_args()

    if not (UPSTREAM_DIR / "convert_model.py").is_file():
        parser.error("NVIDIA converter is not set up; run tools-py\\nemotron_convert_model_gguf.bat")

    try:
        actual_commit = subprocess.run(
            ["git", "-C", str(UPSTREAM_DIR), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        parser.error(f"cannot verify NVIDIA converter checkout: {error}")
    if actual_commit != pinned_commit:
        parser.error(
            f"NVIDIA converter checkout is {actual_commit}, expected pinned commit {pinned_commit}; "
            "rerun tools-py\\nemotron_convert_model_gguf.bat"
        )

    source = Path(args.source).expanduser()
    if source.exists():
        source = source.resolve()
    output = args.outfile or default_output.with_name(
        default_output.name.replace(".q8_0.gguf", f".{args.outtype}.gguf")
    )
    if not output.is_absolute():
        output = ROOT / output
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_name(
        f".{output.stem}.tmp-{uuid.uuid4().hex}{output.suffix}"
    )

    command = [
        sys.executable,
        str(UPSTREAM_DIR / "convert_model.py"),
        str(source),
        "--outfile",
        str(temporary_output),
        "--architecture",
        "asr",
        "--head-type",
        config["head_type"],
        "--outtype",
        args.outtype,
        "--q8-layout",
        "block",
    ]
    try:
        subprocess.run(command, cwd=ROOT, check=True)
        if not temporary_output.is_file() or temporary_output.stat().st_size == 0:
            raise RuntimeError(
                f"converter completed without creating a non-empty output: {temporary_output}"
            )
        temporary_output.replace(output)
    finally:
        if temporary_output.exists():
            temporary_output.unlink()
    print(f"GGUF ready: {output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"nemotron_convert_model.py: error: {error}", file=sys.stderr)
        raise SystemExit(1)
