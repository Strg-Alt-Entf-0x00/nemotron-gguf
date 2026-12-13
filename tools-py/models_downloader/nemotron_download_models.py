#!/usr/bin/env python3
"""Download official Nemotron NeMo source and GGUF model files."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_REPO = "nvidia/nemotron-3.5-asr-streaming-0.6b"
SOURCE_FILE = "nemotron-3.5-asr-streaming-0.6b.nemo"


def select_files(repo_files: set[str], model_format: str) -> list[tuple[str, str]]:
    selected: list[tuple[str, str]] = []
    if model_format in ("py", "all"):
        if SOURCE_FILE not in repo_files:
            raise RuntimeError(f"Source checkpoint not found in {MODEL_REPO}: {SOURCE_FILE}")
        selected.append(("py", SOURCE_FILE))
    if model_format in ("gguf", "all"):
        gguf_files = sorted(name for name in repo_files if name.lower().endswith(".gguf"))
        if not gguf_files:
            raise RuntimeError(f"No GGUF files found in {MODEL_REPO}")
        selected.extend(("gguf", name) for name in gguf_files)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--format",
        choices=("gguf", "py", "all"),
        default="gguf",
        help="Download all available GGUF files, the NeMo source checkpoint, or both (default: gguf)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / ".models",
        help="Root directory for model files (default: project model storage)",
    )
    parser.add_argument("--list", action="store_true", help="List selected files without downloading")
    parser.add_argument("--force", action="store_true", help="Force re-download existing files")
    args = parser.parse_args()

    model_info = HfApi().model_info(MODEL_REPO, revision="main")
    repo_files = {item.rfilename for item in model_info.siblings or []}
    selected = select_files(repo_files, args.format)
    print(f"Repository: {MODEL_REPO} ({model_info.sha})")

    for model_format, filename in selected:
        destination = args.output_root / model_format
        if args.list:
            print(f"{model_format}: {filename}")
            continue
        destination.mkdir(parents=True, exist_ok=True)
        downloaded = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=filename,
            revision=model_info.sha,
            local_dir=str(destination),
            force_download=args.force,
        )
        print(f"Downloaded {filename} -> {downloaded}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
