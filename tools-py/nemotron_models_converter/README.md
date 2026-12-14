# Legacy Python Nemotron GGUF converter

This is the legacy upstream Python conversion wrapper. It is not the native
`nemotron-convert` API/CLI and is not invoked by it. The native tool fails
closed for `.nemo` and other Python/Pickle-backed checkpoints.

This project uses NVIDIA's `NeMo-Speech.cpp` ASR converter rather than
maintaining a fork of its checkpoint conversion code. The upstream checkout is
pinned to the commit in `UPSTREAM_COMMIT.txt`; it is downloaded locally by the
converter launcher and is not included in this project.

The local wrapper selects the Nemotron RNNT head, defaults to the downloaded
`.nemo` checkpoint, and writes a block-layout GGUF in a separate converted-model
location so it does not overwrite downloaded model files. The C++ loader
accepts the upstream `asr.*` metadata and NeMo tensor names while retaining
support for the project's existing GGUF naming.

Run `tools-py\nemotron_convert_model_gguf.bat` to fetch the pinned source and
install its Python requirements in an isolated Python 3.12 environment on
first use. The converter dependencies and source checkpoint are separate from
the C++ runtime.

Use `tools-py\nemotron_convert_model_gguf.bat --outtype q4_k` or `--outtype f16` to
choose another output type supported by this runtime. Override the source or
destination with `tools-py\nemotron_convert_model_gguf.bat <source> --outfile
<output.gguf>`.

The upstream converter is Apache-2.0 licensed; the Nemotron checkpoint remains
under OpenMDW-1.1. The pinned checkout contains the upstream license and notices.
