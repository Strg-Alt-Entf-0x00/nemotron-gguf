# Nemotron ASR GGUF

An embeddable C++20 library for Nemotron ASR models in GGUF format. It exposes a C API, a small RAII-based C++ API, and a native conversion API/CLI. It does not include an audio-file decoder or microphone capture.

Applications provide mono, 16 kHz, floating-point PCM samples. Audio decoding, resampling, and capture can be handled by the application's preferred audio libraries.

## Requirements

- CMake 3.21 or newer
- A C++20 compiler
- Git, for fetching GGML

GGML is fetched from its upstream Git repository at the pinned `v1.3.0` tag.
CUDA and Metal backends are optional; CPU-only is the default. On x86
platforms, GGML builds ISA-specific CPU backends and chooses the best available
at runtime; set `-DGGML_CPU_ALL_VARIANTS=OFF` to disable this.

## Build and install

On Windows, the build script configures, builds, tests, and installs the CPU
backend by default:

```powershell
.\build.ps1
.\build.ps1 -Configuration Debug
.\build.ps1 -Backend CUDA
```

For other platforms, configure and build with CMake 3.21 or newer, then run
CTest and install using the generated build directory:

```sh
cmake -S . -B <build-directory> -DCMAKE_BUILD_TYPE=Release
cmake --build <build-directory> --parallel
ctest --test-dir <build-directory> --output-on-failure
cmake --install <build-directory>
```

CUDA requires an installed CUDA toolkit and `-DGGML_CUDA=ON`; Metal is
available on Apple platforms with `-DGGML_METAL=ON`.

For deployment on Windows, include the GGML runtime DLLs from the installation
binary directory beside the application executable. Build logs include a
timestamp and the selected backend.

## Use from an application

After installation, make the install prefix discoverable by CMake (for example, through `CMAKE_PREFIX_PATH`) and link the exported target:

```cmake
find_package(NemotronASR CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE Nemotron::ASR)
```

The installed package also exports `Nemotron::Converter`. The native converter
CLI is installed as `nemotron-convert`:

```text
nemotron-convert --source <local-checkpoint> --output <model.gguf>
```

The native API and CLI support only the official
`nvidia/nemotron-3.5-asr-streaming-0.6b` `.nemo` source and its Q8_0
profile. The source is SHA-256-pinned and the converter rejects any other
checkpoint. It reads the gzip-compressed tar, nested Torch ZIP, bounded
pickle metadata, SentencePiece model, and tensor storage views without
launching Python or executing pickle code. It emits a temporary GGUF and
atomically publishes it only after GGUF validation. Existing output files
are preserved unless an explicit future overwrite option is added.

The available `.nemo` fixture is 2,368,284,501 bytes with SHA-256
`210214ed94039bf6bfbb9a047c7fa289628db75b103e2bf6381fa78285436a74`.
The native converter validates this fingerprint before reading archive
contents. The local fixture has been converted and differential-checked
against the reference Q8_0 GGUF: all 657 tensor names, shapes and types
match; all tensor payloads match except the analytically regenerated
positional encoding (maximum difference 2.44e-4) and a 1.86e-9 filterbank
rounding difference. A CPU runtime smoke test produced the expected English
transcript.

Basic C++ use:

```cpp
#include <nemotron/engine.hpp>

nemotron::Engine engine;
engine.load_model("path/to/model.gguf");

std::vector<float> pcm = obtain_mono_16khz_audio();
nemotron::AudioData audio(std::move(pcm));
nemotron::Result result = engine.transcribe(audio);
```

`AudioData` represents mono 16 kHz PCM. The engine rejects empty input, an incorrect sample rate, and buffers larger than the C API can accept. `Result` contains transcript text and token timing data.

The C API is available from `<nemotron/nemotron.h>`. Release `nemotron_result` values with `nemotron_result_free`; release the context with `nemotron_free`.

## Models and conversion tools

Model weights are not included in the public source. `tools-py` contains
separate downloader and legacy upstream-converter scripts; the native
`nemotron-convert` tool does not invoke them. Converted GGUF models are runtime
inputs; the library does not assume a model directory or copy models during
installation.

FireRed VAD, audio I/O, and microphone capture are intentionally separate dependencies. An embedding application may combine them with this ASR library as needed.

## Local baseline (2026-12-08, 19:30 CET)

Nemotron GGUF speech inference now produces usable English and word timings. Results below use the q8_0 model, Release builds, 8 CPU threads, and all 73 utterances (481.035 seconds) from the `hf-internal-testing/librispeech_asr_dummy` validation fixture. These are speech results, not a singing/lyrics evaluation.

| Runtime | WER vs LibriSpeech text | Aggregate RTF | Audio throughput | Exact normalized transcripts vs NeMo |
|---|---:|---:|---:|---:|
| C++ CPU | 5.22% | 0.227 | 4.40x realtime | 70/73 |
| C++ CUDA (RTX 3060) | 5.39% | 0.182 | 5.50x realtime | 71/73 |
| NeMo 3.0.0 / PyTorch 2.15 CPU | 5.56% | 0.057 | 17.47x realtime | reference |

Each C++ utterance was timed three times and scored using its median; NeMo was timed once per utterance. NeMo ran CPU-only in the available environment. On this setup the NeMo reference was about 4.0x faster than C++ CPU and 3.2x faster than C++ CUDA by aggregate RTF. Model load times in this run were 2.65 s (C++ CPU), 2.04 s (C++ CUDA), and 25.4 s (NeMo); load times are separate from inference RTF and can vary with cache/system state.

All WER values use the same 1,169 LibriSpeech reference words. The small WER difference in favor of C++ on this fixture should not be taken as evidence that quantization generally improves accuracy.

All emitted word spans are bounded by the input clip. C++ word-boundary differences against NeMo have a 0 ms median and an 80 ms p95 end-boundary error (clip-edge clipping); this measures parity with NeMo alignments, **not** accuracy against human-annotated timing gold. The GGUF output omits NeMo's `<en-US>` control markers. No licensed singing corpus with lyric gold was evaluated, so karaoke lyric accuracy remains unverified.

The benchmark used the 0.6B q8_0 GGUF (SHA-256
`d9dbb5c12b7017cbad8a7b97ae4436891596d4521bb2da2a8505d49f3a8ed73a`) on
Windows with a Ryzen 7 9800X3D / RTX 3060 12 GB, MSVC 19.50, CUDA 13.3, and
GGML 1.2.0. Individual audio fixtures and raw benchmark artifacts are not
distributed with the public source. The Hugging Face dataset card does not
clearly state a license; verify its terms before redistributing its files.

## GGML 1.3 update

The runtime pins GGML v1.3.0. Its FastConformer attention now uses
`ggml_flash_attn_ext` with the query-dependent relative-position bias and
context-window mask combined as the additive attention mask. This avoids
materializing the separate attention-score, softmax, and value-product
intermediates. Fused attention is enabled by default; the C API's
`use_flash=false` setting keeps the unfused reference path available. The
scheduler starts at GGML's default graph capacity and uses v1.3's in-place
growth when needed. Encoder graph metadata is sized from the actual GGML
tensor and graph overhead instead of reserving 512 MiB.
CPU inference uses GGML's backend registry, so runtime-selected CPU ISA
variants work through the same backend API as optional GPU backends. The
converter's established Q8_0 profile is unchanged: PTQ1_0 and alternate
BF16 compute paths are not enabled without model-specific accuracy and
throughput validation.

The existing 2026-12-08 benchmark above used GGML 1.2.0 and the previous
attention path; it is historical and does not measure this update.

Local GGML 1.3.0 reruns (2026-12-17) on the same fixture measured:

| Runtime | WER | Aggregate RTF |
|---|---:|---:|
| CPU (native) | 5.218% | 0.233 |
| CUDA (RTX 3060, SM86) | 5.389% | 0.211-0.240 |

The CPU result matches the historical WER and is close to its 0.227 RTF;
this is not evidence of a CPU speedup. Two complete CUDA runs had the same
WER as the historical CUDA result, but varied from 0.211 to 0.240 RTF versus
0.182 historically. The timing spread and machine-dependent conditions do
not support a GPU speedup claim. The CUDA validation build targeted SM86
for the local RTX 3060; this is not a change to the project's default CUDA
architecture selection.

Runtime-selected x86 CPU variants were also tested. Their results were
noisy, and stable paired samples showed no measurable improvement over the
native CPU backend. In a separate six-utterance CUDA comparison, fused and
unfused attention produced identical transcripts; fused attention measured
0.202 RTF versus 0.257 RTF unfused on that subset. This focused comparison
does not establish a general performance gain.

## License

The software is provided under the
[PolyForm Noncommercial License 1.0.0](LICENSE). For commercial licensing,
contact the project owner through
[GitHub](https://github.com/Strg-Alt-Entf-0x00).

Nemotron model weights are governed by NVIDIA's separate OpenMDW-1.1 terms and
are not included in this repository. Review the model card before downloading
or using them. The installed package also includes the full MIT license for
its GGML v1.3.0 dependency; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
