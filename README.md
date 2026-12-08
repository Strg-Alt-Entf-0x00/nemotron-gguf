# Nemotron ASR GGUF

An embeddable C++20 library for Nemotron ASR models in GGUF format. It exposes a C API and a small RAII-based C++ API; it does not include a command-line application, audio-file decoder, or microphone capture.

Applications provide mono, 16 kHz, floating-point PCM samples. Audio decoding, resampling, and capture can be handled by the application's preferred audio libraries.

## Requirements

- CMake 3.21 or newer
- A C++20 compiler
- Git, for fetching GGML

GGML is fetched from its upstream Git repository at the pinned `v0.15.1` tag. CUDA and Metal backends are optional; CPU-only is the default.

## Build and install

```powershell
cmake -S . -B build -DCMAKE_INSTALL_PREFIX=install
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
cmake --install build --config Release
```

For CUDA, configure with `-DGGML_CUDA=ON` and an installed CUDA toolkit. Metal is available on Apple platforms with `-DGGML_METAL=ON`.

On Windows, `build.bat` performs the same configure, build, and install steps. Use `build.bat debug` for a Debug build or `build.bat clean` to remove this project's `build` and `install` output directories.
For deployment, include the GGML runtime DLLs from `install/bin` beside the application executable.

## Use from an application

After installation, make the install prefix discoverable by CMake (for example, through `CMAKE_PREFIX_PATH`) and link the exported target:

```cmake
find_package(NemotronASR CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE Nemotron::ASR)
```

Basic C++ use:

```cpp
#include <nemotron/engine.hpp>

nemotron::Engine engine;
engine.load_model("models/gguf/model.gguf");

std::vector<float> pcm = obtain_mono_16khz_audio();
nemotron::AudioData audio(std::move(pcm));
nemotron::Result result = engine.transcribe(audio);
```

`AudioData` represents mono 16 kHz PCM. The engine rejects empty input, an incorrect sample rate, and buffers larger than the C API can accept. `Result` contains transcript text and token timing data.

The C API is available from `<nemotron/nemotron.h>`. Release `nemotron_result` values with `nemotron_result_free`; release the context with `nemotron_free`.

## Models and conversion tools

Model weights are not included. Use the scripts in `tools-py` to download model checkpoints or GGUF files and to prepare the conversion environment. Converted GGUF models are runtime inputs; the library does not assume a model directory or copy models during installation.

FireRed VAD, audio I/O, and microphone capture are intentionally separate dependencies. An embedding application may combine them with this ASR library as needed.
