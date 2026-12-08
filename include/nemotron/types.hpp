// types.hpp - Modern C++ types and wrappers for Nemotron ASR
//
// Provides RAII wrappers and modern C++ interfaces over the C API

#pragma once

#include <nemotron/nemotron.h>
#include <nemotron/config.hpp>
#include <string>
#include <vector>
#include <memory>
#include <stdexcept>
#include <cstdlib>

namespace nemotron {

// ============================================================================
// Exception Types
// ============================================================================

class NemotronException : public std::runtime_error {
public:
    explicit NemotronException(const std::string& msg) : std::runtime_error(msg) {}
};

class ModelLoadException : public NemotronException {
public:
    explicit ModelLoadException(const std::string& path) 
        : NemotronException("Failed to load Nemotron model: " + path) {}
};

class TranscriptionException : public NemotronException {
public:
    explicit TranscriptionException(const std::string& msg)
        : NemotronException("Transcription failed: " + msg) {}
};

class LanguageNotSupportedException : public NemotronException {
public:
    explicit LanguageNotSupportedException(const std::string& lang_code)
        : NemotronException("Language not supported: " + lang_code) {}
};

// ============================================================================
// Backend Selection
// ============================================================================

enum class Backend {
    AUTO,    // Auto-detect (CUDA > Metal > CPU)
    CPU,     // Force CPU backend
    CUDA,    // Force CUDA GPU (NVIDIA)
    METAL    // Force Metal GPU (Apple)
};

// ============================================================================
// Configuration
// ============================================================================

struct Config {
    int n_threads = config::optimization::kDefaultThreadCount;
    bool use_flash = config::optimization::kEnableFlashDefault;
    int verbosity = static_cast<int>(config::logging::kDefaultLogLevel);
    bool use_gpu = config::optimization::kEnableGPUDefault;
    Backend backend = Backend::AUTO;
    int gpu_device = 0;
    
    // Streaming configuration
    int att_context_preset = config::transcription::kDefaultAttContextPreset;
    
    // Language selection
    std::string language = config::transcription::kDefaultLanguage;
    
    // Decoding options
    float temperature = config::transcription::kDefaultTemperature;
    uint64_t seed = config::transcription::kDefaultRandomSeed;
    int beam_size = config::transcription::kDefaultBeamSize;
    
    // MAES beam decoding
    bool use_maes = config::transcription::kDefaultUseMAES;
    int maes_num_steps = config::transcription::kDefaultMAESSteps;
    float maes_gamma = config::transcription::kDefaultMAESGamma;
    int maes_beta = config::transcription::kDefaultMAESBeta;
    
    // Streaming processing
    int chunk_seconds = config::transcription::kDefaultChunkDurationSeconds;
    int overlap_seconds = config::transcription::kDefaultOverlapDurationSeconds;
    
    // Convert to C API params
    nemotron_context_params to_c_params() const {
        nemotron_context_params params = nemotron_context_default_params();
        params.n_threads = n_threads;
        params.use_flash = use_flash;
        params.verbosity = verbosity;
        
        // Backend-based GPU selection
        if (backend == Backend::CPU) {
            params.use_gpu = false;
        } else if (backend == Backend::AUTO) {
            params.use_gpu = use_gpu;
        } else {
            params.use_gpu = true;
        }
        
        params.att_context_preset = att_context_preset;
        params.language = language.c_str();
        
        return params;
    }
    
    // Get backend name for display
    std::string backend_name() const {
        switch (backend) {
            case Backend::AUTO: return "AUTO";
            case Backend::CPU: return "CPU";
            case Backend::CUDA: return "CUDA";
            case Backend::METAL: return "Metal";
            default: return "Unknown";
        }
    }
};

// ============================================================================
// Token Data
// ============================================================================

struct TokenData {
    int id;                    // Token ID
    std::string text;          // Decoded text
    int64_t t0;               // Start time (centiseconds)
    int64_t t1;               // End time (centiseconds)
    float probability;         // Confidence [0,1]
    
    // Convenience: time in seconds
    double start_sec() const { return t0 / 100.0; }
    double end_sec() const { return t1 / 100.0; }
    double duration_sec() const { return (t1 - t0) / 100.0; }
};

// ============================================================================
// Word Data
// ============================================================================

struct WordData {
    std::string text;          // Word text
    int64_t t0;               // Start time (centiseconds)
    int64_t t1;               // End time (centiseconds)
    float probability;         // Mean confidence [0,1]
    
    // Convenience: time in seconds
    double start_sec() const { return t0 / 100.0; }
    double end_sec() const { return t1 / 100.0; }
    double duration_sec() const { return (t1 - t0) / 100.0; }
};

// ============================================================================
// Transcription Result
// ============================================================================

struct Result {
    std::string text;                    // Full transcript
    std::vector<TokenData> tokens;       // Per-token timing
    std::vector<WordData> words;         // Per-word timing
    
    // Statistics
    int num_tokens() const { return static_cast<int>(tokens.size()); }
    int num_words() const { return static_cast<int>(words.size()); }
    double duration_sec() const {
        if (tokens.empty()) return 0.0;
        return tokens.back().end_sec();
    }
    
    // Mean confidence
    float mean_confidence() const {
        if (tokens.empty()) return 0.0f;
        float sum = 0.0f;
        for (const auto& t : tokens) sum += t.probability;
        return sum / tokens.size();
    }
};

// ============================================================================
// Audio Data
// ============================================================================

struct AudioData {
    std::vector<float> samples;                                        // 16 kHz mono PCM
    int sample_rate = config::audio::kNemotronSampleRateHz;
    
    AudioData() = default;
    AudioData(const float* data, size_t n) {
        if (n > 0 && data == nullptr) {
            throw std::invalid_argument("Audio data pointer must not be null");
        }
        if (n > 0) {
            samples.assign(data, data + n);
        }
    }
    AudioData(std::vector<float>&& s) : samples(std::move(s)) {}
    
    size_t size() const { return samples.size(); }
    const float* data() const { return samples.data(); }
    std::vector<float>& data_mutable() { return samples; }
    double duration_sec() const { 
        return samples.size() / static_cast<double>(sample_rate); 
    }
};

// ============================================================================
// RAII Context Wrapper
// ============================================================================

namespace detail {
    
struct ContextDeleter {
    void operator()(nemotron_context* ctx) const {
        if (ctx) nemotron_free(ctx);
    }
};

struct ResultDeleter {
    void operator()(nemotron_result* r) const {
        nemotron_result_free(r);
    }
};

} // namespace detail

using ContextPtr = std::unique_ptr<nemotron_context, detail::ContextDeleter>;
using ResultPtr = std::unique_ptr<nemotron_result, detail::ResultDeleter>;

// ============================================================================
// Helper Functions
// ============================================================================

inline Result convert_result(const nemotron_result* r) {
    if (!r) throw TranscriptionException("Null result");
    
    Result result;
    if (r->text) {
        result.text = r->text;
    }
    
    // Convert tokens
    result.tokens.reserve(r->n_tokens);
    for (int i = 0; i < r->n_tokens; ++i) {
        const auto& t = r->tokens[i];
        TokenData td;
        td.id = t.id;
        td.text = t.text;
        td.t0 = t.t0;
        td.t1 = t.t1;
        td.probability = t.p;
        result.tokens.push_back(td);
    }
    
    // Convert words
    result.words.reserve(r->n_words);
    for (int i = 0; i < r->n_words; ++i) {
        const auto& w = r->words[i];
        WordData wd;
        wd.text = w.text;
        wd.t0 = w.t0;
        wd.t1 = w.t1;
        wd.probability = w.p;
        result.words.push_back(wd);
    }
    
    return result;
}

} // namespace nemotron
