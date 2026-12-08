/**
 * @file config.hpp
 * @brief Nemotron GGUF C++ - Central Configuration
 * 
 * All constants, defaults, and configuration parameters in one place.
 * Following modern C++ best practices for configuration management.
 * 
 * Design Philosophy:
 * - No hardcoded paths or model names
 * - Engine-agnostic: works with any Nemotron-compatible GGUF model
 * - Constants for validation and defaults, not restrictions
 * 
 * @author Nemotron Team
 * @date 2026-06-19 (Initial creation)
 */

#pragma once

#include <string>
#include <cstdint>
#include <array>
#include <thread>

namespace nemotron {
namespace config {

// ============================================================================
// AUDIO PROCESSING CONSTANTS
// ============================================================================

namespace audio {
    // Sample Rates
    inline constexpr uint32_t kNemotronSampleRateHz = 16000;       // Nemotron requires 16kHz
    inline constexpr uint32_t kDefaultInputSampleRateHz = 16000;
    
    // Audio Format
    inline constexpr uint32_t kChannels = 1;                        // Mono
    inline constexpr uint32_t kBitsPerSample = 16;
    
    // Mel Spectrogram (NeMo AudioToMelSpectrogramPreprocessor)
    inline constexpr uint32_t kMelBins = 128;
    inline constexpr uint32_t kFFTSize = 512;
    inline constexpr uint32_t kWindowLength = 400;                  // 25ms at 16kHz
    inline constexpr uint32_t kHopLength = 160;                     // 10ms at 16kHz
    
    // Processing Limits
    inline constexpr float kMinimumDurationSeconds = 0.1f;
    inline constexpr float kMaximumDurationSeconds = 60.0f;
    
    // Pre-emphasis (NeMo default)
    inline constexpr float kPreemphasisCoefficient = 0.97f;
    
    // Log epsilon for mel computation (NeMo: 2^-24)
    inline constexpr float kLogEpsilon = 1.0f / (1 << 24);          // ~5.96e-8
    
} // namespace audio

// ============================================================================
// MODEL CONFIGURATION
// ============================================================================

namespace model {
    // Model Architecture Constants (Nemotron 3.5 ASR Streaming)
    inline constexpr uint32_t kVocabSize = 13087;
    inline constexpr uint32_t kBlankTokenId = 13087;                // RNN-T blank
    inline constexpr uint32_t kTotalOutputs = kVocabSize + 1;       // vocab + blank
    
    // Encoder Dimensions (typical values for validation)
    inline constexpr uint32_t kEncoderDModel = 1024;
    inline constexpr uint32_t kEncoderLayers = 24;
    inline constexpr uint32_t kEncoderHeads = 8;
    inline constexpr uint32_t kEncoderHeadDim = 128;
    inline constexpr uint32_t kEncoderFFDim = 4096;
    inline constexpr uint32_t kEncoderSubsamplingFactor = 8;        // 8x downsampling
    inline constexpr uint32_t kEncoderSubsamplingChannels = 256;
    inline constexpr uint32_t kEncoderConvKernel = 9;
    
    // Predictor (LSTM)
    inline constexpr uint32_t kPredictorHidden = 640;
    inline constexpr uint32_t kPredictorLayers = 2;
    
    // Joint Network
    inline constexpr uint32_t kJointHidden = 640;
    
    // Frame Timing
    inline constexpr uint32_t kFrameDurationCentiseconds = 8;       // 80ms per encoder frame
    
    // Prompt Kernel (Language Selection)
    inline constexpr uint32_t kNumPrompts = 128;                    // 40 languages mapped
    inline constexpr uint32_t kPromptKernelIn = 1152;
    inline constexpr uint32_t kPromptKernelMid = 2048;
    
    // Streaming Context Presets (left/right attention frames)
    inline constexpr uint32_t kNumContextPresets = 4;
    
    // Default preset 0: balanced (56 left, 3 right)
    inline constexpr int32_t kDefaultContextLeft = 56;
    inline constexpr int32_t kDefaultContextRight = 3;
    
    // Architecture flags
    inline constexpr bool kXScaling = false;                        // No RelPos scaling
    inline constexpr bool kCausalDownsampling = true;               // Asymmetric padding
    
    // Model File Extension
    inline constexpr const char* kModelFileExtension = ".gguf";
    
} // namespace model

// ============================================================================
// TRANSCRIPTION CONFIGURATION
// ============================================================================

namespace transcription {
    // Decoding Parameters
    inline constexpr float kDefaultTemperature = 0.0f;              // Greedy decode
    inline constexpr uint64_t kDefaultRandomSeed = 12345;
    inline constexpr int32_t kDefaultBeamSize = 1;                  // Greedy
    
    // MAES Beam Search (requires beam_size > 1)
    inline constexpr bool kDefaultUseMAES = false;
    inline constexpr int32_t kDefaultMAESSteps = 2;
    inline constexpr float kDefaultMAESGamma = 2.3f;
    inline constexpr int32_t kDefaultMAESBeta = 2;
    
    // Streaming Configuration
    inline constexpr int32_t kDefaultChunkDurationSeconds = 1;      // 1s chunks
    inline constexpr int32_t kDefaultOverlapDurationSeconds = 0;    // 0.2s overlap
    inline constexpr int32_t kDefaultAttContextPreset = 0;          // Balanced
    
    // Default Language
    inline constexpr const char* kDefaultLanguage = "en";           // English (en-US)
    
    // Output Configuration
    inline constexpr bool kDefaultEnableWordTimestamps = true;
    inline constexpr bool kDefaultEnableTokenTimestamps = true;
    
} // namespace transcription

// ============================================================================
// OPTIMIZATION CONFIGURATION
// ============================================================================

namespace optimization {
    // Threading
    inline constexpr int32_t kDefaultThreadCount = 4;
    inline constexpr int32_t kMinThreadCount = 1;
    inline constexpr int32_t kMaxThreadCount = 32;
    
    // GPU Acceleration
    inline constexpr bool kEnableGPUDefault = true;
    inline constexpr bool kEnableFlashDefault = false;              // Conservative
    
    // Memory Management
    inline constexpr size_t kDefaultContextBufferSizeMB = 512;      // GGML context
    inline constexpr bool kEnableMemoryMapping = true;              // mmap GGUF
    
    // Streaming Cache
    inline constexpr size_t kEncoderCacheMaxFrames = 56;            // Max left context
    inline constexpr size_t kConvCacheFrames = 8;                   // Conv kernel - 1
    
} // namespace optimization

// ============================================================================
// LOGGING CONFIGURATION
// ============================================================================

namespace logging {
    enum class LogLevel : int {
        SILENT = 0,
        NORMAL = 1,
        VERBOSE = 2,
        DEBUG = 3
    };
    
    inline constexpr LogLevel kDefaultLogLevel = LogLevel::NORMAL;
    inline constexpr const char* kLogPrefix = "[Nemotron]";
    
} // namespace logging

// ============================================================================
// VERSION INFORMATION
// ============================================================================

namespace version {
    inline constexpr const char* kNemotronCppVersion = "1.0.0";
    inline constexpr const char* kArchitecture = "Cache-Aware FastConformer + RNN-T";
    inline constexpr const char* kModelFamily = "NVIDIA Nemotron 3.5 ASR";
    
    inline constexpr int32_t kVersionMajor = 1;
    inline constexpr int32_t kVersionMinor = 0;
    inline constexpr int32_t kVersionPatch = 0;
    
} // namespace version

// ============================================================================
// LANGUAGE CODES (40 supported languages)
// ============================================================================

namespace languages {
    // ISO 639-1 codes supported by Nemotron 3.5 ASR
    inline constexpr const char* kSupportedLanguages[] = {
        "en", "es", "zh", "hi", "ar", "fr", "de", "ja", "ru", "pt",
        "ko", "it", "nl", "pl", "tr", "uk", "ro", "el", "cs", "hu",
        "sv", "da", "fi", "nb", "sk", "hr", "bg", "lt", "th", "vi",
        "et", "lv", "sl", "he", "nn"
    };
    
    inline constexpr size_t kNumSupportedLanguages = 35;
    
    // Full locale codes (en-US, de-DE, etc.)
    inline constexpr const char* kSupportedLocales[] = {
        "en-US", "en-GB", "es-ES", "es-US", "zh-CN", "zh-TW",
        "hi-IN", "ar-AR", "fr-FR", "fr-CA", "de-DE", "ja-JP",
        "ru-RU", "pt-BR", "pt-PT", "ko-KR", "it-IT", "nl-NL",
        "pl-PL", "tr-TR", "uk-UA", "ro-RO", "el-GR", "cs-CZ",
        "hu-HU", "sv-SE", "da-DK", "fi-FI", "nb-NO", "nn-NO",
        "sk-SK", "hr-HR", "bg-BG", "lt-LT", "th-TH", "vi-VN",
        "et-EE", "lv-LV", "sl-SI", "he-IL"
    };
    
    inline constexpr size_t kNumSupportedLocales = 40;
    
} // namespace languages

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

// Check if language code is supported
inline bool is_language_supported(const char* lang_code) {
    if (!lang_code) return false;
    
    // Check ISO 639-1 codes
    for (size_t i = 0; i < languages::kNumSupportedLanguages; ++i) {
        if (std::string(lang_code) == languages::kSupportedLanguages[i]) {
            return true;
        }
    }
    
    // Check full locales
    for (size_t i = 0; i < languages::kNumSupportedLocales; ++i) {
        if (std::string(lang_code) == languages::kSupportedLocales[i]) {
            return true;
        }
    }
    
    return false;
}

// Get default thread count (use system CPU count)
inline int get_default_thread_count() {
    int n = std::thread::hardware_concurrency();
    if (n <= 0) n = optimization::kDefaultThreadCount;
    if (n > optimization::kMaxThreadCount) n = optimization::kMaxThreadCount;
    return n;
}

} // namespace config
} // namespace nemotron
