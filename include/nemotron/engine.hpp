// engine.hpp - Modern C++ wrapper for Nemotron ASR Engine
//
// Provides a clean, RAII-based interface to the Nemotron C API

#pragma once

#include <nemotron/types.hpp>
#include <string>
#include <vector>
#include <memory>
#include <cstdlib>
#include <limits>

namespace nemotron {

// ============================================================================
// Nemotron ASR Engine
// ============================================================================

class Engine {
public:
    Engine() = default;
    ~Engine() = default;
    
    // Non-copyable, movable
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    Engine(Engine&&) = default;
    Engine& operator=(Engine&&) = default;
    
    // ========================================================================
    // Model Loading
    // ========================================================================
    
    /// Load GGUF model from file
    void load_model(const std::string& model_path, const Config& config = Config()) {
        auto params = config.to_c_params();
        ctx_.reset(nemotron_init_from_file(model_path.c_str(), params));
        
        if (!ctx_) {
            throw ModelLoadException(model_path);
        }
        
        // Store config for later use
        config_ = config;
        
        // Apply decoding settings
        apply_decoding_config();
    }
    
    /// Check if model is loaded
    bool is_loaded() const { return ctx_ != nullptr; }
    
    /// Get model info
    int vocab_size() const { 
        check_loaded();
        return nemotron_n_vocab(ctx_.get()); 
    }
    
    int blank_id() const {
        check_loaded();
        return nemotron_blank_id(ctx_.get());
    }
    
    int sample_rate() const {
        check_loaded();
        return nemotron_sample_rate(ctx_.get());
    }
    
    int n_mels() const {
        check_loaded();
        return nemotron_n_mels(ctx_.get());
    }
    
    int frame_dur_cs() const {
        check_loaded();
        return nemotron_frame_dur_cs(ctx_.get());
    }
    
    std::string token_to_str(int token_id) const {
        check_loaded();
        const char* s = nemotron_token_to_str(ctx_.get(), token_id);
        return s ? s : "";
    }
    
    // ========================================================================
    // Transcription
    // ========================================================================
    
    /// Simple transcription (text only)
    std::string transcribe_text(const AudioData& audio) {
        check_loaded();
        validate_audio(audio);
        
        std::unique_ptr<char, decltype(&std::free)> text(
            nemotron_transcribe(ctx_.get(), audio.data(), static_cast<int>(audio.size())),
            &std::free);
        if (!text) {
            throw TranscriptionException("Failed to transcribe audio");
        }
        
        return std::string(text.get());
    }
    
    /// Full transcription with token and word timestamps
    Result transcribe(const AudioData& audio, int64_t t_offset_cs = 0) {
        check_loaded();
        validate_audio(audio);
        
        ResultPtr r(nemotron_transcribe_ex(
            ctx_.get(), 
            audio.data(), 
            static_cast<int>(audio.size()),
            t_offset_cs
        ));
        
        if (!r) {
            throw TranscriptionException("Failed to transcribe audio");
        }
        
        return convert_result(r.get());
    }
    
    /// Streaming transcription with encoder caching
    Result transcribe_streaming(const AudioData& audio,
                               int chunk_seconds = -1,
                               int overlap_seconds = -1) {
        check_loaded();
        validate_audio(audio);
        
        if (chunk_seconds < 0) chunk_seconds = config_.chunk_seconds;
        if (overlap_seconds < 0) overlap_seconds = config_.overlap_seconds;
        
        ResultPtr r(nemotron_transcribe_streaming(
            ctx_.get(),
            audio.data(),
            static_cast<int>(audio.size()),
            chunk_seconds,
            overlap_seconds
        ));
        
        if (!r) {
            throw TranscriptionException("Failed to transcribe audio (streaming)");
        }
        
        return convert_result(r.get());
    }
    
    /// Flush final streaming output (call with empty audio)
    Result flush_streaming() {
        check_loaded();
        
        ResultPtr r(nemotron_transcribe_streaming(
            ctx_.get(),
            nullptr,  // Flush signal
            0,
            config_.chunk_seconds,
            config_.overlap_seconds
        ));
        
        if (!r) {
            return Result();  // Empty result is okay for flush
        }
        
        return convert_result(r.get());
    }
    
    /// Reset streaming cache (between different audio streams)
    void reset_streaming() {
        check_loaded();
        nemotron_reset_streaming_cache(ctx_.get());
    }
    
    // ========================================================================
    // Configuration
    // ========================================================================
    
    /// Update decoding configuration
    void set_config(const Config& config) {
        config_ = config;
        apply_decoding_config();
    }
    
    const Config& get_config() const { return config_; }
    
    /// Set language for multilingual models
    /// @param lang_code ISO 639-1 code ("en", "de", "fr") or full locale ("en-US")
    void set_language(const std::string& lang_code) {
        check_loaded();
        
        if (!config::is_language_supported(lang_code.c_str())) {
            throw LanguageNotSupportedException(lang_code);
        }
        
        config_.language = lang_code;
        nemotron_set_language(ctx_.get(), lang_code.c_str());
    }
    
    /// Get current language setting
    std::string get_language() const {
        return config_.language;
    }
    
    /// Set attention context preset (0-3)
    /// 0: balanced (56L, 3R) - 80ms latency
    /// 1: low latency (56L, 0R) - 40ms latency
    /// 2: medium (56L, 6R) - 160ms latency
    /// 3: high quality (56L, 13R) - 320ms latency
    void set_att_context_preset(int preset) {
        if (preset < 0 || preset >= static_cast<int>(config::model::kNumContextPresets)) {
            throw NemotronException("Invalid attention context preset: " + std::to_string(preset));
        }
        config_.att_context_preset = preset;
    }
    
    // ========================================================================
    // Temperature & Sampling Configuration
    // ========================================================================
    
    /// Set temperature for sampling (0 = greedy)
    void set_temperature(float temperature) {
        check_loaded();
        config_.temperature = temperature;
        nemotron_set_temperature(ctx_.get(), temperature);
    }
    
    /// Set random seed for sampling
    void set_seed(uint64_t seed) {
        check_loaded();
        config_.seed = seed;
        nemotron_set_seed(ctx_.get(), seed);
    }
    
    /// Set beam size (1 = greedy)
    void set_beam_size(int beam_size) {
        check_loaded();
        config_.beam_size = beam_size;
        nemotron_set_beam_size(ctx_.get(), beam_size);
    }
    
    /// Enable MAES beam decoding (requires beam_size > 1)
    void set_maes(bool enable, int num_steps = 2, float gamma = 2.3f, int beta = 2) {
        check_loaded();
        config_.use_maes = enable;
        config_.maes_num_steps = num_steps;
        config_.maes_gamma = gamma;
        config_.maes_beta = beta;
        nemotron_set_maes(ctx_.get(), enable, num_steps, gamma, beta);
    }

private:
    ContextPtr ctx_;
    Config config_;
    
    void check_loaded() const {
        if (!ctx_) {
            throw NemotronException("Model not loaded");
        }
    }

    static void validate_audio(const AudioData& audio) {
        if (audio.sample_rate != static_cast<int>(config::audio::kNemotronSampleRateHz)) {
            throw TranscriptionException("Audio must be mono PCM at 16000 Hz");
        }
        if (audio.size() == 0) {
            throw TranscriptionException("Audio must contain at least one sample");
        }
        if (audio.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw TranscriptionException("Audio exceeds the maximum supported sample count");
        }
    }
    
    void apply_decoding_config() {
        if (!ctx_) return;
        
        nemotron_set_temperature(ctx_.get(), config_.temperature);
        nemotron_set_seed(ctx_.get(), config_.seed);
        nemotron_set_beam_size(ctx_.get(), config_.beam_size);
        nemotron_set_language(ctx_.get(), config_.language.c_str());
        
        if (config_.use_maes) {
            nemotron_set_maes(ctx_.get(), true, config_.maes_num_steps,
                            config_.maes_gamma, config_.maes_beta);
        }
    }
};

} // namespace nemotron
