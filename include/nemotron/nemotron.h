// nemotron.h — public C API for nvidia/nemotron-3.5-asr-streaming-0.6b ggml runtime
//
// Multilingual ASR (40 languages) using Cache-Aware FastConformer encoder +
// RNN-T (Recurrent Neural Network Transducer) decoder. Designed for streaming
// applications with configurable latency (80ms-1.12s).
//
// Architecture: Cache-Aware Streaming FastConformer + RNN-T
// Paper: "Cache-Aware Streaming FastConformer RNN-T" (ICASSP 2026)
// Native punctuation and capitalization included.
//
// Models are loaded from GGUF files produced by the conversion tools in tools-py.

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct nemotron_context;

struct nemotron_context_params {
    int n_threads;              // Number of CPU threads (default: 4)
    bool use_flash;             // Fused GGML flash attention (default: true)
    int verbosity;              // 0=silent 1=normal 2=verbose
    bool use_gpu;               // false => force CPU backend
    
    // Streaming configuration
    int att_context_preset;     // Attention window preset (0-3, default: 0)
                                // 0: left=56, right=3 (balanced)
                                // 1: left=56, right=0 (low latency)
                                // 2: left=56, right=6 (medium)
                                // 3: left=56, right=13 (high quality)
    
    // Language selection (default: "en" for English)
    const char* language;       // ISO 639-1 code (en, de, fr, es, etc.)
                                // Or full locale (en-US, de-DE, etc.)
};

struct nemotron_context_params nemotron_context_default_params(void);

// Load model from a compatible GGUF file.
struct nemotron_context* nemotron_init_from_file(const char* path_model, 
                                                 struct nemotron_context_params params);

void nemotron_free(struct nemotron_context* ctx);

// ---- Per-token data returned by nemotron_transcribe_ex() ----

struct nemotron_token_data {
    int id;                     // Token id (0 .. vocab_size-1)
    char text[48];              // Decoded text (UTF-8)
    int64_t t0;                 // Start time, centiseconds (absolute)
    int64_t t1;                 // End time, centiseconds
    float p;                    // Softmax probability [0,1]
};

// Word-level data: sub-word tokens grouped at word boundaries
struct nemotron_word_data {
    char text[64];              // Word text
    int64_t t0;                 // Start time, centiseconds
    int64_t t1;                 // End time, centiseconds
    float p;                    // Mean probability across word
};

struct nemotron_result {
    char* text;                             // Full transcript; released by nemotron_result_free
    struct nemotron_token_data* tokens;     // Per-token timing
    int n_tokens;
    struct nemotron_word_data* words;       // Grouped word timings
    int n_words;
};

void nemotron_result_free(struct nemotron_result* r);

// Transcribe raw 16 kHz mono PCM, returning a malloc'd UTF-8 string.
// Returns NULL on error (logged to stderr).
char* nemotron_transcribe(struct nemotron_context* ctx, 
                         const float* samples, 
                         int n_samples);

// Like nemotron_transcribe but returns per-token RNN-T timestamps.
//
// t_offset_cs: absolute start of this audio slice in centiseconds.
//   Token t0/t1 = t_offset_cs + (encoder_frame * frame_dur_cs).
//   For long audio with VAD, pass (vad_segment_t0_seconds * 100).
//
// RNN-T timestamps are frame-synchronous and accurate to one encoder
// frame (~80 ms for nemotron-3.5-asr-streaming-0.6b).
struct nemotron_result* nemotron_transcribe_ex(struct nemotron_context* ctx, 
                                               const float* samples, 
                                               int n_samples,
                                               int64_t t_offset_cs);

// Streaming transcription: process audio in chunks with context caching.
// Maintains encoder cache across chunks for seamless streaming.
//
// chunk_seconds: chunk size in seconds (default: 0.8s for 80ms latency)
// overlap_seconds: overlap between chunks (default: 0.2s)
//
// Returns NULL on first call (cache warming), then accumulated transcription
// on subsequent calls. Call with samples=NULL to flush final output.
struct nemotron_result* nemotron_transcribe_streaming(struct nemotron_context* ctx,
                                                      const float* samples,
                                                      int n_samples,
                                                      int chunk_seconds,
                                                      int overlap_seconds);

// Reset streaming cache (call before starting new audio stream)
void nemotron_reset_streaming_cache(struct nemotron_context* ctx);

// Vocabulary helpers
int nemotron_n_vocab(struct nemotron_context* ctx);
int nemotron_blank_id(struct nemotron_context* ctx);
const char* nemotron_token_to_str(struct nemotron_context* ctx, int token_id);

// Model info
int nemotron_sample_rate(struct nemotron_context* ctx);
int nemotron_n_mels(struct nemotron_context* ctx);
int nemotron_frame_dur_cs(struct nemotron_context* ctx);

// Decoding configuration (must be called before transcription)
void nemotron_set_temperature(struct nemotron_context* ctx, float temperature);
void nemotron_set_seed(struct nemotron_context* ctx, uint64_t seed);
void nemotron_set_beam_size(struct nemotron_context* ctx, int beam_size);
void nemotron_set_language(struct nemotron_context* ctx, const char* lang_code);

// Advanced: MAES beam decoding (requires beam_size > 1)
void nemotron_set_maes(struct nemotron_context* ctx, 
                      bool enable,
                      int num_steps,
                      float gamma,
                      int beta);

#ifdef __cplusplus
}
#endif
