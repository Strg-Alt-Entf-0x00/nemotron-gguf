// nemotron.cpp — NVIDIA Nemotron 3.5 ASR Streaming GGML Runtime
//
// Cache-Aware Streaming FastConformer encoder + RNN-T decoder.
// Architecture based on "Cache-Aware Streaming Conformer" (NVIDIA, 2024).
//
// Key differences from Parakeet TDT:
//   - Causal downsampling in pre-encode (asymmetric padding)
//   - LayerNorm in conv module (not BatchNorm)
//   - Cache-aware self-attention with configurable context window
//   - Pure RNN-T decoder (no TDT durations)
//   - Prompt features for language selection (40 languages)
//   - normalize="NA" in preprocessor (no per-feature z-norm)
//   - xscaling=false (no RelPos scaling)

#include "nemotron/nemotron.h"
#include "nemotron/config.hpp"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#if defined(GGML_USE_METAL)
#include "ggml-metal.h"
#endif
#if defined(GGML_USE_CUDA)
#include "ggml-cuda.h"
#endif

#include "gguf.h"

#include "core/fastconformer.h"
#include "core/gguf_loader.h"
#include "core/mel.h"
#include "core/rnnt_decoder.h"

// Polyfills from core_conformer
using core_conformer::ggml_norm_affine;

#include <algorithm>
#include <cassert>
#include <charconv>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

// ============================================================================
// Hyperparameters
// ============================================================================

struct nemotron_hparams {
    uint32_t sample_rate = 16000;
    uint32_t n_mels = 128;
    uint32_t n_fft = 512;
    uint32_t win_length = 400;
    uint32_t hop_length = 160;
    uint32_t d_model = 1024;
    uint32_t n_layers = 24;
    uint32_t n_heads = 8;
    uint32_t head_dim = 128;
    uint32_t ff_dim = 4096;
    uint32_t subsampling_factor = 8;
    uint32_t subsampling_channels = 256;
    uint32_t conv_kernel = 9;
    bool xscaling = false;
    bool causal_downsampling = true;
    uint32_t pred_hidden = 640;
    uint32_t pred_layers = 2;
    uint32_t joint_hidden = 640;
    uint32_t vocab_size = 13087;
    uint32_t blank_id = 13087;
    uint32_t frame_dur_cs = 8;
    uint32_t num_prompts = 128;
    uint32_t prompt_kernel_in = 1152;
    uint32_t prompt_kernel_mid = 2048;

    // Streaming context presets
    uint32_t n_att_context_presets = 4;
    std::vector<int32_t> att_context_left = {56, 56, 56, 56};
    std::vector<int32_t> att_context_right = {3, 0, 6, 13};
};

// ============================================================================
// Per-layer Tensor Containers
// ============================================================================

using nemotron_pre_encode = core_conformer::PreEncodeWeights;

struct nemotron_enc_layer : core_conformer::BlockWeights {
    // The upstream GGUF uses batch_norm.* names for these LayerNorm parameters.
    ggml_tensor *conv_ln_w = nullptr, *conv_ln_b = nullptr;
};

struct nemotron_predictor {
    ggml_tensor* embed_w = nullptr;
    ggml_tensor *lstm0_w_ih = nullptr, *lstm0_w_hh = nullptr;
    ggml_tensor *lstm0_b_ih = nullptr, *lstm0_b_hh = nullptr;
    ggml_tensor *lstm1_w_ih = nullptr, *lstm1_w_hh = nullptr;
    ggml_tensor *lstm1_b_ih = nullptr, *lstm1_b_hh = nullptr;
};

struct nemotron_joint {
    ggml_tensor *enc_w = nullptr, *enc_b = nullptr;
    ggml_tensor *pred_w = nullptr, *pred_b = nullptr;
    ggml_tensor *out_w = nullptr, *out_b = nullptr;
};

struct nemotron_prompt_kernel {
    ggml_tensor *l0_w = nullptr, *l0_b = nullptr;
    ggml_tensor *l2_w = nullptr, *l2_b = nullptr;
};

// ============================================================================
// Model and Vocabulary
// ============================================================================

struct nemotron_model {
    nemotron_hparams hparams;

    ggml_tensor* mel_fb = nullptr;
    ggml_tensor* mel_window = nullptr;

    nemotron_pre_encode pre_encode;
    std::vector<nemotron_enc_layer> enc;
    nemotron_predictor predictor;
    nemotron_joint joint;
    nemotron_prompt_kernel prompt_kernel;

    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;

    std::map<std::string, ggml_tensor*> tensors;
};

struct nemotron_vocab {
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int> token_to_id;
};

// ============================================================================
// Streaming Cache for Cache-Aware Encoder
// ============================================================================

struct layer_cache {
    // K/V cache: last L frames' K and V after projection
    // Shape: (head_dim, n_heads, L) each
    std::vector<float> k_cache, v_cache;
    int n_cached = 0;

    // Conv state: last (K-1) frames before depthwise conv
    // Shape: (d_model, K-1)
    std::vector<float> conv_cache;
    int conv_cached = 0;
};

struct nemotron_context {
    nemotron_context_params params;

    nemotron_model model;
    nemotron_vocab vocab;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;

    std::vector<uint8_t> compute_meta;

    core_rnnt::PredictorWeights pred_w;
    core_rnnt::JointWeights joint_w;

    int n_threads = 4;

    // Streaming state
    int att_context_preset = 0;
    int prompt_id = 0;  // Language prompt index

    // Decode controls
    float decode_temperature = 0.0f;
    uint64_t decode_seed = 0;
    int decode_beam_size = 1;

    // MAES controls
    bool decode_maes = false;
    int maes_num_steps = 2;
    float maes_gamma = 2.3f;
    int maes_beta = 2;

    // Language map: lang_code -> prompt_id
    std::unordered_map<std::string, int> lang_to_prompt;

    // Per-layer streaming cache
    std::vector<layer_cache> enc_cache;
};

// ============================================================================
// Helpers
// ============================================================================

static ggml_tensor* try_get(nemotron_model& m, const char* name) {
    return core_gguf::try_get(m.tensors, name);
}

static ggml_tensor* require(nemotron_model& m, const char* name) {
    return core_gguf::require(m.tensors, name, "nemotron");
}

static ggml_tensor* try_get_any(nemotron_model& m, std::initializer_list<const char*> names) {
    for (const char* name : names) {
        if (ggml_tensor* tensor = try_get(m, name)) return tensor;
    }
    return nullptr;
}

static ggml_tensor* require_any(nemotron_model& m, std::initializer_list<const char*> names) {
    if (ggml_tensor* tensor = try_get_any(m, names)) return tensor;
    fprintf(stderr, "nemotron: required tensor '%s' (or aliases) not found in GGUF\n", *names.begin());
    exit(1);
}

static std::vector<float> tensor_to_f32(ggml_tensor* t) {
    if (!t) return {};
    
    int64_t n = ggml_nelements(t);
    std::vector<float> out(n);
    
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(n);
        ggml_backend_tensor_get(t, tmp.data(), 0, n * sizeof(ggml_fp16_t));
        for (int64_t i = 0; i < n; i++) {
            out[i] = ggml_fp16_to_fp32(tmp[i]);
        }
    } else if (ggml_is_quantized(t->type)) {
        size_t raw_sz = ggml_nbytes(t);
        std::vector<uint8_t> raw(raw_sz);
        ggml_backend_tensor_get(t, raw.data(), 0, raw_sz);
        const auto* traits = ggml_get_type_traits(t->type);
        if (traits && traits->to_float) {
            traits->to_float(raw.data(), out.data(), n);
        } else {
            fprintf(stderr, "nemotron: no dequant for type %d\n", t->type);
            out.assign(n, 0.0f);
        }
    } else {
        fprintf(stderr, "nemotron: unsupported tensor type %d\n", t->type);
        out.assign(n, 0.0f);
    }
    
    return out;
}

// ============================================================================
// Model Loading
// ============================================================================

static bool nemotron_load_model(nemotron_model& model, nemotron_vocab& vocab,
                                std::unordered_map<std::string, int>& lang_to_prompt,
                                const char* path, ggml_backend_t backend) {
    
    // ---- Pass 1: Read hparams + vocab ----
    {
        gguf_context* gctx = core_gguf::open_metadata(path);
        if (!gctx) return false;

        auto& hp = model.hparams;
        hp.sample_rate = core_gguf::kv_u32(gctx, "nemotron.sample_rate",
            core_gguf::kv_u32(gctx, "asr.preprocessor.sample_rate", hp.sample_rate));
        hp.n_mels = core_gguf::kv_u32(gctx, "nemotron.n_mels",
            core_gguf::kv_u32(gctx, "asr.preprocessor.features",
                core_gguf::kv_u32(gctx, "asr.encoder.feat_in", hp.n_mels)));
        hp.n_fft = core_gguf::kv_u32(gctx, "nemotron.n_fft",
            core_gguf::kv_u32(gctx, "asr.preprocessor.n_fft", hp.n_fft));
        const uint32_t standard_win_length = static_cast<uint32_t>(
            core_gguf::kv_f32(gctx, "asr.preprocessor.window_size", 0.025f) * hp.sample_rate + 0.5f);
        const uint32_t standard_hop_length = static_cast<uint32_t>(
            core_gguf::kv_f32(gctx, "asr.preprocessor.window_stride", 0.01f) * hp.sample_rate + 0.5f);
        hp.win_length = core_gguf::kv_u32(gctx, "nemotron.win_length", standard_win_length);
        hp.hop_length = core_gguf::kv_u32(gctx, "nemotron.hop_length", standard_hop_length);
        hp.d_model = core_gguf::kv_u32(gctx, "nemotron.d_model",
            core_gguf::kv_u32(gctx, "asr.encoder.d_model", hp.d_model));
        hp.n_layers = core_gguf::kv_u32(gctx, "nemotron.n_layers",
            core_gguf::kv_u32(gctx, "asr.encoder.n_layers", hp.n_layers));
        hp.n_heads = core_gguf::kv_u32(gctx, "nemotron.n_heads",
            core_gguf::kv_u32(gctx, "asr.encoder.n_heads", hp.n_heads));
        hp.head_dim = core_gguf::kv_u32(gctx, "nemotron.head_dim",
            hp.n_heads ? hp.d_model / hp.n_heads : hp.head_dim);
        hp.ff_dim = core_gguf::kv_u32(gctx, "nemotron.ff_dim",
            core_gguf::kv_u32(gctx, "asr.encoder.d_ff", hp.ff_dim));
        hp.subsampling_factor = core_gguf::kv_u32(gctx, "nemotron.subsampling_factor",
            core_gguf::kv_u32(gctx, "asr.encoder.subsampling_factor", hp.subsampling_factor));
        hp.subsampling_channels = core_gguf::kv_u32(gctx, "nemotron.subsampling_channels",
            core_gguf::kv_u32(gctx, "asr.encoder.subsampling_conv_channels", hp.subsampling_channels));
        hp.conv_kernel = core_gguf::kv_u32(gctx, "nemotron.conv_kernel",
            core_gguf::kv_u32(gctx, "asr.encoder.conv_kernel_size", hp.conv_kernel));
        hp.xscaling = core_gguf::kv_bool(gctx, "nemotron.xscaling",
            core_gguf::kv_bool(gctx, "asr.encoder.xscaling", hp.xscaling));
        hp.causal_downsampling = core_gguf::kv_bool(gctx, "nemotron.causal_downsampling", hp.causal_downsampling);
        hp.pred_hidden = core_gguf::kv_u32(gctx, "nemotron.pred_hidden",
            core_gguf::kv_u32(gctx, "asr.rnnt.pred_hidden", hp.pred_hidden));
        hp.pred_layers = core_gguf::kv_u32(gctx, "nemotron.pred_layers",
            core_gguf::kv_u32(gctx, "asr.rnnt.pred_num_layers", hp.pred_layers));
        hp.joint_hidden = core_gguf::kv_u32(gctx, "nemotron.joint_hidden",
            core_gguf::kv_u32(gctx, "asr.rnnt.joint_dim", hp.joint_hidden));
        hp.vocab_size = core_gguf::kv_u32(gctx, "nemotron.vocab_size",
            core_gguf::kv_u32(gctx, "asr.rnnt.blank_id", hp.vocab_size));
        hp.blank_id = core_gguf::kv_u32(gctx, "nemotron.blank_id",
            core_gguf::kv_u32(gctx, "asr.rnnt.blank_id", hp.blank_id));
        const uint32_t standard_frame_dur_cs = static_cast<uint32_t>(
            hp.hop_length * hp.subsampling_factor * 100.0f / hp.sample_rate + 0.5f);
        hp.frame_dur_cs = core_gguf::kv_u32(gctx, "nemotron.frame_dur_cs",
            standard_frame_dur_cs);
        hp.num_prompts = core_gguf::kv_u32(gctx, "nemotron.num_prompts",
            core_gguf::kv_u32(gctx, "asr.rnnt.num_prompts", hp.num_prompts));
        hp.prompt_kernel_in = core_gguf::kv_u32(gctx, "nemotron.prompt_kernel_in", hp.prompt_kernel_in);
        hp.prompt_kernel_mid = core_gguf::kv_u32(gctx, "nemotron.prompt_kernel_mid", hp.prompt_kernel_mid);
        hp.n_att_context_presets = core_gguf::kv_u32(gctx, "nemotron.n_att_context_presets", hp.n_att_context_presets);

        // Vocabulary
        auto tokens = core_gguf::kv_str_array(gctx, "tokenizer.ggml.tokens");
        if (tokens.empty()) {
            tokens = core_gguf::kv_str_array(gctx, "asr.tokenizer.vocab");
        }
        if (!tokens.empty()) {
            vocab.id_to_token = std::move(tokens);
            for (int i = 0; i < (int)vocab.id_to_token.size(); i++) {
                vocab.token_to_id[vocab.id_to_token[i]] = i;
            }
        }

        // Populate language → prompt_id mapping (40 languages)
        {
            // clang-format off
            const struct { const char* code; int id; } prompts[] = {
                {"en-US", 0}, {"en-GB", 1}, {"es-ES", 2}, {"es-US", 3},
                {"zh-CN", 4}, {"zh-TW", 5}, {"hi-IN", 6}, {"ar-AR", 7},
                {"fr-FR", 8}, {"de-DE", 9}, {"ja-JP", 10}, {"ru-RU", 11},
                {"pt-BR", 12}, {"pt-PT", 13}, {"ko-KR", 14}, {"it-IT", 15},
                {"nl-NL", 16}, {"pl-PL", 17}, {"tr-TR", 18}, {"uk-UA", 19},
                {"ro-RO", 20}, {"el-GR", 21}, {"cs-CZ", 22}, {"hu-HU", 23},
                {"sv-SE", 24}, {"da-DK", 25}, {"fi-FI", 26}, {"nb-NO", 27},
                {"sk-SK", 28}, {"hr-HR", 29}, {"bg-BG", 30}, {"lt-LT", 31},
                {"th-TH", 32}, {"vi-VN", 33}, {"et-EE", 60}, {"lv-LV", 61},
                {"sl-SI", 62}, {"he-IL", 64}, {"fr-CA", 100}, {"nn-NO", 104},
            };
            // clang-format on
            for (const auto& p : prompts) {
                lang_to_prompt[p.code] = p.id;
                std::string lo = p.code;
                for (auto& c : lo) c = (char)std::tolower((unsigned char)c);
                lang_to_prompt[lo] = p.id;
            }
            
            // Short ISO 639-1 aliases
            lang_to_prompt["en"] = 0;   lang_to_prompt["es"] = 3;
            lang_to_prompt["zh"] = 4;   lang_to_prompt["hi"] = 6;
            lang_to_prompt["ar"] = 7;   lang_to_prompt["fr"] = 8;
            lang_to_prompt["de"] = 9;   lang_to_prompt["ja"] = 10;
            lang_to_prompt["ru"] = 11;  lang_to_prompt["pt"] = 13;
            lang_to_prompt["ko"] = 14;  lang_to_prompt["it"] = 15;
            lang_to_prompt["nl"] = 16;  lang_to_prompt["pl"] = 17;
            lang_to_prompt["tr"] = 18;  lang_to_prompt["uk"] = 19;
            lang_to_prompt["ro"] = 20;  lang_to_prompt["el"] = 21;
            lang_to_prompt["cs"] = 22;  lang_to_prompt["hu"] = 23;
            lang_to_prompt["sv"] = 24;  lang_to_prompt["da"] = 25;
            lang_to_prompt["fi"] = 26;  lang_to_prompt["nb"] = 27;
            lang_to_prompt["sk"] = 28;  lang_to_prompt["hr"] = 29;
            lang_to_prompt["bg"] = 30;  lang_to_prompt["lt"] = 31;
            lang_to_prompt["th"] = 32;  lang_to_prompt["vi"] = 33;
            lang_to_prompt["et"] = 60;  lang_to_prompt["lv"] = 61;
            lang_to_prompt["sl"] = 62;  lang_to_prompt["he"] = 64;
            lang_to_prompt["nn"] = 104;
        }

        const auto prompt_dictionary = core_gguf::kv_str_array(gctx, "asr.rnnt.prompt_dictionary");
        if (!prompt_dictionary.empty()) {
            lang_to_prompt.clear();
            for (const std::string& entry : prompt_dictionary) {
                const size_t separator = entry.rfind(':');
                int prompt_id = 0;
                if (separator == std::string::npos || separator == 0) {
                    fprintf(stderr, "nemotron: invalid prompt dictionary entry '%s'\n", entry.c_str());
                    core_gguf::free_metadata(gctx);
                    return false;
                }
                const char* begin = entry.data() + separator + 1;
                const char* end = entry.data() + entry.size();
                const auto parsed = std::from_chars(begin, end, prompt_id);
                if (parsed.ec != std::errc() || parsed.ptr != end || prompt_id < 0) {
                    fprintf(stderr, "nemotron: invalid prompt dictionary entry '%s'\n", entry.c_str());
                    core_gguf::free_metadata(gctx);
                    return false;
                }
                const std::string code = entry.substr(0, separator);
                lang_to_prompt[code] = prompt_id;
                std::string lowercase = code;
                for (char& c : lowercase) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                lang_to_prompt[lowercase] = prompt_id;
            }
        }

        core_gguf::free_metadata(gctx);
    }

    // ---- Pass 2: Load tensor data ----
    core_gguf::WeightLoad wl;
    if (!core_gguf::load_weights(path, backend, "nemotron", wl)) {
        return false;
    }
    model.ctx = wl.ctx;
    model.buf = wl.buf;
    model.tensors = std::move(wl.tensors);

    // ---- Bind named tensors ----

    // Mel preprocessor
    model.mel_fb = try_get(model, "preprocessor.fb");
    model.mel_window = try_get(model, "preprocessor.window");

    // Pre-encode
    model.pre_encode.conv0_w = require_any(model, {"encoder.pre.conv.0.weight", "encoder.pre_encode.conv.0.weight"});
    model.pre_encode.conv0_b = require_any(model, {"encoder.pre.conv.0.bias", "encoder.pre_encode.conv.0.bias"});
    model.pre_encode.conv2_w = require_any(model, {"encoder.pre.conv.2.weight", "encoder.pre_encode.conv.2.weight"});
    model.pre_encode.conv2_b = require_any(model, {"encoder.pre.conv.2.bias", "encoder.pre_encode.conv.2.bias"});
    model.pre_encode.conv3_w = require_any(model, {"encoder.pre.conv.3.weight", "encoder.pre_encode.conv.3.weight"});
    model.pre_encode.conv3_b = require_any(model, {"encoder.pre.conv.3.bias", "encoder.pre_encode.conv.3.bias"});
    model.pre_encode.conv5_w = require_any(model, {"encoder.pre.conv.5.weight", "encoder.pre_encode.conv.5.weight"});
    model.pre_encode.conv5_b = require_any(model, {"encoder.pre.conv.5.bias", "encoder.pre_encode.conv.5.bias"});
    model.pre_encode.conv6_w = require_any(model, {"encoder.pre.conv.6.weight", "encoder.pre_encode.conv.6.weight"});
    model.pre_encode.conv6_b = require_any(model, {"encoder.pre.conv.6.bias", "encoder.pre_encode.conv.6.bias"});
    model.pre_encode.out_w = require_any(model, {"encoder.pre.out.weight", "encoder.pre_encode.out.weight"});
    model.pre_encode.out_b = require_any(model, {"encoder.pre.out.bias", "encoder.pre_encode.out.bias"});

    // Encoder layers
    model.enc.resize(model.hparams.n_layers);
    for (uint32_t i = 0; i < model.hparams.n_layers; i++) {
        char buf[128];
        auto& e = model.enc[i];
        auto get = [&](const char* suffix, const char* upstream_suffix) {
            char upstream_buf[128];
            snprintf(buf, sizeof(buf), "encoder.layers.%u.%s", i, suffix);
            snprintf(upstream_buf, sizeof(upstream_buf), "encoder.layers.%u.%s", i, upstream_suffix);
            return require_any(model, {buf, upstream_buf});
        };
        auto try_ = [&](const char* suffix, const char* upstream_suffix) {
            char upstream_buf[128];
            snprintf(buf, sizeof(buf), "encoder.layers.%u.%s", i, suffix);
            snprintf(upstream_buf, sizeof(upstream_buf), "encoder.layers.%u.%s", i, upstream_suffix);
            return try_get_any(model, {buf, upstream_buf});
        };

        e.norm_ff1_w = get("norm_ff1.weight", "norm_feed_forward1.weight");
        e.norm_ff1_b = get("norm_ff1.bias", "norm_feed_forward1.bias");
        e.ff1_l1_w = get("ff1.linear1.weight", "feed_forward1.linear1.weight");
        e.ff1_l1_b = try_("ff1.linear1.bias", "feed_forward1.linear1.bias");
        e.ff1_l2_w = get("ff1.linear2.weight", "feed_forward1.linear2.weight");
        e.ff1_l2_b = try_("ff1.linear2.bias", "feed_forward1.linear2.bias");

        e.norm_attn_w = get("norm_attn.weight", "norm_self_att.weight");
        e.norm_attn_b = get("norm_attn.bias", "norm_self_att.bias");
        e.attn_q_w = get("attn.q.weight", "self_attn.linear_q.weight");
        e.attn_q_b = try_("attn.q.bias", "self_attn.linear_q.bias");
        e.attn_k_w = get("attn.k.weight", "self_attn.linear_k.weight");
        e.attn_k_b = try_("attn.k.bias", "self_attn.linear_k.bias");
        e.attn_v_w = get("attn.v.weight", "self_attn.linear_v.weight");
        e.attn_v_b = try_("attn.v.bias", "self_attn.linear_v.bias");
        e.attn_out_w = get("attn.out.weight", "self_attn.linear_out.weight");
        e.attn_out_b = try_("attn.out.bias", "self_attn.linear_out.bias");
        e.attn_pos_w = get("attn.pos.weight", "self_attn.linear_pos.weight");
        e.pos_bias_u = get("attn.pos_bias_u", "self_attn.pos_bias_u");
        e.pos_bias_v = get("attn.pos_bias_v", "self_attn.pos_bias_v");

        e.norm_conv_w = get("norm_conv.weight", "norm_conv.weight");
        e.norm_conv_b = get("norm_conv.bias", "norm_conv.bias");
        e.conv_pw1_w = get("conv.pw1.weight", "conv.pointwise_conv1.weight");
        e.conv_pw1_b = try_("conv.pw1.bias", "conv.pointwise_conv1.bias");
        e.conv_dw_w = get("conv.dw.weight", "conv.depthwise_conv.weight");
        char local_ln_weight[128];
        char layer_norm_weight[128];
        char batch_norm_weight[128];
        snprintf(local_ln_weight, sizeof(local_ln_weight), "encoder.layers.%u.conv.ln.weight", i);
        snprintf(layer_norm_weight, sizeof(layer_norm_weight), "encoder.layers.%u.conv.layer_norm.weight", i);
        snprintf(batch_norm_weight, sizeof(batch_norm_weight), "encoder.layers.%u.conv.batch_norm.weight", i);
        e.conv_ln_w = require_any(model, {local_ln_weight, layer_norm_weight, batch_norm_weight});
        char local_ln_bias[128];
        char layer_norm_bias[128];
        char batch_norm_bias[128];
        snprintf(local_ln_bias, sizeof(local_ln_bias), "encoder.layers.%u.conv.ln.bias", i);
        snprintf(layer_norm_bias, sizeof(layer_norm_bias), "encoder.layers.%u.conv.layer_norm.bias", i);
        snprintf(batch_norm_bias, sizeof(batch_norm_bias), "encoder.layers.%u.conv.batch_norm.bias", i);
        e.conv_ln_b = require_any(model, {local_ln_bias, layer_norm_bias, batch_norm_bias});
        e.conv_dw_b = try_("conv.dw.bias", "conv.depthwise_conv.bias");
        e.conv_pw2_w = get("conv.pw2.weight", "conv.pointwise_conv2.weight");
        e.conv_pw2_b = try_("conv.pw2.bias", "conv.pointwise_conv2.bias");

        e.norm_ff2_w = get("norm_ff2.weight", "norm_feed_forward2.weight");
        e.norm_ff2_b = get("norm_ff2.bias", "norm_feed_forward2.bias");
        e.ff2_l1_w = get("ff2.linear1.weight", "feed_forward2.linear1.weight");
        e.ff2_l1_b = try_("ff2.linear1.bias", "feed_forward2.linear1.bias");
        e.ff2_l2_w = get("ff2.linear2.weight", "feed_forward2.linear2.weight");
        e.ff2_l2_b = try_("ff2.linear2.bias", "feed_forward2.linear2.bias");

        e.norm_out_w = get("norm_out.weight", "norm_out.weight");
        e.norm_out_b = get("norm_out.bias", "norm_out.bias");
    }

    // Prompt kernel
    model.prompt_kernel.l0_w = try_get(model, "prompt_kernel.0.weight");
    model.prompt_kernel.l0_b = try_get(model, "prompt_kernel.0.bias");
    model.prompt_kernel.l2_w = try_get(model, "prompt_kernel.2.weight");
    model.prompt_kernel.l2_b = try_get(model, "prompt_kernel.2.bias");
    if (model.prompt_kernel.l0_w) {
        model.hparams.num_prompts = static_cast<uint32_t>(model.prompt_kernel.l0_w->ne[0]);
        model.hparams.prompt_kernel_in = static_cast<uint32_t>(model.prompt_kernel.l0_w->ne[1]);
    }
    if (model.prompt_kernel.l2_w) {
        model.hparams.prompt_kernel_mid = static_cast<uint32_t>(model.prompt_kernel.l2_w->ne[0]);
    }

    // Predictor
    auto& p = model.predictor;
    p.embed_w = require_any(model, {"decoder.embed.weight", "decoder.prediction.embed.weight"});
    p.lstm0_w_ih = require_any(model, {"decoder.lstm.0.w_ih", "decoder.prediction.dec_rnn.lstm.ih_l0.weight"});
    p.lstm0_w_hh = require_any(model, {"decoder.lstm.0.w_hh", "decoder.prediction.dec_rnn.lstm.hh_l0.weight"});
    p.lstm0_b_ih = require_any(model, {"decoder.lstm.0.b_ih", "decoder.prediction.dec_rnn.lstm.ih_l0.bias"});
    p.lstm0_b_hh = require_any(model, {"decoder.lstm.0.b_hh", "decoder.prediction.dec_rnn.lstm.hh_l0.bias"});
    const bool has_lstm1 = model.hparams.pred_layers >= 2;
    p.lstm1_w_ih = has_lstm1 ? require_any(model, {"decoder.lstm.1.w_ih", "decoder.prediction.dec_rnn.lstm.ih_l1.weight"}) : nullptr;
    p.lstm1_w_hh = has_lstm1 ? require_any(model, {"decoder.lstm.1.w_hh", "decoder.prediction.dec_rnn.lstm.hh_l1.weight"}) : nullptr;
    p.lstm1_b_ih = has_lstm1 ? require_any(model, {"decoder.lstm.1.b_ih", "decoder.prediction.dec_rnn.lstm.ih_l1.bias"}) : nullptr;
    p.lstm1_b_hh = has_lstm1 ? require_any(model, {"decoder.lstm.1.b_hh", "decoder.prediction.dec_rnn.lstm.hh_l1.bias"}) : nullptr;

    // Joint
    auto& j = model.joint;
    j.enc_w = require(model, "joint.enc.weight");
    j.enc_b = require(model, "joint.enc.bias");
    j.pred_w = require(model, "joint.pred.weight");
    j.pred_b = require(model, "joint.pred.bias");
    j.out_w = require_any(model, {"joint.out.weight", "joint.joint_net.2.weight"});
    j.out_b = require_any(model, {"joint.out.bias", "joint.joint_net.2.bias"});

    fprintf(stderr, "nemotron: vocab=%u d_model=%u n_layers=%u n_heads=%u ff=%u pred=%u joint=%u\n",
            model.hparams.vocab_size, model.hparams.d_model, model.hparams.n_layers,
            model.hparams.n_heads, model.hparams.ff_dim, model.hparams.pred_hidden,
            model.hparams.joint_hidden);
    fprintf(stderr, "nemotron: streaming: %u presets, causal_ds=%d, conv_norm=layer_norm\n",
            model.hparams.n_att_context_presets, model.hparams.causal_downsampling ? 1 : 0);

    return true;
}

// ============================================================================
// FFT (Radix-2 Cooley-Tukey)
// ============================================================================

static void nemotron_fft_r2c(const float* in, int N, float* out) {
    int bits = 0;
    for (int n = N; n > 1; n >>= 1) bits++;
    
    // Bit-reversal permutation
    for (int i = 0; i < N; i++) {
        int rev = 0;
        for (int b = 0; b < bits; b++)
            rev = (rev << 1) | ((i >> b) & 1);
        out[2 * rev] = in[i];
        out[2 * rev + 1] = 0.0f;
    }
    
    // FFT stages
    for (int len = 2; len <= N; len <<= 1) {
        float ang = -2.0f * (float)M_PI / (float)len;
        float wre = cosf(ang), wim = sinf(ang);
        for (int i = 0; i < N; i += len) {
            float ure = 1.0f, uim = 0.0f;
            for (int j = 0; j < len / 2; j++) {
                int a = i + j, b = i + j + len / 2;
                float are = out[2 * a], aim = out[2 * a + 1];
                float bre = out[2 * b], bim = out[2 * b + 1];
                float tre = ure * bre - uim * bim;
                float tim = ure * bim + uim * bre;
                out[2 * a] = are + tre;
                out[2 * a + 1] = aim + tim;
                out[2 * b] = are - tre;
                out[2 * b + 1] = aim - tim;
                float new_ure = ure * wre - uim * wim;
                uim = ure * wim + uim * wre;
                ure = new_ure;
            }
        }
    }
}

// ============================================================================
// Mel Spectrogram (NeMo-style, normalize="NA")
// ============================================================================

static std::vector<float> nemotron_compute_mel(nemotron_context* ctx,
                                               const float* samples,
                                               int n_samples,
                                               int& T_out) {
    const auto& hp = ctx->model.hparams;
    const int n_fft = (int)hp.n_fft;
    const int hop = (int)hp.hop_length;
    const int win = (int)hp.win_length;
    const int n_freqs = n_fft / 2 + 1;
    const int n_mels = (int)hp.n_mels;

    if (!ctx->model.mel_fb || !ctx->model.mel_window) {
        fprintf(stderr, "nemotron: missing preprocessor.fb or preprocessor.window\n");
        return {};
    }

    std::vector<float> window_raw((size_t)win);
    ggml_backend_tensor_get(ctx->model.mel_window, window_raw.data(), 0, win * sizeof(float));

    std::vector<float> mel_fb((size_t)n_mels * n_freqs);
    ggml_backend_tensor_get(ctx->model.mel_fb, mel_fb.data(), 0, mel_fb.size() * sizeof(float));

    // NeMo AudioToMelSpectrogramPreprocessor with normalize="NA"
    core_mel::Params p;
    p.n_fft = n_fft;
    p.hop_length = hop;
    p.win_length = win;
    p.n_mels = n_mels;
    p.log_base = core_mel::LogBase::Ln;
    p.norm = core_mel::Normalization::PerFeatureZ;  // Set per_feature z-score norm
    p.layout = core_mel::Layout::TimeMels;
    p.log_eps = (float)(1.0 / (1 << 24));
    p.center_pad = true;
    p.drop_last_frame = false;
    p.preemph = 0.97f;

    auto mel = core_mel::compute(samples, n_samples, window_raw.data(), win,
                                 mel_fb.data(), n_freqs, nemotron_fft_r2c,
                                 p, T_out);
                                 
    // DEBUG DUMP
    FILE* f = fopen("debug_mel_dump.bin", "wb");
    if (f) {
        fwrite(mel.data(), sizeof(float), mel.size(), f);
        fclose(f);
        fprintf(stderr, "DEBUG: dumped %zu mel features\n", mel.size());
    }
    
    return mel;
}

// ============================================================================
// Causal Pre-Encode (Asymmetric Padding)
// ============================================================================

static ggml_tensor* nemotron_build_pre_encode(ggml_context* ctx0,
                                              ggml_tensor* mel,
                                              const nemotron_pre_encode& w,
                                              int subsampling_channels,
                                              int* out_T_enc) {
    
    auto bias_4d = [&](ggml_tensor* b) {
        return ggml_cast(ctx0, ggml_reshape_4d(ctx0, b, 1, 1, b->ne[0], 1), GGML_TYPE_F32);
    };

    auto causal_pad = [&](ggml_tensor* x) -> ggml_tensor* {
        return ggml_pad_ext(ctx0, x, 2, 1, 2, 1, 0, 0, 0, 0);
    };

    // Stage 0: Conv2d(1, C, k=3, s=2) with causal padding
    ggml_tensor* cur = ggml_conv_2d(ctx0, w.conv0_w, causal_pad(mel), 2, 2, 0, 0, 1, 1);
    ggml_set_name(cur, "stage0_conv");
    cur = ggml_add(ctx0, cur, bias_4d(w.conv0_b));
    cur = ggml_relu(ctx0, cur);
    ggml_set_name(cur, "stage0_relu");

    // Stage 2: DW Conv2d(C, k=3, s=2) with causal padding
    ggml_tensor* conv2_w_f32 = ggml_cast(ctx0, w.conv2_w, GGML_TYPE_F32);
    ggml_tensor* conv2_w_4d = ggml_reshape_4d(ctx0, conv2_w_f32, 3, 3, 1, subsampling_channels);
    cur = ggml_conv_2d_dw_direct(ctx0, conv2_w_4d, causal_pad(cur), 2, 2, 0, 0, 1, 1);
    ggml_set_name(cur, "stage2_dwconv");
    cur = ggml_cont(ctx0, cur);
    ggml_tensor* bias2 = bias_4d(w.conv2_b);
    cur = ggml_add(ctx0, cur, bias2);
    cur = ggml_relu(ctx0, cur);
    ggml_set_name(cur, "stage2_relu");

    // Stage 3: PW Conv2d(C, C, k=1, s=1)
    cur = ggml_conv_2d(ctx0, w.conv3_w, cur, 1, 1, 0, 0, 1, 1);
    ggml_set_name(cur, "stage3_conv");
    cur = ggml_add(ctx0, cur, bias_4d(w.conv3_b));
    cur = ggml_relu(ctx0, cur);

    // Stage 5: DW Conv2d(C, k=3, s=2) with causal padding
    ggml_tensor* conv5_w_f32 = ggml_cast(ctx0, w.conv5_w, GGML_TYPE_F32);
    ggml_tensor* conv5_w_4d = ggml_reshape_4d(ctx0, conv5_w_f32, 3, 3, 1, subsampling_channels);
    cur = ggml_conv_2d_dw_direct(ctx0, conv5_w_4d, causal_pad(cur), 2, 2, 0, 0, 1, 1);
    ggml_set_name(cur, "stage5_dwconv");
    cur = ggml_cont(ctx0, cur);
    ggml_tensor* bias5 = bias_4d(w.conv5_b);
    cur = ggml_add(ctx0, cur, bias5);
    cur = ggml_relu(ctx0, cur);
    ggml_set_name(cur, "stage5_relu");

    // Stage 6: PW Conv2d(C, C, k=1, s=1)
    cur = ggml_conv_2d(ctx0, w.conv6_w, cur, 1, 1, 0, 0, 1, 1);
    cur = ggml_add(ctx0, cur, bias_4d(w.conv6_b));
    cur = ggml_relu(ctx0, cur);
    ggml_set_name(cur, "stage6_relu");

    const int H3 = (int)cur->ne[1];
    const int W3 = (int)cur->ne[0];
    const int C = subsampling_channels;

    // Permute: (W, H, C, N) -> (W, C, H, N) so reshape collapses W*C into feature dim
    cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 0, 2, 1, 3));
    cur = ggml_reshape_2d(ctx0, cur, W3 * C, H3);
    ggml_set_name(cur, "pre_matmul");

    // Dequantize out_w to F32: the quantized (Q4_K) batched mul_mat kernel
    // produces identical outputs for all input columns when B.ne[1]>1.
    // Casting to F32 forces the correct general matmul path.
    ggml_tensor* out_w_f32 = ggml_cast(ctx0, w.out_w, GGML_TYPE_F32);
    ggml_tensor* matmul_result = ggml_mul_mat(ctx0, out_w_f32, cur);
    ggml_set_name(matmul_result, "post_matmul");
    cur = ggml_add(ctx0, matmul_result, w.out_b);

    if (out_T_enc) *out_T_enc = H3;
    return cur;
}

// ============================================================================
// Sinusoidal Relative Position Encoding (Transformer-XL / NeMo style)
// Produces a (d_model, 2*T-1) float table where positions are indexed as:
//   col 0        = max positive offset (query far right of key)
//   col T-1      = zero offset (same position)
//   col 2*T-2    = max negative offset (query far left of key)
// Matches the NeMo RelPositionalEncoding convention used by FastConformer.
// ============================================================================

static std::vector<float> build_rel_pos_enc(int T, int d_model) {
    const int n_pos = 2 * T - 1;  // number of relative positions
    std::vector<float> table((size_t)d_model * n_pos, 0.0f);

    // NeMo encodes positions: p = (T-1) down to -(T-1), step -1
    // i.e., column c corresponds to position (T-1-c)
    for (int c = 0; c < n_pos; c++) {
        float pos = (float)(T - 1 - c);  // positive for left context
        for (int i = 0; i < d_model; i += 2) {
            float freq = expf(-(logf(10000.0f) / d_model) * i);
            float angle = pos * freq;
            table[(size_t)c * d_model + i]     = sinf(angle);  // even dims
            table[(size_t)c * d_model + i + 1] = cosf(angle);  // odd  dims
        }
    }
    return table;
}

// ============================================================================
// Windowed Attention Mask for Cache-Aware Streaming
// ============================================================================

static std::vector<ggml_fp16_t> build_window_mask(int T, int left, int right) {
    const int chunk_size = right + 1;
    const int left_chunks_num = left >= 0 ? left / chunk_size : 10000;
    
    std::vector<ggml_fp16_t> mask((size_t)T * T);
    const ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-1e9f);
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    
    for (int q = 0; q < T; q++) {
        int q_chunk = q / chunk_size;
        for (int k = 0; k < T; k++) {
            int k_chunk = k / chunk_size;
            int diff = q_chunk - k_chunk;
            bool visible = (diff >= 0) && (diff <= left_chunks_num);
            mask[(size_t)q * T + k] = visible ? zero : neg_inf;
        }
    }
    
    return mask;
}

// ============================================================================
// Cache-Aware Conformer Block (Streaming)
// ============================================================================

static ggml_tensor* nemotron_build_block_streaming(
    ggml_context* ctx0,
    ggml_tensor* new_in,
    ggml_tensor* cache_ch,
    ggml_tensor* conv_cache_in,
    ggml_tensor* pos_enc,
    int T_new,
    int T_cache,
    const nemotron_enc_layer& e,
    int n_heads,
    int head_dim,
    int conv_kernel,
    int d_model,
    bool xscaling,
    ggml_tensor* window_mask,
    int layer_idx) {
    
    const int T_total = T_cache + T_new;
    const float eps = 1e-5f;
    
    fprintf(stderr, "DEBUG BLOCK: Start, new_in shape: (%d, %d), T_new=%d, T_cache=%d\n",
            (int)new_in->ne[0], (int)new_in->ne[1], T_new, T_cache);
    
    // ---- FFN1 (half-step) ----
    fprintf(stderr, "DEBUG BLOCK: FFN1 start\n");
    ggml_tensor* norm1 = ggml_norm_affine(ctx0, new_in, e.norm_ff1_w, e.norm_ff1_b, eps);
    fprintf(stderr, "DEBUG BLOCK: After norm_affine\n");
    
    fprintf(stderr, "DEBUG BLOCK: ff1_l1_w shape: (%d, %d)\n",
            (int)e.ff1_l1_w->ne[0], (int)e.ff1_l1_w->ne[1]);
    ggml_tensor* ff1 = ggml_mul_mat(ctx0, e.ff1_l1_w, norm1);
    fprintf(stderr, "DEBUG BLOCK: After ff1 mul_mat, shape: (%d, %d)\n",
            (int)ff1->ne[0], (int)ff1->ne[1]);
    if (e.ff1_l1_b) ff1 = ggml_add(ctx0, ff1, e.ff1_l1_b);
    fprintf(stderr, "DEBUG BLOCK: After ff1 bias add\n");
    ff1 = ggml_silu(ctx0, ff1);
    fprintf(stderr, "DEBUG BLOCK: After silu, ff1 shape: (%d, %d), ff1_l2_w shape: (%d, %d)\n",
            (int)ff1->ne[0], (int)ff1->ne[1], (int)e.ff1_l2_w->ne[0], (int)e.ff1_l2_w->ne[1]);
    ff1 = ggml_mul_mat(ctx0, e.ff1_l2_w, ff1);
    fprintf(stderr, "DEBUG BLOCK: After ff1_l2 mul_mat\n");
    if (e.ff1_l2_b) ff1 = ggml_add(ctx0, ff1, e.ff1_l2_b);
    ff1 = ggml_scale(ctx0, ff1, 0.5f);
    
    ggml_tensor* res1 = ggml_add(ctx0, new_in, ff1);
    
    // Concatenate cache for attention
    ggml_tensor* attn_in = cache_ch ? ggml_concat(ctx0, cache_ch, res1, 1) : res1;
    
    // ---- Attention ----
    fprintf(stderr, "DEBUG BLOCK: Attention start, attn_in shape: (%d, %d)\n",
            (int)attn_in->ne[0], (int)attn_in->ne[1]);
    ggml_tensor* norm_attn = ggml_norm_affine(ctx0, attn_in, e.norm_attn_w, e.norm_attn_b, eps);
    fprintf(stderr, "DEBUG BLOCK: After norm_attn, shape: (%d, %d)\n",
            (int)norm_attn->ne[0], (int)norm_attn->ne[1]);
    
    fprintf(stderr, "DEBUG BLOCK: attn_q_w shape: (%d, %d)\n",
            (int)e.attn_q_w->ne[0], (int)e.attn_q_w->ne[1]);
    ggml_tensor* Q = ggml_mul_mat(ctx0, e.attn_q_w, norm_attn);
    fprintf(stderr, "DEBUG BLOCK: Q created, shape: (%d, %d)\n",
            (int)Q->ne[0], (int)Q->ne[1]);
    ggml_tensor* K = ggml_mul_mat(ctx0, e.attn_k_w, norm_attn);
    fprintf(stderr, "DEBUG BLOCK: K created\n");
    ggml_tensor* V = ggml_mul_mat(ctx0, e.attn_v_w, norm_attn);
    fprintf(stderr, "DEBUG BLOCK: V created\n");
    
    if (e.attn_q_b) Q = ggml_add(ctx0, Q, e.attn_q_b);
    if (e.attn_k_b) K = ggml_add(ctx0, K, e.attn_k_b);
    if (e.attn_v_b) V = ggml_add(ctx0, V, e.attn_v_b);
    fprintf(stderr, "DEBUG BLOCK: After Q/K/V bias adds\n");

    // Reshape for multi-head: (d, T) -> (head_dim, n_heads, T)
    Q = ggml_reshape_3d(ctx0, Q, head_dim, n_heads, T_total);
    K = ggml_reshape_3d(ctx0, K, head_dim, n_heads, T_total);
    V = ggml_reshape_3d(ctx0, V, head_dim, n_heads, T_total);
    fprintf(stderr, "DEBUG BLOCK: After reshape, Q:(%d,%d,%d) K:(%d,%d,%d) V:(%d,%d,%d)\n",
            (int)Q->ne[0], (int)Q->ne[1], (int)Q->ne[2],
            (int)K->ne[0], (int)K->ne[1], (int)K->ne[2],
            (int)V->ne[0], (int)V->ne[1], (int)V->ne[2]);
    
    // Q, K: permute to (head_dim, T, n_heads) for K @ Q
    Q = ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3));  // (head_dim, T, n_heads)
    K = ggml_cont(ctx0, ggml_permute(ctx0, K, 0, 2, 1, 3));  // (head_dim, T, n_heads)
    // V: permute to (head_dim, T_total, n_heads) for context = V @ KQ^T
    // Original V after reshape is (head_dim, n_heads, T_total) -> dim0=head_dim, dim1=n_heads, dim2=T_total
    // We want dim0=head_dim, dim1=T_total, dim2=n_heads -> permute(0, 2, 1, 3)
    V = ggml_cont(ctx0, ggml_permute(ctx0, V, 0, 2, 1, 3));
    fprintf(stderr, "DEBUG BLOCK: After permute, Q:(%d,%d,%d) K:(%d,%d,%d) V:(%d,%d,%d)\n",
            (int)Q->ne[0], (int)Q->ne[1], (int)Q->ne[2],
            (int)K->ne[0], (int)K->ne[1], (int)K->ne[2],
            (int)V->ne[0], (int)V->ne[1], (int)V->ne[2]);
    
    // Relative positional encoding: R = attn_pos_w @ pos_enc
    // pos_enc: (d_model, 2T-1), R: (d_model, 2T-1) -> reshape to (head_dim, n_heads, 2T-1)
    ggml_tensor* R = ggml_mul_mat(ctx0, e.attn_pos_w, pos_enc);
    R = ggml_reshape_3d(ctx0, R, head_dim, n_heads, 2 * T_total - 1);
    R = ggml_cont(ctx0, ggml_permute(ctx0, R, 0, 2, 1, 3));  // (head_dim, 2T-1, n_heads)
    
    // pos_bias_u, pos_bias_v: (d_model,) -> (head_dim, n_heads) via reshape_2d
    ggml_tensor* bias_u = ggml_reshape_2d(ctx0, e.pos_bias_u, head_dim, n_heads);
    ggml_tensor* bias_v = ggml_reshape_2d(ctx0, e.pos_bias_v, head_dim, n_heads);
    
    // Q_u = Q + bias_u, Q_v = Q + bias_v
    // Q is (head_dim, T_total, n_heads), bias is (head_dim, n_heads) -> broadcast via repeat
    // Reshape biases to (head_dim, 1, n_heads) then ggml_repeat to (head_dim, T_total, n_heads)
    bias_u = ggml_reshape_3d(ctx0, bias_u, head_dim, 1, n_heads);
    bias_v = ggml_reshape_3d(ctx0, bias_v, head_dim, 1, n_heads);
    bias_u = ggml_repeat(ctx0, bias_u, Q);
    bias_v = ggml_repeat(ctx0, bias_v, Q);
    
    ggml_tensor* Q_u = ggml_add(ctx0, Q, bias_u);  // (head_dim, T_total, n_heads)
    ggml_tensor* Q_v = ggml_add(ctx0, Q, bias_v);  // (head_dim, T_total, n_heads)
    
    // AC term: K^T @ Q_u = (T_total, T_total, n_heads)
    ggml_tensor* AC = ggml_mul_mat(ctx0, K, Q_u);
    
    // BD term: R^T @ Q_v = (2T-1, T_total, n_heads)
    ggml_tensor* BD_raw = ggml_mul_mat(ctx0, R, Q_v);  // (2T-1, T_total, n_heads)
    
    // rel_shift: converts (2T-1, T_total) -> (T_total, T_total) per head
    // BD_raw is (2T-1, T_total, n_heads). Let pos_len = 2*T_total - 1.
    int64_t pos_len = 2 * T_total - 1;
    
    // Step 1: Pad 1 column to the left -> (pos_len+1, T_total, n_heads)
    ggml_tensor* BD_padded = ggml_pad_ext(ctx0, BD_raw, 1, 0, 0, 0, 0, 0, 0, 0);
    
    // Step 2: Make contiguous and reshape to (T_total, pos_len+1, n_heads)
    ggml_tensor* BD_reshaped = ggml_reshape_3d(ctx0, ggml_cont(ctx0, BD_padded), 
                                              T_total, pos_len + 1, n_heads);
    
    // Step 3: Drop first row (slice from row 1 onward) -> (T_total, pos_len, n_heads)
    ggml_tensor* BD_dropped = ggml_view_3d(ctx0, BD_reshaped,
        T_total, pos_len, n_heads,
        BD_reshaped->nb[1], BD_reshaped->nb[2],
        T_total * ggml_element_size(BD_reshaped)); // offset by one row (T_total elements)
        
    // Step 4: Make contiguous and reshape back to (pos_len, T_total, n_heads)
    ggml_tensor* BD_back = ggml_reshape_3d(ctx0, ggml_cont(ctx0, BD_dropped), 
                                          pos_len, T_total, n_heads);
                                          
    // Step 5: Slice to (T_total, T_total, n_heads) - take first T_total rows (in GGML terms: columns of the 2D view)
    ggml_tensor* BD = ggml_view_3d(ctx0, BD_back,
        T_total, T_total, n_heads,
        BD_back->nb[1], BD_back->nb[2], 0);
    
    BD = ggml_cont(ctx0, BD);
    
    // KQ = (AC + BD) * scale
    ggml_tensor* KQ = ggml_add(ctx0, AC, BD);
    KQ = ggml_scale(ctx0, KQ, 1.0f / sqrtf((float)head_dim));
    
    // Apply window mask if provided
    if (window_mask) {
        ggml_tensor* mask_f32 = ggml_cast(ctx0, window_mask, GGML_TYPE_F32);
        KQ = ggml_add(ctx0, KQ, mask_f32);
    }
    
    KQ = ggml_soft_max(ctx0, KQ);
    
    // Attention output: V_perm @ KQ^T
    // We need V to be [T_total, head_dim, n_heads] for mul_mat(V_perm, KQ)
    // Original V is (head_dim, T_total, n_heads) -> so we need to transpose dim 0 and 1.
    ggml_tensor* V_perm = ggml_cont(ctx0, ggml_permute(ctx0, V, 1, 0, 2, 3));  // (T_total, head_dim, n_heads)
    
    // mul_mat(V_perm, KQ) -> computes KQ @ V_perm^T
    // V_perm is [T_total, head_dim], KQ is [T_total, T_total]. Result is [head_dim, T_total, n_heads]
    ggml_tensor* attn_out = ggml_mul_mat(ctx0, V_perm, KQ);
    
    // Now attn_out is [head_dim, T_total, n_heads]. We want [head_dim, n_heads, T_total] before reshape_2d.
    // Dims are 0:head_dim, 1:T_total, 2:n_heads. We want dim0=head_dim, dim1=n_heads, dim2=T_total.
    // permute(0, 2, 1, 3)
    attn_out = ggml_cont(ctx0, ggml_permute(ctx0, attn_out, 0, 2, 1, 3));
    attn_out = ggml_reshape_2d(ctx0, attn_out, d_model, T_total);
    attn_out = ggml_mul_mat(ctx0, e.attn_out_w, attn_out);
    if (e.attn_out_b) attn_out = ggml_add(ctx0, attn_out, e.attn_out_b);
    
    // Extract new frames only (if we used KV cache)
    if (T_cache > 0) {
        attn_out = ggml_view_2d(ctx0, attn_out, d_model, T_new,
                               attn_out->nb[1], T_cache * attn_out->nb[1]);
    }
    
    ggml_tensor* res2 = ggml_add(ctx0, res1, attn_out);
    char name_buf[32];
    snprintf(name_buf, sizeof(name_buf), "res2_l%d", layer_idx);
    ggml_set_name(res2, name_buf);

    // ---- Conv Module with LayerNorm ----
    fprintf(stderr, "DEBUG BLOCK: Conv start, res2 shape: (%d, %d)\n",
            (int)res2->ne[0], (int)res2->ne[1]);
    ggml_tensor* norm_conv = ggml_norm_affine(ctx0, res2, e.norm_conv_w, e.norm_conv_b, eps);
    
    // Pointwise 1 - reshape weight from 1D to 2D for GLU
    ggml_tensor* pw1_w = ggml_reshape_2d(ctx0, e.conv_pw1_w, d_model, 2 * d_model);
    fprintf(stderr, "DEBUG BLOCK: pw1_w reshaped to: (%d, %d)\n",
            (int)pw1_w->ne[0], (int)pw1_w->ne[1]);
    ggml_tensor* conv = ggml_mul_mat(ctx0, pw1_w, norm_conv);
    fprintf(stderr, "DEBUG BLOCK: After conv_pw1 mul_mat, conv shape: (%d, %d)\n",
            (int)conv->ne[0], (int)conv->ne[1]);
    if (e.conv_pw1_b) {
        fprintf(stderr, "DEBUG BLOCK: conv_pw1_b shape: (%d)\n", (int)e.conv_pw1_b->ne[0]);
        conv = ggml_add(ctx0, conv, e.conv_pw1_b);
    }
    fprintf(stderr, "DEBUG BLOCK: After conv_pw1 bias add\n");
    conv = ggml_glu(ctx0, conv, GGML_GLU_OP_SWIGLU, false);  // GLU activation (gate in second half)
    fprintf(stderr, "DEBUG BLOCK: After GLU, conv shape: (%d, %d)\n",
            (int)conv->ne[0], (int)conv->ne[1]);
    
    // Prepend conv cache for depthwise conv
    if (conv_cache_in) {
        conv = ggml_concat(ctx0, conv_cache_in, conv, 1);  // (d, K-1+T_new)
        fprintf(stderr, "DEBUG BLOCK: After concat with conv_cache\n");
    }
    
    // Depthwise conv (causal) - use conv_2d_dw_direct workaround like fastconformer
    fprintf(stderr, "DEBUG BLOCK: DW Conv using conv_2d_dw_direct workaround\n");

    // Reshape weight from (K, 1, C) to (K, 1, 1, C) for conv_2d_dw_direct
    ggml_tensor* dw_w_f32 = ggml_cast(ctx0, e.conv_dw_w, GGML_TYPE_F32);
    ggml_tensor* dw_w_4d = ggml_reshape_4d(ctx0, dw_w_f32, conv_kernel, 1, 1, d_model);

    // Transpose input from (d, T) to (T, d) and reshape to (T, 1, d, 1) for conv2d
    int T_conv = (int)conv->ne[1];  // T is second dimension
    conv = ggml_cont(ctx0, ggml_transpose(ctx0, conv)); // (d, T) → (T, d)
    conv = ggml_reshape_4d(ctx0, conv, T_conv, 1, d_model, 1);

    // Apply depthwise conv with causal padding (conv_kernel-1 left padding, 0 right)
    conv = ggml_conv_2d_dw_direct(ctx0, dw_w_4d, conv, 1, 1, conv_kernel - 1, 0, 1, 1);

    // Crop out the extra right-padding frames to make it causal (symmetric padding added K-1 on both sides)
    conv = ggml_view_4d(ctx0, conv, T_conv, 1, d_model, 1, conv->nb[1], conv->nb[2], conv->nb[3], 0);

    // Permute and reshape back to (d, T)
    conv = ggml_cont(ctx0, ggml_permute(ctx0, conv, 1, 2, 0, 3));
    conv = ggml_reshape_2d(ctx0, conv, d_model, T_conv);

    fprintf(stderr, "DEBUG BLOCK: After conv_2d_dw_direct\n");
    if (e.conv_dw_b) conv = ggml_add(ctx0, conv, e.conv_dw_b);
    fprintf(stderr, "DEBUG BLOCK: After conv_dw bias add\n");
    
    // LayerNorm (Nemotron-specific!)
    conv = ggml_norm_affine(ctx0, conv, e.conv_ln_w, e.conv_ln_b, eps);
    fprintf(stderr, "DEBUG BLOCK: After conv LayerNorm\n");
    conv = ggml_silu(ctx0, conv);
    fprintf(stderr, "DEBUG BLOCK: After conv silu\n");
    
    // Pointwise 2
    fprintf(stderr, "DEBUG BLOCK: conv_pw2_w original shape: (%d), conv shape: (%d, %d)\n",
            (int)e.conv_pw2_w->ne[0],
            (int)conv->ne[0], (int)conv->ne[1]);
    // Reshape conv_pw2_w from 1D (d_model*d_model,) to 2D (d_model, d_model)
    ggml_tensor* pw2_w_reshaped = ggml_reshape_2d(ctx0, e.conv_pw2_w, d_model, d_model);
    fprintf(stderr, "DEBUG BLOCK: pw2_w reshaped to: (%d, %d)\n",
            (int)pw2_w_reshaped->ne[0], (int)pw2_w_reshaped->ne[1]);
    conv = ggml_mul_mat(ctx0, pw2_w_reshaped, conv);
    fprintf(stderr, "DEBUG BLOCK: After conv_pw2, conv shape: (%d, %d)\n",
            (int)conv->ne[0], (int)conv->ne[1]);
    fprintf(stderr, "DEBUG BLOCK: After conv_pw2\n");
    if (e.conv_pw2_b) conv = ggml_add(ctx0, conv, e.conv_pw2_b);
    
    ggml_tensor* res3 = ggml_add(ctx0, res2, conv);
    snprintf(name_buf, sizeof(name_buf), "res3_l%d", layer_idx);
    ggml_set_name(res3, name_buf);
    fprintf(stderr, "DEBUG BLOCK: res3 created\n");
    
    // ---- FFN2 (half-step) ----
    fprintf(stderr, "DEBUG BLOCK: FFN2 start\n");
    ggml_tensor* norm2 = ggml_norm_affine(ctx0, res3, e.norm_ff2_w, e.norm_ff2_b, eps);
    
    fprintf(stderr, "DEBUG BLOCK: ff2_l1_w shape: (%d, %d), norm2 shape: (%d, %d)\n",
            (int)e.ff2_l1_w->ne[0], (int)e.ff2_l1_w->ne[1],
            (int)norm2->ne[0], (int)norm2->ne[1]);
    ggml_tensor* ff2 = ggml_mul_mat(ctx0, e.ff2_l1_w, norm2);
    fprintf(stderr, "DEBUG BLOCK: After ff2_l1\n");
    if (e.ff2_l1_b) ff2 = ggml_add(ctx0, ff2, e.ff2_l1_b);
    ff2 = ggml_silu(ctx0, ff2);
    fprintf(stderr, "DEBUG BLOCK: ff2_l2_w shape: (%d, %d), ff2 shape: (%d, %d)\n",
            (int)e.ff2_l2_w->ne[0], (int)e.ff2_l2_w->ne[1],
            (int)ff2->ne[0], (int)ff2->ne[1]);
    ff2 = ggml_mul_mat(ctx0, e.ff2_l2_w, ff2);
    fprintf(stderr, "DEBUG BLOCK: After ff2_l2\n");
    if (e.ff2_l2_b) ff2 = ggml_add(ctx0, ff2, e.ff2_l2_b);
    ff2 = ggml_scale(ctx0, ff2, 0.5f);
    
    ggml_tensor* res4 = ggml_add(ctx0, res3, ff2);
    
    // ---- Output norm ----
    ggml_tensor* out = ggml_norm_affine(ctx0, res4, e.norm_out_w, e.norm_out_b, eps);
    
    return out;
}

// ============================================================================
// Prompt Kernel (Language Selection)
// ============================================================================

static ggml_tensor* nemotron_build_prompt_kernel(ggml_context* ctx0,
                                                 int prompt_id,
                                                 const nemotron_prompt_kernel& pk,
                                                 int num_prompts_hp,
                                                 int d_model) {
    if (!pk.l0_w || !pk.l2_w) return nullptr;
    
    int actual_num_prompts = (int)pk.l0_w->ne[0];
    
    fprintf(stderr, "DEBUG PROMPT: l0_w shape=(%d, %d), l2_w shape=(%d, %d), num_prompts_hp=%d, actual=%d\n",
            (int)pk.l0_w->ne[0], (int)pk.l0_w->ne[1], (int)pk.l2_w->ne[0], (int)pk.l2_w->ne[1], num_prompts_hp, actual_num_prompts);

    // Create one-hot encoding tensor as a graph input
    // NOTE: Can't use ggml_set_zero/ggml_set_f32_1d with no_alloc=true
    // Instead, create a named input tensor and set its data later
    ggml_tensor* one_hot = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, actual_num_prompts);
    ggml_set_name(one_hot, "prompt_one_hot");
    ggml_set_input(one_hot);
    
    fprintf(stderr, "DEBUG PROMPT: one_hot shape=(%d)\n", (int)one_hot->ne[0]);
    
    // Layer 0: num_prompts → prompt_kernel_in
    ggml_tensor* h = ggml_mul_mat(ctx0, pk.l0_w, one_hot);
    fprintf(stderr, "DEBUG PROMPT: After first mul_mat\n");
    if (pk.l0_b) h = ggml_add(ctx0, h, pk.l0_b);
    h = ggml_relu(ctx0, h);
    
    // Layer 2: prompt_kernel_in → d_model
    h = ggml_mul_mat(ctx0, pk.l2_w, h);
    fprintf(stderr, "DEBUG PROMPT: After second mul_mat\n");
    if (pk.l2_b) h = ggml_add(ctx0, h, pk.l2_b);
    
    return h;  // (d_model,) vector to add to encoder output
}

// ============================================================================
// Encoder Forward Pass (Non-Streaming) with Backend Scheduler
// ============================================================================

static std::vector<float> nemotron_encode(nemotron_context* ctx,
                                          const float* samples,
                                          int n_samples) {
    
    fprintf(stderr, "DEBUG: nemotron_encode START\n");
    
    const auto& hp = ctx->model.hparams;
    const int d_model = (int)hp.d_model;
    const int n_layers = (int)hp.n_layers;
    const int n_heads = (int)hp.n_heads;
    const int head_dim = (int)hp.head_dim;
    const int conv_kernel = (int)hp.conv_kernel;
    
    // Compute mel spectrogram
    fprintf(stderr, "DEBUG: Computing mel spectrogram...\n");
    int T_mel = 0;
    auto mel_data = nemotron_compute_mel(ctx, samples, n_samples, T_mel);
    if (mel_data.empty()) {
        fprintf(stderr, "nemotron: mel computation failed\n");
        return {};
    }
    
    fprintf(stderr, "DEBUG: Mel spectrogram computed, T_mel=%d\n", T_mel);
    
    // Initialize scheduler if needed (lazy initialization)
    if (!ctx->sched) {
        ggml_backend_t backends[2] = {ctx->backend, ctx->backend_cpu};
        int n_be = (ctx->backend != ctx->backend_cpu) ? 2 : 1;
        ctx->sched = ggml_backend_sched_new(backends, nullptr, n_be, 32768, false, false);
        if (!ctx->sched) {
            fprintf(stderr, "nemotron: failed to create backend scheduler\n");
            return {};
        }
    }
    
    // Initialize compute meta buffer if needed
    fprintf(stderr, "DEBUG: Initializing compute meta buffer...\n");
    if (ctx->compute_meta.empty()) {
        // Allocate larger buffer for 24 encoder layers - increased from 8192 to 32768
        ctx->compute_meta.resize(ggml_tensor_overhead() * 32768 + ggml_graph_overhead_custom(32768, false));
    }
    
    fprintf(stderr, "DEBUG: Creating ggml context...\n");
    // Build computation graph
    struct ggml_init_params params = {
        /*.mem_size   =*/ ctx->compute_meta.size(),
        /*.mem_buffer =*/ ctx->compute_meta.data(),
        /*.no_alloc   =*/ true,  // Scheduler handles allocation
    };
    
    struct ggml_context* ctx0 = ggml_init(params);
    struct ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 32768, false);
    
    // Input mel: (n_mels, T_mel, 1, 1)
    ggml_tensor* mel = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, hp.n_mels, T_mel, 1, 1);
    ggml_set_name(mel, "mel_input");
    ggml_set_input(mel);

    // Pre-encode (causal downsampling): mel -> (d_model, T_enc)
    int T_enc = 0;
    ggml_tensor* enc = nemotron_build_pre_encode(ctx0, mel, ctx->model.pre_encode,
                                                 hp.subsampling_channels, &T_enc);
    ggml_set_name(enc, "enc_subsampling");
    
    // Get attention context window
    const int left = hp.att_context_left[ctx->att_context_preset];
    const int right = hp.att_context_right[ctx->att_context_preset];
    
    // Build window mask (T, T, 1) F16 for streaming attention
    auto mask_data = build_window_mask(T_enc, left, right);
    ggml_tensor* window_mask = ggml_new_tensor_3d(ctx0, GGML_TYPE_F16, T_enc, T_enc, 1);
    ggml_set_name(window_mask, "window_mask");
    ggml_set_input(window_mask);
    
    // Relative position encoding table: (d_model, 2*T_enc-1)
    // Filled at runtime with sinusoidal values via build_rel_pos_enc()
    ggml_tensor* pos_enc = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, d_model, 2 * T_enc - 1);
    ggml_set_name(pos_enc, "pos_enc");
    ggml_set_input(pos_enc);
    
    // Encoder layers (non-streaming, no cache)
    for (int i = 0; i < n_layers; i++) {
        enc = nemotron_build_block_streaming(ctx0, enc, nullptr, nullptr, pos_enc,
                                            T_enc, 0, ctx->model.enc[i],
                                            n_heads, head_dim, conv_kernel,
                                            d_model, hp.xscaling, window_mask, i);
    }
    
    // Prompt kernel (language conditioning)
    if (ctx->model.prompt_kernel.l0_w) {
        ggml_tensor* prompt_vec = nemotron_build_prompt_kernel(ctx0, ctx->prompt_id,
                                                               ctx->model.prompt_kernel,
                                                               hp.num_prompts, d_model);
        if (prompt_vec) {
            prompt_vec = ggml_reshape_2d(ctx0, prompt_vec, d_model, 1);
            ggml_tensor* prompt_vec_exp = ggml_repeat(ctx0, prompt_vec, enc);
            enc = ggml_add(ctx0, enc, prompt_vec_exp);
        }
    }
    
    // Mark output
    ggml_set_name(enc, "enc_out");
    ggml_set_output(enc);
    
    // Build forward graph
    ggml_build_forward_expand(gf, enc);
    
    // Allocate graph buffers
    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
        fprintf(stderr, "nemotron: failed to allocate encoder graph\n");
        ggml_free(ctx0);
        return {};
    }

    // Set input tensors AFTER graph allocation so memory is on the backend
    ggml_tensor* mel_in = ggml_graph_get_tensor(gf, "mel_input");
    if (mel_in) {
        ggml_backend_tensor_set(mel_in, mel_data.data(), 0, mel_data.size() * sizeof(float));
    }
    
    ggml_tensor* mask_in = ggml_graph_get_tensor(gf, "window_mask");
    if (mask_in) {
        ggml_backend_tensor_set(mask_in, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));
    }
    
    // Sinusoidal relative position encoding: (d_model, 2*T_enc-1)
    ggml_tensor* pos_in = ggml_graph_get_tensor(gf, "pos_enc");
    if (pos_in) {
        auto pos_data = build_rel_pos_enc(T_enc, d_model);
        ggml_backend_tensor_set(pos_in, pos_data.data(), 0, pos_data.size() * sizeof(float));
    }
    
    // Set prompt one-hot encoding
    ggml_tensor* one_hot_in = ggml_graph_get_tensor(gf, "prompt_one_hot");
    if (one_hot_in) {
        int actual_num_prompts = (int)one_hot_in->ne[0];
        std::vector<float> one_hot_data((size_t)actual_num_prompts, 0.0f);
        if (ctx->prompt_id >= 0 && ctx->prompt_id < actual_num_prompts) {
            one_hot_data[ctx->prompt_id] = 1.0f;
        }
        ggml_backend_tensor_set(one_hot_in, one_hot_data.data(), 0, one_hot_data.size() * sizeof(float));
    }

    // CHECK INPUT TENSORS BEFORE COMPUTE
    if (mel_in) {
        std::vector<float> tmp(ggml_nelements(mel_in));
        ggml_backend_tensor_get(mel_in, tmp.data(), 0, tmp.size() * sizeof(float));
        fprintf(stderr, "DEBUG BEFORE COMPUTE: mel_input[0]=%f, mel_input[%d]=%f\n", tmp[0], (int)tmp.size()/2, tmp[tmp.size()/2]);
    }
    
    // Compute graph
    if (ggml_backend_sched_graph_compute(ctx->sched, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "nemotron: encoder graph compute failed\n");
        ggml_free(ctx0);
        return {};
    }
    
    // DEBUG: analyze mel_input explicitly
    ggml_tensor* debug_mel = ggml_graph_get_tensor(gf, "mel_input");
    if (debug_mel) {
        std::vector<float> data(ggml_nelements(debug_mel));
        ggml_backend_tensor_get(debug_mel, data.data(), 0, data.size() * sizeof(float));
        float d = 0;
        int T = debug_mel->ne[1];
        int d_mod = debug_mel->ne[0];
        if (T > 10) {
            for (int k = 0; k < d_mod; k++) {
                float a = data[k];
                float b = data[(T/2) * d_mod + k];
                d += (a-b)*(a-b);
            }
            fprintf(stderr, "DEBUG AFTER COMPUTE: mel_input[0]=%f, fmid[0]=%f, L2(f0,fmid)=%f\n", data[0], data[(T/2) * d_mod], sqrtf(d));
        }
    }
    
    // DEBUG: analyze intermediate tensors for collapse
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        ggml_tensor* t = ggml_graph_node(gf, i);
        if (!t || !t->name) continue;
        bool want = (strstr(t->name, "res2") || strstr(t->name, "res3") ||
                     strcmp(t->name, "enc_subsampling") == 0 ||
                     strcmp(t->name, "stage0_relu") == 0 ||
                     strcmp(t->name, "stage2_relu") == 0 ||
                     strcmp(t->name, "stage3_conv") == 0 ||
                     strcmp(t->name, "stage5_relu") == 0 ||
                     strcmp(t->name, "stage6_relu") == 0 ||
                     strcmp(t->name, "pre_matmul") == 0 ||
                     strcmp(t->name, "post_matmul") == 0);
        if (!want) continue;

        std::vector<float> data(ggml_nelements(t));
        ggml_backend_tensor_get(t, data.data(), 0, data.size() * sizeof(float));

        // For 4D tensors from conv (W, H, C, N): time is ne[1], feature stride = ne[0]
        // For 2D tensors (feature, T): time is ne[1], feature stride = ne[0]
        // In both cases ne[1] is the time dimension (or outer spatial dim).
        // For 4D, we must step over full (W*H*C) per frame — but after cont the
        // layout is (W, C, T) for pre_matmul (2D). For conv 4D, stride between
        // time steps is ne[0] (W) elements.
        int nd = (int)ggml_n_dims(t);
        int T  = (nd >= 2) ? (int)t->ne[1] : 1;
        int W  = (int)t->ne[0];
        // For 4D (W,H,C,N) layout the stride between H=time steps in memory is W
        // For 2D (features, T) the stride between T steps is W=features
        // Both: offset(t) = t * W — correct for 2D; for 4D only gives c=0 slice.
        if (T > 10) {
            // Compare frame 0 vs frame T/2 across full ne[0] (first channel for 4D)
            float d = 0.0f;
            int stride = W; // elements between consecutive time steps
            for (int k = 0; k < W; k++) {
                float a = data[k];
                float b = data[(T/2) * stride + k];
                d += (a-b)*(a-b);
            }
            fprintf(stderr, "DEBUG COLLAPSE: node %d (%s) dims=(%lld,%lld,%lld) L2(f0,fmid)=%f  v0=%f vmid=%f\n",
                    i, t->name,
                    (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
                    sqrtf(d), data[0], data[(T/2)*stride]);
        }
    }
    
    // Get output tensor
    ggml_tensor* out = ggml_graph_get_tensor(gf, "enc_out");
    if (!out) {
        fprintf(stderr, "nemotron: missing enc_out tensor\n");
        ggml_free(ctx0);
        return {};
    }
    
    std::vector<float> enc_out((size_t)T_enc * d_model);
    ggml_backend_tensor_get(out, enc_out.data(), 0, enc_out.size() * sizeof(float));
    ggml_free(ctx0);
    return enc_out;
}

// ============================================================================
// C API Implementation
// ============================================================================

nemotron_context_params nemotron_context_default_params() {
    nemotron_context_params params;
    params.n_threads = nemotron::config::get_default_thread_count();
    params.use_flash = nemotron::config::optimization::kEnableFlashDefault;
    params.verbosity = (int)nemotron::config::logging::kDefaultLogLevel;
    params.use_gpu = nemotron::config::optimization::kEnableGPUDefault;
    params.att_context_preset = nemotron::config::transcription::kDefaultAttContextPreset;
    params.language = nemotron::config::transcription::kDefaultLanguage;
    return params;
}

nemotron_context* nemotron_init_from_file(const char* path_model,
                                          nemotron_context_params params) {
    
    auto* ctx = new nemotron_context();
    ctx->params = params;
    ctx->n_threads = params.n_threads;
    ctx->att_context_preset = params.att_context_preset;
    
    // Initialize backend
    ggml_backend_load_all();
    
    if (params.use_gpu) {
#if defined(GGML_USE_CUDA)
        ctx->backend = ggml_backend_cuda_init(0);
        if (ctx->backend) {
            fprintf(stderr, "nemotron: using CUDA backend\n");
        }
#elif defined(GGML_USE_METAL)
        ctx->backend = ggml_backend_metal_init();
        if (ctx->backend) {
            fprintf(stderr, "nemotron: using Metal backend\n");
        }
#endif
    }
    
    if (!ctx->backend) {
        ctx->backend = ggml_backend_cpu_init();
        fprintf(stderr, "nemotron: using CPU backend\n");
    }
    
    ctx->backend_cpu = ggml_backend_cpu_init();

    // Load model
    if (!nemotron_load_model(ctx->model, ctx->vocab, ctx->lang_to_prompt,
                            path_model, ctx->backend)) {
        fprintf(stderr, "nemotron: failed to load model from '%s'\n", path_model);
        delete ctx;
        return nullptr;
    }
    
    // Initialize RNN-T weights (CPU)
    core_rnnt::init_predictor_weights(ctx->pred_w,
        ctx->model.predictor.embed_w,
        ctx->model.predictor.lstm0_w_ih, ctx->model.predictor.lstm0_w_hh,
        ctx->model.predictor.lstm0_b_ih, ctx->model.predictor.lstm0_b_hh,
        ctx->model.predictor.lstm1_w_ih, ctx->model.predictor.lstm1_w_hh,
        ctx->model.predictor.lstm1_b_ih, ctx->model.predictor.lstm1_b_hh);
    
    core_rnnt::init_joint_weights(ctx->joint_w,
        ctx->model.joint.enc_w, ctx->model.joint.enc_b,
        ctx->model.joint.pred_w, ctx->model.joint.pred_b,
        ctx->model.joint.out_w, ctx->model.joint.out_b);
    
    // Set language
    if (params.language) {
        nemotron_set_language(ctx, params.language);
    }
    
    // Allocate compute meta buffer - increased for 24 encoder layers
    ctx->compute_meta.resize(512 * 1024 * 1024);  // 512MB (was 256MB)
    
    // Initialize streaming cache
    ctx->enc_cache.resize(ctx->model.hparams.n_layers);
    const int max_cache = 56;  // Max left context
    for (auto& cache : ctx->enc_cache) {
        cache.k_cache.resize(ctx->model.hparams.head_dim * 
                            ctx->model.hparams.n_heads * max_cache);
        cache.v_cache.resize(ctx->model.hparams.head_dim * 
                            ctx->model.hparams.n_heads * max_cache);
        cache.conv_cache.resize(ctx->model.hparams.d_model * 
                               (ctx->model.hparams.conv_kernel - 1));
        cache.n_cached = 0;
        cache.conv_cached = 0;
    }
    
    return ctx;
}

void nemotron_free(nemotron_context* ctx) {
    if (!ctx) return;
    
    if (ctx->model.ctx) {
        ggml_free(ctx->model.ctx);
    }
    if (ctx->model.buf) {
        ggml_backend_buffer_free(ctx->model.buf);
    }
    if (ctx->backend) {
        ggml_backend_free(ctx->backend);
    }
    if (ctx->backend_cpu) {
        ggml_backend_free(ctx->backend_cpu);
    }
    if (ctx->sched) {
        ggml_backend_sched_free(ctx->sched);
    }
    
    delete ctx;
}

void nemotron_result_free(nemotron_result* r) {
    if (!r) return;
    
    if (r->text) {
        free(r->text);
    }
    if (r->tokens) {
        free(r->tokens);
    }
    if (r->words) {
        free(r->words);
    }
    delete r;
}

// ============================================================================
// Transcription API
// ============================================================================

char* nemotron_transcribe(nemotron_context* ctx,
                         const float* samples,
                         int n_samples) {
    if (!ctx || !samples || n_samples <= 0) return nullptr;
    
    fprintf(stderr, "DEBUG: Calling nemotron_encode\n");
    // Encode audio
    auto enc_frames = nemotron_encode(ctx, samples, n_samples);
    fprintf(stderr, "DEBUG: nemotron_encode returned vector of size %zu\n", enc_frames.size());
    if (enc_frames.empty()) return nullptr;
    
    const int d_model = (int)ctx->model.hparams.d_model;
    const int T_enc = (int)enc_frames.size() / d_model;
    
    // RNN-T decode
    fprintf(stderr, "DEBUG: Calling greedy_decode, T_enc=%d\n", T_enc);
    auto tokens = core_rnnt::greedy_decode(
        enc_frames.data(), T_enc, d_model,
        ctx->model.hparams.frame_dur_cs,
        ctx->model.hparams.blank_id,
        ctx->pred_w, ctx->joint_w, 0);
    fprintf(stderr, "DEBUG: greedy_decode finished\n");
    
    // Convert to text
    std::string text;
    for (const auto& tok : tokens) {
        if (tok.id < (int)ctx->vocab.id_to_token.size()) {
            text += ctx->vocab.id_to_token[tok.id];
        }
    }
    
    return strdup(text.c_str());
}

nemotron_result* nemotron_transcribe_ex(nemotron_context* ctx,
                                        const float* samples,
                                        int n_samples,
                                        int64_t t_offset_cs) {
    if (!ctx || !samples || n_samples <= 0) return nullptr;
    
    // Encode
    auto enc_frames = nemotron_encode(ctx, samples, n_samples);
    if (enc_frames.empty()) return nullptr;
    
    const int d_model = (int)ctx->model.hparams.d_model;
    const int T_enc = (int)enc_frames.size() / d_model;
    
    // Decode
    fprintf(stderr, "DEBUG: Calling greedy_decode in _ex, T_enc=%d\n", T_enc);
    auto tokens = core_rnnt::greedy_decode(
        enc_frames.data(), T_enc, d_model,
        ctx->model.hparams.frame_dur_cs,
        ctx->model.hparams.blank_id,
        ctx->pred_w, ctx->joint_w, t_offset_cs);
    fprintf(stderr, "DEBUG: greedy_decode in _ex finished\n");
    
    // Build result
    auto* result = new nemotron_result();
    
    // Full text
    std::string text;
    for (const auto& tok : tokens) {
        if (tok.id < (int)ctx->vocab.id_to_token.size()) {
            text += ctx->vocab.id_to_token[tok.id];
        }
    }
    result->text = strdup(text.c_str());
    
    // Tokens
    result->n_tokens = (int)tokens.size();
    result->tokens = (nemotron_token_data*)malloc(tokens.size() * sizeof(nemotron_token_data));
    for (int i = 0; i < (int)tokens.size(); i++) {
        result->tokens[i].id = tokens[i].id;
        strncpy(result->tokens[i].text, ctx->vocab.id_to_token[tokens[i].id].c_str(), 47);
        result->tokens[i].text[47] = '\0';
        result->tokens[i].t0 = tokens[i].t0_cs;
        result->tokens[i].t1 = tokens[i].t1_cs;
        result->tokens[i].p = 1.0f / (1.0f + expf(-tokens[i].logit));
    }
    
    // Words (simple: split on space)
    result->n_words = 0;
    result->words = nullptr;
    
    return result;
}

nemotron_result* nemotron_transcribe_streaming(nemotron_context* ctx,
                                               const float* samples,
                                               int n_samples,
                                               int chunk_seconds,
                                               int overlap_seconds) {
    // TODO: Implement streaming with cache management
    // For now, fall back to non-streaming
    return nemotron_transcribe_ex(ctx, samples, n_samples, 0);
}

void nemotron_reset_streaming_cache(nemotron_context* ctx) {
    if (!ctx) return;
    
    for (auto& cache : ctx->enc_cache) {
        cache.n_cached = 0;
        cache.conv_cached = 0;
        std::fill(cache.k_cache.begin(), cache.k_cache.end(), 0.0f);
        std::fill(cache.v_cache.begin(), cache.v_cache.end(), 0.0f);
        std::fill(cache.conv_cache.begin(), cache.conv_cache.end(), 0.0f);
    }
}

// ============================================================================
// Model Info
// ============================================================================

int nemotron_n_vocab(nemotron_context* ctx) {
    return ctx ? (int)ctx->model.hparams.vocab_size : 0;
}

int nemotron_blank_id(nemotron_context* ctx) {
    return ctx ? (int)ctx->model.hparams.blank_id : 0;
}

const char* nemotron_token_to_str(nemotron_context* ctx, int token_id) {
    if (!ctx || token_id < 0 || token_id >= (int)ctx->vocab.id_to_token.size()) {
        return nullptr;
    }
    return ctx->vocab.id_to_token[token_id].c_str();
}

int nemotron_sample_rate(nemotron_context* ctx) {
    return ctx ? (int)ctx->model.hparams.sample_rate : 16000;
}

int nemotron_n_mels(nemotron_context* ctx) {
    return ctx ? (int)ctx->model.hparams.n_mels : 128;
}

int nemotron_frame_dur_cs(nemotron_context* ctx) {
    return ctx ? (int)ctx->model.hparams.frame_dur_cs : 8;
}

// ============================================================================
// Decoding Configuration
// ============================================================================

void nemotron_set_temperature(nemotron_context* ctx, float temperature) {
    if (ctx) {
        ctx->decode_temperature = temperature;
    }
}

void nemotron_set_seed(nemotron_context* ctx, uint64_t seed) {
    if (ctx) {
        ctx->decode_seed = seed;
    }
}

void nemotron_set_beam_size(nemotron_context* ctx, int beam_size) {
    if (ctx) {
        ctx->decode_beam_size = beam_size;
    }
}

void nemotron_set_language(nemotron_context* ctx, const char* lang_code) {
    if (!ctx || !lang_code) return;
    
    auto it = ctx->lang_to_prompt.find(lang_code);
    if (it != ctx->lang_to_prompt.end()) {
        ctx->prompt_id = it->second;
        fprintf(stderr, "nemotron: language set to '%s' (prompt_id=%d)\n", 
                lang_code, ctx->prompt_id);
    } else {
        fprintf(stderr, "nemotron: unknown language '%s', using default\n", lang_code);
    }
}

void nemotron_set_maes(nemotron_context* ctx, bool enable,
                      int num_steps, float gamma, int beta) {
    if (ctx) {
        ctx->decode_maes = enable;
        ctx->maes_num_steps = num_steps;
        ctx->maes_gamma = gamma;
        ctx->maes_beta = beta;
    }
}
