// rnnt_decoder.cpp — RNN-T Decoder Implementation

#include "rnnt_decoder.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace core_rnnt {

// ============================================================================
// Helper: Dequantize GGML tensor to float vector
// ============================================================================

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
            out.assign(n, 0.0f);
        }
    } else {
        out.assign(n, 0.0f);
    }
    
    return out;
}

// ============================================================================
// LSTM Cell Forward Pass (CPU)
// ============================================================================

static void lstm_cell_forward(const float* x, int x_dim,
                              const float* w_ih, const float* w_hh,
                              const float* b_ih, const float* b_hh,
                              float* h, float* c, int hidden_size) {
    // LSTM: i, f, g, o = sigmoid(W_ih * x + b_ih + W_hh * h + b_hh)
    // c_new = f * c + i * g
    // h_new = o * tanh(c_new)
    
    std::vector<float> gates(hidden_size * 4, 0.0f);
    
    // W_ih * x + b_ih
    for (int i = 0; i < hidden_size * 4; i++) {
        gates[i] = b_ih[i];
        for (int j = 0; j < x_dim; j++) {
            gates[i] += w_ih[i * x_dim + j] * x[j];
        }
    }
    
    // W_hh * h + b_hh
    for (int i = 0; i < hidden_size * 4; i++) {
        gates[i] += b_hh[i];
        for (int j = 0; j < hidden_size; j++) {
            gates[i] += w_hh[i * hidden_size + j] * h[j];
        }
    }
    
    // Apply activations
    auto sigmoid = [](float x) { return 1.0f / (1.0f + expf(-x)); };
    
    for (int i = 0; i < hidden_size; i++) {
        float i_gate = sigmoid(gates[i]);
        float f_gate = sigmoid(gates[hidden_size + i]);
        float g_gate = tanhf(gates[2 * hidden_size + i]);
        float o_gate = sigmoid(gates[3 * hidden_size + i]);
        
        c[i] = f_gate * c[i] + i_gate * g_gate;
        h[i] = o_gate * tanhf(c[i]);
    }
}

// ============================================================================
// Weight Initialization
// ============================================================================

void init_predictor_weights(PredictorWeights& weights,
                           ggml_tensor* embed_w,
                           ggml_tensor* lstm0_w_ih, ggml_tensor* lstm0_w_hh,
                           ggml_tensor* lstm0_b_ih, ggml_tensor* lstm0_b_hh,
                           ggml_tensor* lstm1_w_ih, ggml_tensor* lstm1_w_hh,
                           ggml_tensor* lstm1_b_ih, ggml_tensor* lstm1_b_hh) {
    
    // embed_w: GGML stores PyTorch [vocab, H] as [H, vocab] (ne[0]=H, ne[1]=vocab)
    // tensor_to_f32 reads in GGML element order: h0v0, h1v0, ..., hHv0, h0v1, ...
    // Store H so embedding lookup can index correctly.
    weights.embed_H = static_cast<int>(embed_w->ne[0]);
    weights.embed_vocab = static_cast<int>(embed_w->ne[1]);
    weights.embed = tensor_to_f32(embed_w);
    weights.w_ih_0 = tensor_to_f32(lstm0_w_ih);
    weights.w_hh_0 = tensor_to_f32(lstm0_w_hh);
    weights.b_ih_0 = tensor_to_f32(lstm0_b_ih);
    weights.b_hh_0 = tensor_to_f32(lstm0_b_hh);
    
    if (lstm1_w_ih) {
        weights.w_ih_1 = tensor_to_f32(lstm1_w_ih);
        weights.w_hh_1 = tensor_to_f32(lstm1_w_hh);
        weights.b_ih_1 = tensor_to_f32(lstm1_b_ih);
        weights.b_hh_1 = tensor_to_f32(lstm1_b_hh);
    }
    
    // Hidden size from bias: bias_ih has shape [4*H]
    weights.H = static_cast<int>(lstm0_b_ih->ne[0]) / 4;
    weights.initialized = true;
    fprintf(stderr, "nemotron: predictor H=%d, embed_vocab=%d, embed_H=%d\n",
            weights.H, weights.embed_vocab, weights.embed_H);
}

void init_joint_weights(JointWeights& weights,
                       ggml_tensor* enc_w, ggml_tensor* enc_b,
                       ggml_tensor* pred_w, ggml_tensor* pred_b,
                       ggml_tensor* out_w, ggml_tensor* out_b) {
    
    weights.enc_w = tensor_to_f32(enc_w);
    weights.enc_b = tensor_to_f32(enc_b);
    weights.pred_w = tensor_to_f32(pred_w);
    weights.pred_b = tensor_to_f32(pred_b);
    weights.out_w = tensor_to_f32(out_w);
    weights.out_b = tensor_to_f32(out_b);
    
    // Infer dimensions from bias shapes and elements to be immune to transpositions
    weights.joint_hidden = static_cast<int>(enc_b->ne[0]);
    weights.d_model = static_cast<int>(weights.enc_w.size() / weights.joint_hidden);
    weights.pred_hidden = static_cast<int>(weights.pred_w.size() / weights.joint_hidden);
    weights.vocab_total = static_cast<int>(out_b->ne[0]);
    weights.initialized = true;
    fprintf(stderr, "DEBUG WEIGHTS: enc_w=[%lld, %lld], pred_w=[%lld, %lld], out_w=[%lld, %lld]\n",
            enc_w->ne[0], enc_w->ne[1], pred_w->ne[0], pred_w->ne[1], out_w->ne[0], out_w->ne[1]);
            
    fprintf(stderr, "DEBUG WEIGHTS DATA: out_w[0..4] = %f, %f, %f, %f, %f\n",
            weights.out_w[0], weights.out_w[1], weights.out_w[2], weights.out_w[3], weights.out_w[4]);
    fprintf(stderr, "DEBUG WEIGHTS DATA: out_b[0..4] = %f, %f, %f, %f, %f\n",
            weights.out_b[0], weights.out_b[1], weights.out_b[2], weights.out_b[3], weights.out_b[4]);
            
    float max_b = -1e9; int max_b_idx = -1;
    for (int i = 0; i < weights.vocab_total; i++) {
        if (weights.out_b[i] > max_b) { max_b = weights.out_b[i]; max_b_idx = i; }
    }
    fprintf(stderr, "DEBUG WEIGHTS DATA: max out_b[%d] = %f\n", max_b_idx, max_b);
}

// ============================================================================
// Predictor Forward
// ============================================================================

void predictor_forward(int token_id, 
                      const PredictorWeights& weights,
                      LSTMState& state,
                      std::vector<float>& out_pred) {
    
    if (!weights.initialized) return;
    
    const int H = weights.H;
    
    // Embedding lookup:
    // blank_id == vocab_size (13087) is OUT OF RANGE of embed table (0..vocab_size-1).
    // NeMo initializes the predictor with a zero-vector for the BOS/blank step,
    // which is equivalent to embedding of a fictitious blank token = all zeros.
    // Any token_id >= embed_vocab is treated as BOS -> zero input.
    std::vector<float> x(H, 0.0f);
    if (token_id >= 0 && token_id < weights.embed_vocab) {
        // Valid token: do embedding lookup. Memory order: [token_id * H + h]
        for (int h = 0; h < H; h++) {
            x[h] = weights.embed[(size_t)token_id * H + h];
        }
    }
    // token_id >= embed_vocab (e.g. blank_id) -> x stays zero (BOS behaviour)
    
    // Layer 0
    lstm_cell_forward(x.data(), H,
                     weights.w_ih_0.data(), weights.w_hh_0.data(),
                     weights.b_ih_0.data(), weights.b_hh_0.data(),
                     state.h0.data(), state.c0.data(), H);
    
    // Layer 1 (if exists)
    if (!weights.w_ih_1.empty()) {
        lstm_cell_forward(state.h0.data(), H,
                         weights.w_ih_1.data(), weights.w_hh_1.data(),
                         weights.b_ih_1.data(), weights.b_hh_1.data(),
                         state.h1.data(), state.c1.data(), H);
        
        out_pred = state.h1;  // Output from layer 1
    } else {
        out_pred = state.h0;  // Single layer
    }
}

// ============================================================================
// Joint Network Forward
// ============================================================================

void joint_forward(const float* enc_frame,
                  const std::vector<float>& pred_vec,
                  const JointWeights& weights,
                  std::vector<float>& out_logits) {
    
    if (!weights.initialized) return;
    
    const int J = weights.joint_hidden;
    const int D = weights.d_model;
    const int P = weights.pred_hidden;
    const int V = weights.vocab_total;
    
    // Encoder projection: d_model → joint_hidden
    std::vector<float> enc_proj(J);
    for (int i = 0; i < J; i++) {
        enc_proj[i] = weights.enc_b[i];
        for (int j = 0; j < D; j++) {
            enc_proj[i] += weights.enc_w[i * D + j] * enc_frame[j];
        }
    }
    
    // Predictor projection: pred_hidden → joint_hidden
    std::vector<float> pred_proj(J);
    for (int i = 0; i < J; i++) {
        pred_proj[i] = weights.pred_b[i];
        for (int j = 0; j < P; j++) {
            pred_proj[i] += weights.pred_w[i * P + j] * pred_vec[j];
        }
    }
    
    // Joint: enc + pred → tanh → out
    std::vector<float> joint_hidden(J);
    float sum_enc = 0, sum_pred = 0, sum_joint = 0;
    for (int i = 0; i < J; i++) {
        joint_hidden[i] = tanhf(enc_proj[i] + pred_proj[i]);
        sum_enc += std::abs(enc_proj[i]);
        sum_pred += std::abs(pred_proj[i]);
        sum_joint += std::abs(joint_hidden[i]);
    }
    
    // Debug print for the first frame to avoid spam
    static int debug_t = 0;
    if (debug_t++ < 5) {
        fprintf(stderr, "DEBUG JOINT: avg_abs(enc_proj)=%f, avg_abs(pred_proj)=%f, avg_abs(joint)=%f\n",
                sum_enc / J, sum_pred / J, sum_joint / J);
        fprintf(stderr, "DEBUG JOINT DATA: enc_proj[0..3]=%f, %f, %f, %f\n", enc_proj[0], enc_proj[1], enc_proj[2], enc_proj[3]);
        fprintf(stderr, "DEBUG JOINT DATA: pred_proj[0..3]=%f, %f, %f, %f\n", pred_proj[0], pred_proj[1], pred_proj[2], pred_proj[3]);
        fprintf(stderr, "DEBUG JOINT DATA: joint_hidden[0..3]=%f, %f, %f, %f\n", joint_hidden[0], joint_hidden[1], joint_hidden[2], joint_hidden[3]);
    }
    
    // Output projection: joint_hidden → vocab+blank
    out_logits.resize(V);
    for (int i = 0; i < V; i++) {
        out_logits[i] = weights.out_b[i];
        for (int j = 0; j < J; j++) {
            out_logits[i] += weights.out_w[i * J + j] * joint_hidden[j];
        }
    }
}

// ============================================================================
// Greedy Decoding
// ============================================================================

std::vector<Token> greedy_decode(const float* enc_frames,
                                 int T_enc,
                                 int d_model,
                                 int frame_dur_cs,
                                 int blank_id,
                                 const PredictorWeights& pred_weights,
                                 const JointWeights& joint_weights,
                                 int64_t t_offset_cs) {
    
    std::vector<Token> tokens;
    if (T_enc == 0) return tokens;
    
    // DEBUG DIAGNOSTICS: full frame diversity analysis
    bool has_nan = false;
    for (int t = 0; t < T_enc; t++) {
        for (int k = 0; k < d_model && k < 8; k++) {
            if (std::isnan(enc_frames[t * d_model + k])) { has_nan = true; break; }
        }
    }
    // Compute L2 distance between frame 0 and frame T/2
    float dist_0_mid = 0.0f, dist_0_last = 0.0f;
    float frame0_std = 0.0f, frame0_mean = 0.0f;
    for (int k = 0; k < d_model; k++) {
        float a = enc_frames[0 * d_model + k];
        float b = enc_frames[(T_enc/2) * d_model + k];
        float c = enc_frames[(T_enc-1) * d_model + k];
        dist_0_mid  += (a - b) * (a - b);
        dist_0_last += (a - c) * (a - c);
        frame0_mean += a;
    }
    frame0_mean /= d_model;
    for (int k = 0; k < d_model; k++) {
        float d = enc_frames[k] - frame0_mean;
        frame0_std += d * d;
    }
    frame0_std = sqrtf(frame0_std / d_model);
    dist_0_mid  = sqrtf(dist_0_mid);
    dist_0_last = sqrtf(dist_0_last);
    fprintf(stderr, "DEBUG ENC: has_nan=%d, frame0_mean=%f, frame0_std=%f\n",
            has_nan, frame0_mean, frame0_std);
    fprintf(stderr, "DEBUG ENC: L2(frame0, frameT/2)=%f, L2(frame0, frameT-1)=%f\n",
            dist_0_mid, dist_0_last);
    fprintf(stderr, "DEBUG ENC: frame0[0..7]=%f %f %f %f %f %f %f %f\n",
            enc_frames[0], enc_frames[1], enc_frames[2], enc_frames[3],
            enc_frames[4], enc_frames[5], enc_frames[6], enc_frames[7]);
    fprintf(stderr, "DEBUG ENC: frameT/2[0..7]=%f %f %f %f %f %f %f %f\n",
            enc_frames[(T_enc/2)*d_model], enc_frames[(T_enc/2)*d_model+1],
            enc_frames[(T_enc/2)*d_model+2], enc_frames[(T_enc/2)*d_model+3],
            enc_frames[(T_enc/2)*d_model+4], enc_frames[(T_enc/2)*d_model+5],
            enc_frames[(T_enc/2)*d_model+6], enc_frames[(T_enc/2)*d_model+7]);
    
    LSTMState lstm_state;
    lstm_state.init(pred_weights.H);
    
    // Initial predictor step: use blank_id as sentinel.
    // predictor_forward treats any id >= embed_vocab as BOS (zero-input vector).
    // blank_id = vocab_size = 13087 is out-of-range by design -> zero BOS input.
    int last_token_id = blank_id;
    std::vector<float> pred_vec;
    predictor_forward(last_token_id, pred_weights, lstm_state, pred_vec);
    fprintf(stderr, "DEBUG BOS: pred_vec[0..3]=%f,%f,%f,%f\n",
            pred_vec.size()>3 ? pred_vec[0] : 0.f,
            pred_vec.size()>3 ? pred_vec[1] : 0.f,
            pred_vec.size()>3 ? pred_vec[2] : 0.f,
            pred_vec.size()>3 ? pred_vec[3] : 0.f);
    
    const int max_symbols_per_frame = 10;
    
    for (int t = 0; t < T_enc; t++) {
        const float* frame = enc_frames + t * d_model;
        
        for (int sym = 0; sym < max_symbols_per_frame; sym++) {
            // Joint network
            std::vector<float> logits;
            joint_forward(frame, pred_vec, joint_weights, logits);
            
            // Argmax
            int best_id = 0;
            float best_logit = logits[0];
            for (int i = 1; i < static_cast<int>(logits.size()); i++) {
                if (logits[i] > best_logit) {
                    best_logit = logits[i];
                    best_id = i;
                }
            }
            
            if (t < 5 && sym == 0) {
                fprintf(stderr, "DEBUG DECODE: t=%d best_id=%d logit=%f\n", t, best_id, best_logit);
            }
            
            // Emit token or stop
            if (best_id == blank_id) {
                break;  // Blank → end of frame, move to next frame (t+1)
            }
            
            Token tok;
            tok.id = best_id;
            tok.logit = best_logit;
            tok.t0_cs = t * frame_dur_cs + t_offset_cs;
            tok.t1_cs = (t + 1) * frame_dur_cs + t_offset_cs;
            tokens.push_back(tok);
            
            // Advance predictor state with the newly emitted token
            last_token_id = best_id;
            predictor_forward(last_token_id, pred_weights, lstm_state, pred_vec);
        }
    }
    
    return tokens;
}

} // namespace core_rnnt
