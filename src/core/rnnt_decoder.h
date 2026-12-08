// rnnt_decoder.h — RNN-T (Recurrent Neural Network Transducer) Decoder Primitives
//
// Pure RNN-T decoding for Nemotron 3.5 ASR (no TDT durations).
//
// Architecture:
//   - Predictor: 2-layer LSTM (vocab embedding → 640 hidden → 640 hidden)
//   - Joint Network: Linear projections + tanh activation
//   - Greedy Decoding: Emit tokens until blank
//
// RNN-T differs from TDT (Time-Duration Transducer):
//   - TDT: vocab + blank + 5 durations (8198 total for Parakeet)
//   - RNN-T: vocab + blank only (13088 total for Nemotron)
//
// References:
//   - "Sequence Transduction with Recurrent Neural Networks" (Graves, 2012)
//   - NeMo RNN-T implementation (nvidia/nemo)

#pragma once

#include "ggml.h"
#include <vector>
#include <string>

namespace core_rnnt {

// ============================================================================
// LSTM State for Predictor
// ============================================================================

struct LSTMState {
    std::vector<float> h0, c0;  // Layer 0 hidden/cell
    std::vector<float> h1, c1;  // Layer 1 hidden/cell
    
    void init(int hidden_size) {
        h0.assign(hidden_size, 0.0f);
        c0.assign(hidden_size, 0.0f);
        h1.assign(hidden_size, 0.0f);
        c1.assign(hidden_size, 0.0f);
    }
    
    void reset() {
        std::fill(h0.begin(), h0.end(), 0.0f);
        std::fill(c0.begin(), c0.end(), 0.0f);
        std::fill(h1.begin(), h1.end(), 0.0f);
        std::fill(c1.begin(), c1.end(), 0.0f);
    }
};

// ============================================================================
// CPU Weight Caches for Predictor and Joint
// ============================================================================

struct PredictorWeights {
    std::vector<float> embed;       // flattened embed_w tensor (GGML transposed)
    std::vector<float> w_ih_0, w_hh_0, b_ih_0, b_hh_0;  // Layer 0
    std::vector<float> w_ih_1, w_hh_1, b_ih_1, b_hh_1;  // Layer 1
    int H = 0;           // hidden size
    int embed_H = 0;     // ne[0] of embed_w (H dim in GGML layout)
    int embed_vocab = 0; // ne[1] of embed_w (vocab dim in GGML layout)
    bool initialized = false;
};

struct JointWeights {
    std::vector<float> enc_w, enc_b;    // Encoder projection: d_model → joint_hidden
    std::vector<float> pred_w, pred_b;  // Predictor projection: pred_hidden → joint_hidden
    std::vector<float> out_w, out_b;    // Output: joint_hidden → vocab+1
    int joint_hidden = 0;
    int d_model = 0;
    int pred_hidden = 0;
    int vocab_total = 0;
    bool initialized = false;
};

// ============================================================================
// RNN-T Predictor (2-layer LSTM)
// ============================================================================

/// Run predictor forward pass (CPU-based LSTM)
/// @param token_id: Input token (previous output or blank_id for start)
/// @param weights: CPU weight cache
/// @param state: LSTM hidden/cell state (modified in-place)
/// @param out_pred: Output vector (pred_hidden dimension)
void predictor_forward(int token_id, 
                      const PredictorWeights& weights,
                      LSTMState& state,
                      std::vector<float>& out_pred);

// ============================================================================
// RNN-T Joint Network
// ============================================================================

/// Compute joint logits: enc_proj + pred_proj → tanh → out_proj
/// @param enc_frame: Encoder output for one frame (d_model dimension)
/// @param pred_vec: Predictor output (pred_hidden dimension)
/// @param weights: Joint network weights
/// @param out_logits: Output logits (vocab_total = vocab + blank)
void joint_forward(const float* enc_frame,
                  const std::vector<float>& pred_vec,
                  const JointWeights& weights,
                  std::vector<float>& out_logits);

// ============================================================================
// Greedy Decoding
// ============================================================================

struct Token {
    int id;
    float logit;
    int64_t t0_cs;  // Start time (centiseconds)
    int64_t t1_cs;  // End time (centiseconds)
};

/// Greedy RNN-T decode for a single encoder frame
/// Emits tokens until blank is most probable
/// @param enc_frame: Encoder output (d_model dimension)
/// @param frame_idx: Current encoder frame index
/// @param frame_dur_cs: Frame duration in centiseconds (typically 8cs = 80ms)
/// @param blank_id: Blank token ID (typically vocab_size)
/// @param pred_weights: Predictor weights
/// @param joint_weights: Joint network weights
/// @param lstm_state: LSTM state (modified)
/// @param tokens: Output tokens (appended)
void greedy_decode_frame(const float* enc_frame,
                        int frame_idx,
                        int frame_dur_cs,
                        int blank_id,
                        const PredictorWeights& pred_weights,
                        const JointWeights& joint_weights,
                        LSTMState& lstm_state,
                        std::vector<Token>& tokens);

/// Full greedy decode for all encoder frames
/// @param enc_frames: Encoder output (T_enc × d_model, row-major)
/// @param T_enc: Number of encoder frames
/// @param d_model: Encoder dimension
/// @param frame_dur_cs: Frame duration in centiseconds
/// @param blank_id: Blank token ID
/// @param pred_weights: Predictor weights
/// @param joint_weights: Joint network weights
/// @param t_offset_cs: Absolute time offset (for multi-segment audio)
/// @return: Vector of decoded tokens with timestamps
std::vector<Token> greedy_decode(const float* enc_frames,
                                 int T_enc,
                                 int d_model,
                                 int frame_dur_cs,
                                 int blank_id,
                                 const PredictorWeights& pred_weights,
                                 const JointWeights& joint_weights,
                                 int64_t t_offset_cs = 0);

// ============================================================================
// Weight Initialization from GGML Tensors
// ============================================================================

/// Initialize predictor weights from GGML tensors
void init_predictor_weights(PredictorWeights& weights,
                           ggml_tensor* embed_w,
                           ggml_tensor* lstm0_w_ih, ggml_tensor* lstm0_w_hh,
                           ggml_tensor* lstm0_b_ih, ggml_tensor* lstm0_b_hh,
                           ggml_tensor* lstm1_w_ih, ggml_tensor* lstm1_w_hh,
                           ggml_tensor* lstm1_b_ih, ggml_tensor* lstm1_b_hh);

/// Initialize joint network weights from GGML tensors
void init_joint_weights(JointWeights& weights,
                       ggml_tensor* enc_w, ggml_tensor* enc_b,
                       ggml_tensor* pred_w, ggml_tensor* pred_b,
                       ggml_tensor* out_w, ggml_tensor* out_b);

} // namespace core_rnnt
