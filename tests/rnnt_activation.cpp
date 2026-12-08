#include "core/rnnt_decoder.h"

#include <cmath>
#include <vector>

int main() {
    core_rnnt::JointWeights weights;
    weights.enc_w = {1.0f, -1.0f};
    weights.enc_b = {0.0f, 0.0f};
    weights.pred_w = {0.0f, 0.0f};
    weights.pred_b = {0.0f, 0.0f};
    weights.out_w = {1.0f, 0.0f, 0.0f, 1.0f};
    weights.out_b = {0.0f, 0.0f};
    weights.joint_hidden = 2;
    weights.d_model = 1;
    weights.pred_hidden = 1;
    weights.vocab_total = 2;
    weights.initialized = true;

    const float enc_frame[] = {2.0f};
    std::vector<float> logits;
    core_rnnt::joint_forward(enc_frame, {0.0f}, weights, logits);

    if (logits.size() != 2 || std::abs(logits[0] - 2.0f) > 1e-6f ||
        std::abs(logits[1]) > 1e-6f) {
        return 1;
    }

    return 0;
}
