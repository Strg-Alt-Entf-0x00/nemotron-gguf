#include <nemotron/engine.hpp>

int main() {
    const auto params = nemotron_context_default_params();
    nemotron::Engine engine;
    return params.n_threads < 0 || engine.is_loaded() ? 1 : 0;
}
