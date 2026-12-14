#include <nemotron/engine.hpp>
#include <nemotron/converter.hpp>

int main() {
    const auto params = nemotron_context_default_params();
    const auto source = nemotron::converter::inspect_source("missing.nemo");
    nemotron::Engine engine;
    return params.n_threads < 0 || engine.is_loaded() ||
                   source.kind != nemotron::converter::SourceKind::invalid
               ? 1
               : 0;
}
