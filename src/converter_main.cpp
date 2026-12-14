#include <nemotron/converter.hpp>

#include <iostream>
#include <string>

namespace {

void print_usage() {
    std::cout << "Usage: nemotron-convert --source <local-checkpoint> "
                 "--output <model.gguf>\n"
                 "Inspects local source format and currently fails closed; "
                 "no verified native mapping is available.\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string source;
    std::string output;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--help" || argument == "-h") {
            print_usage();
            return 0;
        }
        if ((argument == "--source" || argument == "--output") &&
            i + 1 < argc) {
            const std::string value = argv[++i];
            if (argument == "--source") {
                source = value;
            } else {
                output = value;
            }
            continue;
        }
        std::cerr << "Unknown or incomplete argument: " << argument << '\n';
        print_usage();
        return 2;
    }

    if (source.empty() || output.empty()) {
        print_usage();
        return 2;
    }

    const auto result = nemotron::converter::convert(source, output);
    if (result.converted) {
        std::cout << result.message << '\n';
        return 0;
    }
    std::cerr << "nemotron-convert: " << result.message << '\n';
    return 1;
}
