#include <nemotron/converter.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

namespace {

bool expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        return false;
    }
    return true;
}

class TestDirectory {
public:
    TestDirectory() {
        const auto nonce = std::chrono::steady_clock::now()
                               .time_since_epoch()
                               .count();
        path_ = std::filesystem::current_path() /
                ("nemotron-converter-safety-" + std::to_string(nonce));
        std::filesystem::create_directory(path_);
    }

    ~TestDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }

    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

bool touch(const std::filesystem::path& path) {
    std::ofstream file(path, std::ios::binary);
    file << "not a real model; filename-only safety test";
    return file.good();
}

} // namespace

int main() {
    TestDirectory test_directory;
    const auto root = test_directory.path();
    const auto nemo = root / "official.nemo";
    const auto pickle = root / "weights.PTH";
    const auto safe_tensors = root / "model.safetensors";
    const auto output = root / "must-not-exist.gguf";
    const auto existing_output = root / "existing.gguf";

    if (!expect(touch(nemo), "could not create .nemo test fixture") ||
        !expect(touch(pickle), "could not create .pth test fixture") ||
        !expect(touch(safe_tensors), "could not create SafeTensors test fixture") ||
        !expect(touch(existing_output), "could not create existing output fixture")) {
        return 1;
    }
    {
        std::ofstream file(existing_output, std::ios::binary | std::ios::trunc);
        file << "preserve this existing output";
        if (!expect(file.good(), "could not write existing output fixture")) {
            return 1;
        }
    }

    const auto nemo_result = nemotron::converter::convert(nemo, output);
    if (!expect(!nemo_result.converted, ".nemo input must be rejected") ||
        !expect(nemo_result.source.kind ==
                    nemotron::converter::SourceKind::nemo_archive,
                ".nemo extension must be detected without reading its contents") ||
        !expect(nemo_result.message.find("does not match pinned official Nemotron") !=
                    std::string::npos,
                ".nemo rejection must explain exact-source validation") ||
        !expect(!std::filesystem::exists(output),
                "rejected conversion must not create output")) {
        return 1;
    }

    const auto pickle_result = nemotron::converter::convert(pickle, output);
    if (!expect(!pickle_result.converted, "PyTorch checkpoint must be rejected") ||
        !expect(pickle_result.source.kind ==
                    nemotron::converter::SourceKind::pickle_checkpoint,
                "case-insensitive pickle extension must be detected")) {
        return 1;
    }

    const auto safe_result = nemotron::converter::convert(safe_tensors, output);
    if (!expect(!safe_result.converted,
                "SafeTensors must not be claimed as converted without a mapping") ||
        !expect(safe_result.source.kind ==
                    nemotron::converter::SourceKind::safetensors,
                "SafeTensors extension must be recognized") ||
        !expect(safe_result.message.find("mapping is not implemented") !=
                    std::string::npos,
                "SafeTensors rejection must identify the missing mapping")) {
        return 1;
    }

    const auto preserved_result =
        nemotron::converter::convert(nemo, existing_output);
    std::ifstream preserved_file(existing_output, std::ios::binary);
    const std::string preserved_contents(
        (std::istreambuf_iterator<char>(preserved_file)),
        std::istreambuf_iterator<char>());
    if (!expect(!preserved_result.converted,
                "unsupported source must not overwrite an existing output") ||
        !expect(preserved_contents == "preserve this existing output",
                "unsupported source must preserve existing output bytes") ||
        !expect(preserved_result.message.find("not written or modified") !=
                    std::string::npos,
                "rejection message must accurately describe existing output")) {
        return 1;
    }

    const auto mixed_directory = root / "mixed";
    std::filesystem::create_directory(mixed_directory);
    if (!expect(touch(mixed_directory / "weights.safetensors"),
                "could not create mixed-directory SafeTensors fixture") ||
        !expect(touch(mixed_directory / "weights.ckpt"),
                "could not create mixed-directory checkpoint fixture")) {
        return 1;
    }
    const auto mixed_result =
        nemotron::converter::inspect_source(mixed_directory);
    if (!expect(mixed_result.kind ==
                    nemotron::converter::SourceKind::pickle_checkpoint,
                "unsafe checkpoint must take precedence in mixed source folders")) {
        return 1;
    }

    const auto missing = nemotron::converter::inspect_source(root / "missing.nemo");
    return expect(missing.kind == nemotron::converter::SourceKind::invalid,
                  "missing source must fail closed")
               ? 0
               : 1;
}
