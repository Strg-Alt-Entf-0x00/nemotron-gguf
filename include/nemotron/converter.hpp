#pragma once

#include <filesystem>
#include <string>

namespace nemotron::converter {

enum class SourceKind {
    invalid,
    nemo_archive,
    pickle_checkpoint,
    safetensors,
    unknown,
};

struct SourceInspection {
    SourceKind kind = SourceKind::unknown;
    std::filesystem::path path;
    std::string message;
};

struct ConversionResult {
    bool converted = false;
    SourceInspection source;
    std::string message;
};

/// Inspect local filenames only. This never opens or deserializes model data.
SourceInspection inspect_source(const std::filesystem::path& source);

/// Fail closed for all sources until native archive parsing and verified tensor
/// mappings are available. Rejected conversions never write or modify output.
ConversionResult convert(const std::filesystem::path& source,
                        const std::filesystem::path& output);

} // namespace nemotron::converter
