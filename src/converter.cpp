#include <nemotron/converter.hpp>

#include "converter_native.hpp"

#include <algorithm>
#include <cctype>
#include <exception>
#include <system_error>
#include <utility>
#include <vector>

namespace nemotron::converter {
namespace {

std::string lowercase_extension(const std::filesystem::path& path) {
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char ch) {
                       return static_cast<char>(std::tolower(ch));
                   });
    return extension;
}

SourceKind kind_for_extension(const std::string& extension) {
    if (extension == ".nemo") {
        return SourceKind::nemo_archive;
    }
    if (extension == ".ckpt" || extension == ".pt" ||
        extension == ".pth" || extension == ".pkl" ||
        extension == ".pickle" || extension == ".bin") {
        return SourceKind::pickle_checkpoint;
    }
    if (extension == ".safetensors") {
        return SourceKind::safetensors;
    }
    return SourceKind::unknown;
}

const char* description_for_kind(SourceKind kind) {
    switch (kind) {
    case SourceKind::nemo_archive:
        return "NeMo .nemo archive";
    case SourceKind::pickle_checkpoint:
        return "PyTorch/Pickle-style checkpoint";
    case SourceKind::safetensors:
        return "SafeTensors source";
    case SourceKind::invalid:
        return "invalid source";
    case SourceKind::unknown:
        return "unrecognized source";
    }
    return "unrecognized source";
}

SourceInspection inspection(SourceKind kind,
                           const std::filesystem::path& path,
                           std::string message) {
    return {kind, path, std::move(message)};
}

} // namespace

SourceInspection inspect_source(const std::filesystem::path& source) {
    if (source.empty()) {
        return inspection(SourceKind::invalid, source, "Source path is empty.");
    }

    std::error_code error;
    const auto status = std::filesystem::status(source, error);
    if (error || !std::filesystem::exists(status)) {
        return inspection(SourceKind::invalid, source,
                          "Source does not exist or cannot be inspected.");
    }

    const SourceKind direct_kind = kind_for_extension(lowercase_extension(source));
    if (direct_kind != SourceKind::unknown) {
        return inspection(direct_kind, source,
                          std::string("Detected ") + description_for_kind(direct_kind) +
                              " by filename only.");
    }

    if (!std::filesystem::is_directory(status)) {
        return inspection(SourceKind::unknown, source,
                          "Source is not a recognized local model format.");
    }

    bool contains_safetensors = false;
    std::vector<std::filesystem::path> blocked_files;
    std::filesystem::directory_iterator entry(source, error);
    const std::filesystem::directory_iterator end;
    if (error) {
        return inspection(SourceKind::invalid, source,
                          "Source directory cannot be inspected.");
    }
    for (; entry != end; entry.increment(error)) {
        if (error) {
            return inspection(SourceKind::invalid, source,
                              "Source directory cannot be inspected.");
        }

        std::error_code item_error;
        if (!entry->is_regular_file(item_error) || item_error) {
            continue;
        }
        const SourceKind child_kind =
            kind_for_extension(lowercase_extension(entry->path()));
        if (child_kind == SourceKind::nemo_archive ||
            child_kind == SourceKind::pickle_checkpoint) {
            blocked_files.push_back(entry->path().filename());
        } else if (child_kind == SourceKind::safetensors) {
            contains_safetensors = true;
        }
    }
    if (error) {
        return inspection(SourceKind::invalid, source,
                          "Source directory cannot be inspected.");
    }

    if (!blocked_files.empty()) {
        return inspection(
            kind_for_extension(lowercase_extension(blocked_files.front())),
            source,
            "Source directory contains a prohibited serialized checkpoint (" +
                blocked_files.front().string() + ").");
    }
    if (contains_safetensors) {
        return inspection(
            SourceKind::safetensors, source,
            "Source directory contains SafeTensors files; Nemotron tensor mapping "
            "is not implemented.");
    }
    return inspection(SourceKind::unknown, source,
                      "Source directory contains no recognized local model files.");
}

ConversionResult convert(const std::filesystem::path& source,
                        const std::filesystem::path& output) {
    SourceInspection found = inspect_source(source);
    std::string message;
    switch (found.kind) {
    case SourceKind::nemo_archive: {
        try {
            const auto native = detail::convert_nemo_native(source, output);
            if (native.converted) {
                return {true, std::move(found), native.message};
            }
            message = native.message;
        } catch (const std::exception& error) {
            message = "Native .nemo conversion failed: ";
            message += error.what();
        }
        break;
    }
    case SourceKind::pickle_checkpoint:
        message = "Native conversion is blocked for PyTorch/Pickle-style input; "
                  "unsafe checkpoint deserialization is not supported.";
        break;
    case SourceKind::safetensors:
        message = "SafeTensors was detected, but a verified Nemotron RNNT tensor "
                  "mapping is not implemented; no GGUF was written.";
        break;
    case SourceKind::invalid:
        message = found.message;
        break;
    case SourceKind::unknown:
        message = "Native conversion requires a verified local Nemotron source; " +
                  found.message;
        break;
    }

    if (!output.empty()) {
        message += " Output was not written or modified: " + output.string();
    } else if (output.empty()) {
        message += " No output path was provided.";
    }
    return {false, std::move(found), std::move(message)};
}

} // namespace nemotron::converter
