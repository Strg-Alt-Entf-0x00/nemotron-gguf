#pragma once

#include <filesystem>
#include <string>

namespace nemotron::converter::detail {

struct NativeConversionResult {
    bool converted = false;
    std::string message;
};

NativeConversionResult convert_nemo_native(
    const std::filesystem::path& source,
    const std::filesystem::path& output);

} // namespace nemotron::converter::detail
