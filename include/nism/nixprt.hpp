#pragma once

#include "nism/core.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace nism::nixprt {

inline constexpr std::uint16_t kMajorVersion = 0;
inline constexpr std::uint16_t kMinorVersion = 1;

struct VariantBlob {
    std::string name;
    Precision precision = Precision::FP16;
    std::vector<std::uint8_t> data;
};

struct Package {
    ExpertCellDescriptor cell;
    std::string manifest;
    std::vector<VariantBlob> variants;
};

struct ReadOptions {
    bool validate_checksums = true;
    std::uint64_t max_manifest_bytes = 16 * 1024 * 1024;
    std::uint64_t max_payload_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
};

void write(const std::string& path, const Package& package);
[[nodiscard]] Package read(const std::string& path, const ReadOptions& options = {});
[[nodiscard]] std::uint64_t checksum64(const std::vector<std::uint8_t>& bytes);

} // namespace nism::nixprt
