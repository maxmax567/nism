#include "nism/nixprt.hpp"

#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace nism::nixprt {
namespace {

constexpr std::array<char, 4> kMagic{'N', 'I', 'X', 'P'};
constexpr std::size_t kNameBytes = 32;
constexpr std::size_t kHeaderBytes = 52;
constexpr std::size_t kIndexBytes = 64;

void put_u16(std::vector<std::uint8_t>& out, std::uint16_t value) {
    out.push_back(static_cast<std::uint8_t>(value));
    out.push_back(static_cast<std::uint8_t>(value >> 8));
}

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}

void put_u64(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}

std::uint16_t get_u16(const std::vector<std::uint8_t>& in, std::size_t& p) {
    if (p + 2 > in.size()) throw std::runtime_error("nixprt: truncated u16");
    const auto v = static_cast<std::uint16_t>(in[p]) |
                   (static_cast<std::uint16_t>(in[p + 1]) << 8);
    p += 2;
    return v;
}

std::uint32_t get_u32(const std::vector<std::uint8_t>& in, std::size_t& p) {
    if (p + 4 > in.size()) throw std::runtime_error("nixprt: truncated u32");
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<std::uint32_t>(in[p + i]) << (8 * i);
    p += 4;
    return v;
}

std::uint64_t get_u64(const std::vector<std::uint8_t>& in, std::size_t& p) {
    if (p + 8 > in.size()) throw std::runtime_error("nixprt: truncated u64");
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(in[p + i]) << (8 * i);
    p += 8;
    return v;
}

void append_bytes(std::vector<std::uint8_t>& out, const std::vector<std::uint8_t>& bytes) {
    out.insert(out.end(), bytes.begin(), bytes.end());
}

void append_fixed_name(std::vector<std::uint8_t>& out, const std::string& name) {
    if (name.empty() || name.size() >= kNameBytes) throw std::invalid_argument("nixprt: variant name length");
    out.insert(out.end(), name.begin(), name.end());
    out.resize(out.size() + (kNameBytes - name.size()), 0);
}

std::string read_fixed_name(const std::vector<std::uint8_t>& bytes, std::size_t offset) {
    std::size_t length = 0;
    while (length < kNameBytes && bytes[offset + length] != 0) ++length;
    return std::string(reinterpret_cast<const char*>(bytes.data() + offset), length);
}

std::uint8_t precision_code(Precision precision) {
    return static_cast<std::uint8_t>(precision);
}

Precision code_precision(std::uint8_t code) {
    if (code > static_cast<std::uint8_t>(Precision::Compute)) throw std::runtime_error("nixprt: invalid precision code");
    return static_cast<Precision>(code);
}

void check_region(std::uint64_t offset, std::uint64_t size, std::uint64_t file_size, const char* label) {
    if (offset > file_size || size > file_size - offset) throw std::runtime_error(std::string("nixprt: invalid ") + label + " range");
}

} // namespace

std::uint64_t checksum64(const std::vector<std::uint8_t>& bytes) {
    // FNV-1a 64-bit. This is an integrity checksum, not a cryptographic signature.
    std::uint64_t hash = 14695981039346656037ULL;
    for (const auto byte : bytes) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

void write(const std::string& path, const Package& package) {
    if (package.variants.empty()) throw std::invalid_argument("nixprt: package needs at least one variant");
    if (package.manifest.size() > std::numeric_limits<std::uint64_t>::max()) throw std::length_error("nixprt: manifest too large");

    std::vector<std::uint8_t> index;
    std::vector<std::uint8_t> payload;
    index.reserve(package.variants.size() * kIndexBytes);

    for (const auto& variant : package.variants) {
        append_fixed_name(index, variant.name);
        index.push_back(precision_code(variant.precision));
        index.insert(index.end(), 7, 0);
        put_u64(index, payload.size());
        put_u64(index, variant.data.size());
        put_u64(index, checksum64(variant.data));
        append_bytes(payload, variant.data);
    }

    const auto manifest_offset = static_cast<std::uint64_t>(kHeaderBytes);
    const auto index_offset = manifest_offset + package.manifest.size();
    const auto data_offset = index_offset + index.size();

    std::vector<std::uint8_t> header;
    header.reserve(kHeaderBytes);
    header.insert(header.end(), kMagic.begin(), kMagic.end());
    put_u16(header, kMajorVersion);
    put_u16(header, kMinorVersion);
    put_u32(header, kHeaderBytes);
    put_u64(header, package.manifest.size());
    put_u64(header, index.size());
    put_u64(header, payload.size());
    put_u32(header, static_cast<std::uint32_t>(package.variants.size()));
    put_u32(header, 0); // reserved
    put_u64(header, checksum64(std::vector<std::uint8_t>(header.begin(), header.end())));

    if (header.size() != kHeaderBytes) throw std::logic_error("nixprt: internal header size mismatch");

    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) throw std::runtime_error("nixprt: cannot open output file: " + path);
    file.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    file.write(package.manifest.data(), static_cast<std::streamsize>(package.manifest.size()));
    file.write(reinterpret_cast<const char*>(index.data()), static_cast<std::streamsize>(index.size()));
    file.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    if (!file) throw std::runtime_error("nixprt: write failed: " + path);
    (void)manifest_offset;
    (void)data_offset;
}

Package read(const std::string& path, const ReadOptions& options) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("nixprt: cannot open input file: " + path);
    const auto size = file.tellg();
    if (size < 0) throw std::runtime_error("nixprt: cannot determine file size");
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!file && !bytes.empty()) throw std::runtime_error("nixprt: read failed: " + path);
    if (bytes.size() < kHeaderBytes) throw std::runtime_error("nixprt: file is smaller than header");

    if (!std::equal(kMagic.begin(), kMagic.end(), bytes.begin())) throw std::runtime_error("nixprt: invalid magic");
    std::size_t p = 4;
    const auto major = get_u16(bytes, p);
    const auto minor = get_u16(bytes, p);
    const auto header_size = get_u32(bytes, p);
    const auto manifest_size = get_u64(bytes, p);
    const auto index_size = get_u64(bytes, p);
    const auto payload_size = get_u64(bytes, p);
    const auto variant_count = get_u32(bytes, p);
    (void)get_u32(bytes, p); // reserved
    const auto stored_checksum = get_u64(bytes, p);

    if (major != kMajorVersion || minor > kMinorVersion) throw std::runtime_error("nixprt: unsupported version");
    if (header_size != kHeaderBytes) throw std::runtime_error("nixprt: unsupported header size");
    auto checksum_header = std::vector<std::uint8_t>(bytes.begin(), bytes.begin() + 44);
    if (options.validate_checksums && checksum64(checksum_header) != stored_checksum) throw std::runtime_error("nixprt: header checksum mismatch");
    if (manifest_size > options.max_manifest_bytes || payload_size > options.max_payload_bytes) throw std::runtime_error("nixprt: package exceeds configured limits");
    if (index_size != static_cast<std::uint64_t>(variant_count) * kIndexBytes) throw std::runtime_error("nixprt: invalid index size");

    const auto manifest_offset = static_cast<std::uint64_t>(kHeaderBytes);
    const auto index_offset = manifest_offset + manifest_size;
    const auto data_offset = index_offset + index_size;
    check_region(manifest_offset, manifest_size, bytes.size(), "manifest");
    check_region(index_offset, index_size, bytes.size(), "index");
    check_region(data_offset, payload_size, bytes.size(), "payload");

    Package package;
    package.manifest.assign(reinterpret_cast<const char*>(bytes.data() + manifest_offset), static_cast<std::size_t>(manifest_size));
    std::size_t index_pos = static_cast<std::size_t>(index_offset);
    for (std::uint32_t i = 0; i < variant_count; ++i) {
        const auto name = read_fixed_name(bytes, index_pos);
        index_pos += kNameBytes;
        const auto precision = code_precision(bytes[index_pos++]);
        index_pos += 7;
        const auto offset = get_u64(bytes, index_pos);
        const auto length = get_u64(bytes, index_pos);
        const auto expected_checksum = get_u64(bytes, index_pos);
        check_region(data_offset + offset, length, bytes.size(), "variant");
        VariantBlob variant;
        variant.name = name;
        variant.precision = precision;
        variant.data.assign(bytes.begin() + static_cast<std::ptrdiff_t>(data_offset + offset), bytes.begin() + static_cast<std::ptrdiff_t>(data_offset + offset + length));
        if (options.validate_checksums && checksum64(variant.data) != expected_checksum) throw std::runtime_error("nixprt: variant checksum mismatch: " + name);
        package.variants.push_back(std::move(variant));
    }
    return package;
}

} // namespace nism::nixprt
