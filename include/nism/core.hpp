#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace nism {

enum class Backend { GenericCPU, CUDA, RiscVExperimental };
enum class Precision { Binary, Ternary, Int4, Int8, FP16, BF16, FP32, Compute };

struct RuntimeInfo {
    Backend backend;
    std::string name;
    std::uint64_t memory_bytes;
};

struct ExpertCellContract {
    std::string cell_id;
    std::string group_id;
    std::string contract_version = "1.0";
    std::uint32_t hidden_size = 0;
    Precision input_precision = Precision::BF16;
    Precision output_precision = Precision::BF16;
    bool supports_training = false;
    bool supports_cuda = false;
    bool supports_cpu = true;
};

struct ExpertCellDescriptor {
    ExpertCellContract contract;
    std::string implementation;
    std::vector<Precision> variants;
};

[[nodiscard]] RuntimeInfo runtime_info();
[[nodiscard]] std::string_view precision_name(Precision precision);
[[nodiscard]] std::string_view backend_name(Backend backend);

} // namespace nism
