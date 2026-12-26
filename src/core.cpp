#include "nism/core.hpp"

namespace nism {

RuntimeInfo runtime_info() {
    return RuntimeInfo{
        .backend = Backend::GenericCPU,
        .name = "generic-cpu",
        .memory_bytes = 0,
    };
}

std::string_view precision_name(Precision precision) {
    switch (precision) {
        case Precision::Binary: return "binary";
        case Precision::Ternary: return "ternary";
        case Precision::Int4: return "int4";
        case Precision::Int8: return "int8";
        case Precision::FP16: return "fp16";
        case Precision::BF16: return "bf16";
        case Precision::FP32: return "fp32";
        case Precision::Compute: return "compute";
    }
    return "unknown";
}

std::string_view backend_name(Backend backend) {
    switch (backend) {
        case Backend::GenericCPU: return "generic-cpu";
        case Backend::CUDA: return "cuda";
    }
    return "unknown";
}

} // namespace nism
