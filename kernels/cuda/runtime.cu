#include "nism/cuda_runtime.hpp"

#include <cuda_runtime.h>
#include <stdexcept>
#include <utility>

namespace nism::cuda_runtime {
namespace {
void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
cudaStream_t as_stream(const Stream* stream) {
    return stream ? static_cast<cudaStream_t>(stream->native_handle()) : nullptr;
}
}

Stream::Stream() {
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    handle_ = stream;
}

Stream::~Stream() {
    if (handle_) cudaStreamDestroy(static_cast<cudaStream_t>(handle_));
}

Stream::Stream(Stream&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}

Stream& Stream::operator=(Stream&& other) noexcept {
    if (this != &other) {
        if (handle_) cudaStreamDestroy(static_cast<cudaStream_t>(handle_));
        handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
}

void Stream::synchronize() const {
    check(cudaStreamSynchronize(static_cast<cudaStream_t>(handle_)));
}

void* Stream::native_handle() const noexcept { return handle_; }

DeviceBuffer::DeviceBuffer(std::size_t bytes) { resize(bytes); }

DeviceBuffer::~DeviceBuffer() { clear(); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_bytes_(std::exchange(other.size_bytes_, 0)) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        clear();
        data_ = std::exchange(other.data_, nullptr);
        size_bytes_ = std::exchange(other.size_bytes_, 0);
    }
    return *this;
}

void DeviceBuffer::resize(std::size_t bytes) {
    if (bytes == size_bytes_) return;
    clear();
    if (bytes == 0) return;
    check(cudaMalloc(&data_, bytes));
    size_bytes_ = bytes;
}

void DeviceBuffer::upload(const void* host, std::size_t bytes, const Stream* stream) {
    if (!host || bytes > size_bytes_) throw std::invalid_argument("nism cuda: invalid upload range");
    check(cudaMemcpyAsync(data_, host, bytes, cudaMemcpyHostToDevice, as_stream(stream)));
    if (!stream) check(cudaStreamSynchronize(nullptr));
}

void DeviceBuffer::download(void* host, std::size_t bytes, const Stream* stream) const {
    if (!host || bytes > size_bytes_) throw std::invalid_argument("nism cuda: invalid download range");
    check(cudaMemcpyAsync(host, data_, bytes, cudaMemcpyDeviceToHost, as_stream(stream)));
    if (!stream) check(cudaStreamSynchronize(nullptr));
}

void DeviceBuffer::clear() noexcept {
    if (data_) cudaFree(data_);
    data_ = nullptr;
    size_bytes_ = 0;
}

void* DeviceBuffer::data() noexcept { return data_; }
const void* DeviceBuffer::data() const noexcept { return data_; }
std::size_t DeviceBuffer::size_bytes() const noexcept { return size_bytes_; }

bool available() noexcept {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

} // namespace nism::cuda_runtime
