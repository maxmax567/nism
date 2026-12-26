#pragma once

#include <cstddef>

namespace nism::cuda_runtime {

class Stream {
public:
    Stream();
    ~Stream();
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    Stream(Stream&& other) noexcept;
    Stream& operator=(Stream&& other) noexcept;

    void synchronize() const;
    [[nodiscard]] void* native_handle() const noexcept;

private:
    void* handle_ = nullptr;
};

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t bytes);
    ~DeviceBuffer();
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    void resize(std::size_t bytes);
    void upload(const void* host, std::size_t bytes, const Stream* stream = nullptr);
    void download(void* host, std::size_t bytes, const Stream* stream = nullptr) const;
    void clear() noexcept;

    [[nodiscard]] void* data() noexcept;
    [[nodiscard]] const void* data() const noexcept;
    [[nodiscard]] std::size_t size_bytes() const noexcept;

private:
    void* data_ = nullptr;
    std::size_t size_bytes_ = 0;
};

[[nodiscard]] bool available() noexcept;

} // namespace nism::cuda_runtime
