#pragma once

#include "nism/tensor.hpp"
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <istream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace nism {

class BPETokenizer {
public:
    static constexpr std::uint32_t unknown_id = 256;
    static constexpr std::uint32_t end_of_text_id = 257;

    BPETokenizer();
    void train(const std::vector<std::string>& texts, std::size_t vocabulary_size);
    [[nodiscard]] std::vector<std::uint32_t> encode(const std::string& text) const;
    [[nodiscard]] std::string decode(const std::vector<std::uint32_t>& ids) const;
    [[nodiscard]] std::size_t vocabulary_size() const noexcept { return id_to_token_.size(); }
    void save(const std::string& path) const;
    static BPETokenizer load(const std::string& path);

private:
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, std::uint32_t> token_to_id_;
    std::unordered_map<std::string, std::uint32_t> merge_rank_;
    std::vector<std::pair<std::string, std::string>> merges_;
};

struct LanguageBatch {
    Tensor inputs;
    Tensor targets;
    Tensor attention_mask;
    std::vector<std::size_t> lengths;
};

LanguageBatch make_language_batch(const std::vector<std::vector<std::uint32_t>>& sequences,
                                  std::size_t pad_id = BPETokenizer::end_of_text_id);

class BatchLoader {
public:
    BatchLoader(std::vector<std::vector<std::uint32_t>> sequences, std::size_t batch_size,
                std::size_t sequence_length, std::size_t pad_id = BPETokenizer::end_of_text_id);
    void reset() noexcept;
    [[nodiscard]] bool has_next() const noexcept { return cursor_ < target_count_; }
    LanguageBatch next();

private:
    void advance_token() noexcept;

    std::vector<std::vector<std::uint32_t>> sequences_;
    std::size_t batch_size_;
    std::size_t sequence_length_;
    std::size_t pad_id_;
    std::size_t target_count_ = 0;
    std::size_t cursor_ = 0;
    std::size_t sequence_index_ = 0;
    std::size_t token_index_ = 0;
};

// Prefetches CPU-side batch construction on a bounded background queue.
// The wrapped BatchLoader must not be accessed directly while this wrapper lives.
class PrefetchBatchLoader {
public:
    explicit PrefetchBatchLoader(BatchLoader& loader, std::size_t queue_depth = 2);
    ~PrefetchBatchLoader();
    PrefetchBatchLoader(const PrefetchBatchLoader&) = delete;
    PrefetchBatchLoader& operator=(const PrefetchBatchLoader&) = delete;

    void reset();
    [[nodiscard]] bool has_next() const;
    LanguageBatch next();

private:
    void stop_worker() noexcept;
    void produce();

    BatchLoader& loader_;
    const std::size_t queue_depth_;
    mutable std::mutex mutex_;
    mutable std::condition_variable condition_;
    std::deque<LanguageBatch> queue_;
    std::thread worker_;
    std::exception_ptr worker_error_;
    bool stopping_ = false;
    bool done_ = false;
};

class HuggingFaceTextStream {
public:
    using Callback = std::function<bool(const std::string&)>;
    explicit HuggingFaceTextStream(std::string url) : url_(std::move(url)) {}
    void for_each(const Callback& callback) const;
    [[nodiscard]] static std::string rows_url(const std::string& dataset, const std::string& config,
                                               const std::string& split, std::size_t offset = 0,
                                               std::size_t length = 100);
private:
    std::string url_;
};

} // namespace nism
