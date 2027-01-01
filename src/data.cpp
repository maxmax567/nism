#include "nism/data.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace nism {
namespace {
std::string pair_key(const std::string& left, const std::string& right) { return left + '\x1f' + right; }
std::string json_text(const std::string& line) {
    const auto key = line.find("\"text\""); if (key == std::string::npos) return {};
    auto start = line.find('"', line.find(':', key) + 1); if (start == std::string::npos) return {};
    ++start; std::string result; bool escaped = false;
    for (std::size_t i = start; i < line.size(); ++i) { const char c = line[i]; if (escaped) { result += c == 'n' ? '\n' : c == 'r' ? '\r' : c == 't' ? '\t' : c; escaped = false; } else if (c == '\\') escaped = true; else if (c == '"') break; else result += c; }
    return result;
}
}

BPETokenizer::BPETokenizer() {
    for (std::size_t i = 0; i < 256; ++i) { const std::string token(1, static_cast<char>(i)); token_to_id_[token] = static_cast<std::uint32_t>(i); id_to_token_.push_back(token); }
    id_to_token_.push_back("<unk>"); token_to_id_["<unk>"] = unknown_id;
    id_to_token_.push_back("<eot>"); token_to_id_["<eot>"] = end_of_text_id;
}
void BPETokenizer::train(const std::vector<std::string>& texts, std::size_t vocabulary_size) {
    if (vocabulary_size < 258) throw std::invalid_argument("BPETokenizer: vocabulary_size must be at least 258");
    std::vector<std::vector<std::string>> corpus;
    for (const auto& text : texts) { std::vector<std::string> tokens; for (unsigned char c : text) tokens.emplace_back(1, static_cast<char>(c)); tokens.push_back("<eot>"); corpus.push_back(std::move(tokens)); }
    while (id_to_token_.size() < vocabulary_size) {
        std::map<std::pair<std::string, std::string>, std::size_t> counts;
        for (const auto& sequence : corpus) for (std::size_t i = 1; i < sequence.size(); ++i) ++counts[{sequence[i - 1], sequence[i]}];
        if (counts.empty()) break;
        const auto best = std::max_element(counts.begin(), counts.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        if (best->second == 0) break;
        const auto merged = best->first.first + best->first.second; const auto id = static_cast<std::uint32_t>(id_to_token_.size());
        id_to_token_.push_back(merged); token_to_id_[merged] = id; merge_rank_[pair_key(best->first.first, best->first.second)] = static_cast<std::uint32_t>(merges_.size()); merges_.push_back(best->first);
        for (auto& sequence : corpus) { std::vector<std::string> replaced; for (std::size_t i = 0; i < sequence.size();) { if (i + 1 < sequence.size() && sequence[i] == best->first.first && sequence[i + 1] == best->first.second) { replaced.push_back(merged); i += 2; } else { replaced.push_back(sequence[i++]); } } sequence = std::move(replaced); }
    }
}
std::vector<std::uint32_t> BPETokenizer::encode(const std::string& text) const {
    std::vector<std::string> tokens; for (unsigned char c : text) tokens.emplace_back(1, static_cast<char>(c));
    for (const auto& merge : merges_) { std::vector<std::string> replaced; for (std::size_t i = 0; i < tokens.size();) { if (i + 1 < tokens.size() && tokens[i] == merge.first && tokens[i + 1] == merge.second) { replaced.push_back(tokens[i] + tokens[i + 1]); i += 2; } else replaced.push_back(tokens[i++]); } tokens = std::move(replaced); }
    std::vector<std::uint32_t> ids; ids.reserve(tokens.size() + 1); for (const auto& token : tokens) { const auto found = token_to_id_.find(token); ids.push_back(found == token_to_id_.end() ? unknown_id : found->second); } ids.push_back(end_of_text_id); return ids;
}
std::string BPETokenizer::decode(const std::vector<std::uint32_t>& ids) const { std::string result; for (const auto id : ids) if (id < id_to_token_.size() && id != end_of_text_id) result += id_to_token_[id]; return result; }
void BPETokenizer::save(const std::string& path) const { std::ofstream out(path); if (!out) throw std::runtime_error("BPETokenizer: cannot save"); out << "NISM_BPE 1\n" << id_to_token_.size() << "\n"; for (const auto& token : id_to_token_) out << token.size() << ' ' << token << '\n'; out << merges_.size() << '\n'; for (const auto& merge : merges_) out << merge.first.size() << ' ' << merge.first << ' ' << merge.second.size() << ' ' << merge.second << '\n'; }
BPETokenizer BPETokenizer::load(const std::string& path) { std::ifstream in(path); if (!in) throw std::runtime_error("BPETokenizer: cannot load"); std::string magic; int version; in >> magic >> version; if (magic != "NISM_BPE" || version != 1) throw std::runtime_error("BPETokenizer: unsupported format"); BPETokenizer tokenizer; std::size_t count; in >> count; tokenizer.id_to_token_.clear(); tokenizer.token_to_id_.clear(); for (std::size_t i = 0; i < count; ++i) { std::size_t length; in >> length; in.get(); std::string token(length, '\0'); in.read(token.data(), static_cast<std::streamsize>(length)); in.get(); tokenizer.token_to_id_[token] = static_cast<std::uint32_t>(i); tokenizer.id_to_token_.push_back(std::move(token)); } std::size_t merges; in >> merges; for (std::size_t i = 0; i < merges; ++i) { std::size_t left_size, right_size; std::string left, right; in >> left_size; in.get(); left.resize(left_size); in.read(left.data(), static_cast<std::streamsize>(left_size)); in >> right_size; in.get(); right.resize(right_size); in.read(right.data(), static_cast<std::streamsize>(right_size)); tokenizer.merge_rank_[pair_key(left, right)] = static_cast<std::uint32_t>(i); tokenizer.merges_.push_back({std::move(left), std::move(right)}); } return tokenizer; }

LanguageBatch make_language_batch(const std::vector<std::vector<std::uint32_t>>& sequences, std::size_t pad_id) {
    if (sequences.empty()) throw std::invalid_argument("make_language_batch: empty batch");
    std::size_t maximum_tokens = 2;
    for (const auto& sequence : sequences) maximum_tokens = std::max(maximum_tokens, sequence.size());
    const std::size_t width = maximum_tokens - 1;
    std::vector<float> inputs(sequences.size() * width, static_cast<float>(pad_id)); std::vector<float> targets(inputs.size(), static_cast<float>(pad_id)); std::vector<float> mask(inputs.size(), 0.0f); std::vector<std::size_t> lengths;
    for (std::size_t b = 0; b < sequences.size(); ++b) { const auto length = std::min(width, sequences[b].size() > 0 ? sequences[b].size() - 1 : 0); lengths.push_back(length); for (std::size_t t = 0; t < length; ++t) { inputs[b * width + t] = static_cast<float>(sequences[b][t]); targets[b * width + t] = static_cast<float>(sequences[b][t + 1]); mask[b * width + t] = 1.0f; } }
    return {Tensor({sequences.size(), width}, std::move(inputs)), Tensor({sequences.size(), width}, std::move(targets)), Tensor({sequences.size(), width}, std::move(mask)), std::move(lengths)};
}
BatchLoader::BatchLoader(std::vector<std::vector<std::uint32_t>> sequences, std::size_t batch_size,
                         std::size_t sequence_length, std::size_t pad_id)
    : sequences_(std::move(sequences)), batch_size_(batch_size), sequence_length_(sequence_length), pad_id_(pad_id) {
    if (batch_size == 0 || sequence_length < 2)
        throw std::invalid_argument("BatchLoader: invalid dimensions");
    std::size_t token_count = 0;
    for (const auto& sequence : sequences_) {
        if (sequence.size() > std::numeric_limits<std::size_t>::max() - token_count)
            throw std::length_error("BatchLoader: corpus is too large");
        token_count += sequence.size();
    }
    target_count_ = token_count > 0 ? token_count - 1 : 0;
    reset();
}

void BatchLoader::reset() noexcept {
    cursor_ = 0;
    sequence_index_ = 0;
    token_index_ = 0;
    while (sequence_index_ < sequences_.size() && sequences_[sequence_index_].empty()) ++sequence_index_;
}

void BatchLoader::advance_token() noexcept {
    if (sequence_index_ >= sequences_.size()) return;
    ++token_index_;
    while (sequence_index_ < sequences_.size() && token_index_ >= sequences_[sequence_index_].size()) {
        ++sequence_index_;
        token_index_ = 0;
    }
    while (sequence_index_ < sequences_.size() && sequences_[sequence_index_].empty()) ++sequence_index_;
}

LanguageBatch BatchLoader::next() {
    if (!has_next()) throw std::out_of_range("BatchLoader: no more batches");
    const auto remaining = target_count_ - cursor_;
    const auto windows_remaining = 1 + (remaining - 1) / sequence_length_;
    const auto rows = std::min(batch_size_, windows_remaining);
    std::vector<std::size_t> lengths(rows);
    std::size_t width = 0;
    for (std::size_t row = 0; row < rows; ++row) {
        const auto start = cursor_ + row * sequence_length_;
        lengths[row] = std::min(sequence_length_, target_count_ - start);
        width = std::max(width, lengths[row]);
    }
    std::vector<float> inputs(rows * width, static_cast<float>(pad_id_));
    std::vector<float> targets(inputs.size(), static_cast<float>(pad_id_));
    std::vector<float> mask(inputs.size(), 0.0f);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t token = 0; token < lengths[row]; ++token) {
            inputs[row * width + token] = static_cast<float>(sequences_[sequence_index_][token_index_]);
            advance_token();
            targets[row * width + token] = static_cast<float>(sequences_[sequence_index_][token_index_]);
            mask[row * width + token] = 1.0f;
            ++cursor_;
        }
    }
    return {Tensor({rows, width}, std::move(inputs)), Tensor({rows, width}, std::move(targets)),
            Tensor({rows, width}, std::move(mask)), std::move(lengths)};
}

PrefetchBatchLoader::PrefetchBatchLoader(BatchLoader& loader, std::size_t queue_depth)
    : loader_(loader), queue_depth_(queue_depth) {
    if (queue_depth_ == 0) throw std::invalid_argument("PrefetchBatchLoader: queue_depth must be positive");
    loader_.reset();
    worker_ = std::thread(&PrefetchBatchLoader::produce, this);
}

PrefetchBatchLoader::~PrefetchBatchLoader() { stop_worker(); }

void PrefetchBatchLoader::stop_worker() noexcept {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    condition_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void PrefetchBatchLoader::reset() {
    stop_worker();
    {
        std::lock_guard lock(mutex_);
        queue_.clear();
        worker_error_ = nullptr;
        stopping_ = false;
        done_ = false;
    }
    loader_.reset();
    worker_ = std::thread(&PrefetchBatchLoader::produce, this);
}

bool PrefetchBatchLoader::has_next() const {
    std::unique_lock lock(mutex_);
    condition_.wait(lock, [this] { return !queue_.empty() || done_ || worker_error_ || stopping_; });
    if (!queue_.empty()) return true;
    if (worker_error_) std::rethrow_exception(worker_error_);
    return false;
}

LanguageBatch PrefetchBatchLoader::next() {
    std::unique_lock lock(mutex_);
    condition_.wait(lock, [this] { return !queue_.empty() || done_ || worker_error_ || stopping_; });
    if (!queue_.empty()) {
        auto batch = std::move(queue_.front());
        queue_.pop_front();
        lock.unlock();
        condition_.notify_all();
        return batch;
    }
    if (worker_error_) std::rethrow_exception(worker_error_);
    throw std::out_of_range("PrefetchBatchLoader: no more batches");
}

void PrefetchBatchLoader::produce() {
    while (true) {
        {
            std::unique_lock lock(mutex_);
            condition_.wait(lock, [this] { return stopping_ || queue_.size() < queue_depth_; });
            if (stopping_) return;
        }

        try {
            if (!loader_.has_next()) {
                std::lock_guard lock(mutex_);
                done_ = true;
                condition_.notify_all();
                return;
            }
            auto batch = loader_.next();
            std::lock_guard lock(mutex_);
            if (stopping_) return;
            queue_.push_back(std::move(batch));
            condition_.notify_all();
        } catch (...) {
            std::lock_guard lock(mutex_);
            worker_error_ = std::current_exception();
            done_ = true;
            condition_.notify_all();
            return;
        }
    }
}

void HuggingFaceTextStream::for_each(const Callback& callback) const { const std::string command = "curl --fail --silent --show-error --location '" + url_ + "'"; FILE* pipe = popen(command.c_str(), "r"); if (!pipe) throw std::runtime_error("HuggingFaceTextStream: curl failed to start"); char buffer[8192]; std::string line; while (fgets(buffer, sizeof(buffer), pipe)) { line += buffer; if (!line.empty() && line.back() == '\n') { line.pop_back(); const auto text = json_text(line); if (!text.empty() && !callback(text)) break; line.clear(); } } const int status = pclose(pipe); if (status != 0) throw std::runtime_error("HuggingFaceTextStream: curl returned an error"); }
std::string HuggingFaceTextStream::rows_url(const std::string& dataset, const std::string& config, const std::string& split, std::size_t offset, std::size_t length) { return "https://datasets-server.huggingface.co/rows?dataset=" + dataset + "&config=" + config + "&split=" + split + "&offset=" + std::to_string(offset) + "&length=" + std::to_string(length); }

} // namespace nism
