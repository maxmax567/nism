#include "nism/data.hpp"
#include <cassert>
#include <cstdio>

int main() {
    nism::BPETokenizer tokenizer;
    tokenizer.train({"hello hello", "hello world"}, 270);
    const auto encoded = tokenizer.encode("hello");
    assert(!encoded.empty());
    assert(encoded.back() == nism::BPETokenizer::end_of_text_id);
    assert(tokenizer.decode(encoded) == "hello");

    const std::string path = "build/test-tokenizer.bpe";
    tokenizer.save(path);
    const auto restored = nism::BPETokenizer::load(path);
    assert(restored.encode("hello") == encoded);
    std::remove(path.c_str());

    nism::BatchLoader loader({{1, 2, 3, 4}, {5, 6, 7}}, 2, 4, 0);
    assert(loader.has_next());
    const auto batch = loader.next();
    assert(batch.inputs.shape() == std::vector<std::size_t>({2, 3}));
    assert(batch.targets.shape() == std::vector<std::size_t>({2, 3}));
    assert(batch.lengths[0] == 3);
    assert(batch.lengths[1] == 2);
    assert(batch.attention_mask.data()[0] == 1.0f);
    assert(batch.attention_mask.data()[5] == 0.0f);
    assert(!loader.has_next());
    return 0;
}
