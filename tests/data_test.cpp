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

    nism::BatchLoader loader({{1, 2, 3, 4}, {5, 6, 7}}, 2, 3, 0);
    assert(loader.has_next());
    const auto batch = loader.next();
    assert(batch.inputs.shape() == std::vector<std::size_t>({2, 3}));
    assert(batch.targets.shape() == std::vector<std::size_t>({2, 3}));
    assert(batch.lengths[0] == 3);
    assert(batch.lengths[1] == 3);
    assert(batch.attention_mask.data()[0] == 1.0f);
    assert(batch.attention_mask.data()[5] == 1.0f);
    assert(batch.inputs.data()[3] == 4.0f && batch.targets.data()[3] == 5.0f);
    assert(batch.inputs.data()[5] == 6.0f && batch.targets.data()[5] == 7.0f);
    assert(!loader.has_next());
    loader.reset();
    assert(loader.has_next());
    assert(loader.next().targets.data()[3] == 5.0f);
    assert(!loader.has_next());

    nism::BatchLoader tail_loader({{1, 2, 3}}, 4, 4, 0);
    const auto tail = tail_loader.next();
    assert(tail.inputs.shape() == std::vector<std::size_t>({1, 2}));
    assert(tail.lengths[0] == 2 && tail.attention_mask.data()[1] == 1.0f);
    assert(!tail_loader.has_next());

    nism::BatchLoader sync_loader({{9, 8, 7, 6, 5, 4, 3, 2, 1}}, 2, 3, 0);
    nism::BatchLoader source_loader({{9, 8, 7, 6, 5, 4, 3, 2, 1}}, 2, 3, 0);
    nism::PrefetchBatchLoader prefetched(source_loader, 2);
    while (sync_loader.has_next()) {
        assert(prefetched.has_next());
        const auto expected = sync_loader.next();
        const auto actual = prefetched.next();
        assert(actual.inputs.shape() == expected.inputs.shape());
        assert(actual.targets.shape() == expected.targets.shape());
        assert(actual.attention_mask.shape() == expected.attention_mask.shape());
        assert(actual.inputs.data() == expected.inputs.data());
        assert(actual.targets.data() == expected.targets.data());
        assert(actual.attention_mask.data() == expected.attention_mask.data());
        assert(actual.lengths == expected.lengths);
    }
    assert(!prefetched.has_next());
    prefetched.reset();
    assert(prefetched.has_next());
    assert(prefetched.next().inputs.data()[0] == 9.0f);

    nism::Tensor no_grad_tensor({2}, {1.0f, 2.0f});
    assert(no_grad_tensor.grad().size() == 2);
    assert(no_grad_tensor.grad()[0] == 0.0f && no_grad_tensor.grad()[1] == 0.0f);
    no_grad_tensor.set_requires_grad(true);
    assert(no_grad_tensor.grad().size() == 2 && no_grad_tensor.grad()[0] == 0.0f);
    no_grad_tensor.set_requires_grad(false);
    assert(no_grad_tensor.grad().size() == 2 && no_grad_tensor.grad()[1] == 0.0f);
    return 0;
}
