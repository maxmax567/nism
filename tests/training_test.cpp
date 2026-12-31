#include "nism/training.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

int main() {
    const nism::Tensor x({4, 1}, {0.0f, 1.0f, 2.0f, 3.0f});
    const nism::Tensor y({4, 1}, {2.0f, 5.0f, 8.0f, 11.0f});
    nism::Linear model(1, 1);
    nism::AdamW optimizer(model.parameters(), 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f);

    float first_loss = 0.0f;
    float last_loss = 0.0f;
    for (int step = 0; step < 1000; ++step) {
        const auto prediction = model.forward(x);
        auto loss = nism::mean_squared_error(prediction, y);
        if (step == 0) first_loss = loss.item();
        last_loss = loss.item();
        loss.backward();
        optimizer.step();
        optimizer.zero_grad();
    }

    assert(last_loss < first_loss * 0.01f);
    const auto prediction = model.forward(x);
    assert(std::abs(prediction.data()[0] - 2.0f) < 0.1f);
    assert(std::abs(prediction.data()[3] - 11.0f) < 0.1f);

    const std::string checkpoint = "build/training-test.nckp";
    nism::save_checkpoint(checkpoint, model, &optimizer);
    assert(std::filesystem::exists(checkpoint));
    for (const auto& entry : std::filesystem::directory_iterator("build"))
        assert(entry.path().filename().string().find("training-test.nckp.tmp.") == std::string::npos);
    nism::Linear restored(1, 1);
    nism::AdamW restored_optimizer(restored.parameters(), 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f);
    nism::load_checkpoint(checkpoint, restored, &restored_optimizer);
    assert(restored_optimizer.step_count() == optimizer.step_count());
    const auto restored_prediction = restored.forward(x);
    for (std::size_t i = 0; i < prediction.numel(); ++i) assert(std::abs(prediction.data()[i] - restored_prediction.data()[i]) < 1e-6f);

    const std::string truncated_checkpoint = "build/training-test-truncated.nckp";
    {
        std::ifstream input(checkpoint, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(input)), {});
        assert(bytes.size() > 1);
        bytes.pop_back();
        std::ofstream output(truncated_checkpoint, std::ios::binary);
        output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
    nism::Linear transactional_target(1, 1);
    const auto before_failure = transactional_target.named_parameters();
    bool truncated_failed = false;
    try {
        nism::load_checkpoint(truncated_checkpoint, transactional_target);
    } catch (const std::exception&) {
        truncated_failed = true;
    }
    assert(truncated_failed);
    const auto after_failure = transactional_target.named_parameters();
    for (std::size_t parameter = 0; parameter < before_failure.size(); ++parameter)
        assert(before_failure[parameter].tensor.data() == after_failure[parameter].tensor.data());
    std::remove(truncated_checkpoint.c_str());

    const std::string malicious_checkpoint = "build/training-test-malicious.nckp";
    {
        std::ofstream output(malicious_checkpoint, std::ios::binary);
        const std::uint32_t version = 1;
        const std::uint64_t parameter_count = 1;
        const std::uint64_t huge_string = 0xffffffffffffffffull;
        output.write("NCKP", 4);
        output.write(reinterpret_cast<const char*>(&version), sizeof(version));
        output.write(reinterpret_cast<const char*>(&parameter_count), sizeof(parameter_count));
        output.write(reinterpret_cast<const char*>(&huge_string), sizeof(huge_string));
    }
    bool malicious_failed = false;
    try {
        nism::load_checkpoint(malicious_checkpoint, transactional_target);
    } catch (const std::exception&) {
        malicious_failed = true;
    }
    assert(malicious_failed);
    std::remove(malicious_checkpoint.c_str());

    const std::string blocked_destination = "build/training-test-blocked";
    std::filesystem::create_directory(blocked_destination);
    bool save_failed = false;
    try {
        nism::save_checkpoint(blocked_destination, model);
    } catch (const std::exception&) {
        save_failed = true;
    }
    assert(save_failed);
    assert(std::filesystem::is_directory(blocked_destination));
    for (const auto& entry : std::filesystem::directory_iterator("build"))
        assert(entry.path().filename().string().find("training-test-blocked.tmp.") == std::string::npos);
    std::filesystem::remove(blocked_destination);
    std::remove(checkpoint.c_str());

    nism::Sequential network;
    network.add(std::make_shared<nism::Linear>(1, 4));
    network.add(std::make_shared<nism::Linear>(4, 1));
    assert(network.size() == 2);
    const auto named = network.named_parameters();
    assert(named.size() == 4);
    assert(named[0].name == "0.weight");
    assert(named[1].name == "0.bias");
    assert(named[2].name == "1.weight");
    assert(named[3].name == "1.bias");
    nism::AdamW network_optimizer(network.parameters(), 0.01f, 0.9f, 0.999f, 1e-8f, 0.0f);
    const float network_initial_loss = nism::mean_squared_error(network.forward(x), y).item();
    for (int step = 0; step < 500; ++step) {
        auto loss = nism::mean_squared_error(network.forward(x), y);
        loss.backward();
        network_optimizer.step();
        network_optimizer.zero_grad();
    }
    assert(nism::mean_squared_error(network.forward(x), y).item() < network_initial_loss * 0.01f);
    return 0;
}
