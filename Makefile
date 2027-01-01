CXX ?= g++
CXXFLAGS ?= -std=c++20 -O3 -Wall -Wextra -Wpedantic
CXXFLAGS += -pthread
NATIVE ?= 0
OPENMP ?= 1
ifeq ($(NATIVE),1)
CXXFLAGS += -march=native
endif
ifeq ($(OPENMP),1)
CXXFLAGS += -fopenmp
BUILD ?= build/openmp
else
BUILD ?= build
endif
CPPFLAGS := -Iinclude
IMGUI_DIR := third_party/imgui

CORE_OBJ := $(BUILD)/core.o
NIXPRT_OBJ := $(BUILD)/nixprt.o
TENSOR_OBJ := $(BUILD)/tensor.o
TRAINING_OBJ := $(BUILD)/training.o
LANGUAGE_MODEL_OBJ := $(BUILD)/language_model.o
DATA_OBJ := $(BUILD)/data.o
TRAINER_OBJ := $(BUILD)/trainer.o
RISCV_OBJ := $(BUILD)/riscv_backend.o
EXPERTS_OBJ := $(BUILD)/experts.o
HIERARCHICAL_MODEL_OBJ := $(BUILD)/hierarchical_model.o
EXPERT_CELL_MODEL_OBJ := $(BUILD)/expert_cell_model.o
CUDA_DISPATCHER_OBJ := $(BUILD)/cuda_dispatcher.o
CUDA_OPTIMIZER_OBJ := $(BUILD)/cuda_optimizer.o
CUDA_EXPERTS_OBJ := $(BUILD)/cuda_experts.o
CUDA_HIERARCHICAL_OBJ := $(BUILD)/cuda_hierarchical_model.o
STUDIO_OBJ := $(BUILD)/studio.o
STUDIO_UI_OBJ := $(BUILD)/imgui_frontend.o
STUDIO_EXEC_OBJ := $(BUILD)/execution.o
CUDA_ARCH ?= sm_86
CUDA_LIBS ?= -lcublas
RISCV_CXX ?= riscv64-linux-gnu-g++

.PHONY: all clean test imgui cuda cuda-test riscv

all: $(BUILD)/nism-info $(BUILD)/core-test $(BUILD)/nixprt-test $(BUILD)/training-test $(BUILD)/freeze-test $(BUILD)/language-model-test $(BUILD)/hierarchical-model-test $(BUILD)/data-test $(BUILD)/tensor-gemm-test $(BUILD)/trainer-test $(BUILD)/trainer-validation-test $(BUILD)/riscv-backend-test $(BUILD)/experts-test $(BUILD)/expert-cell-model-test $(BUILD)/train-linear $(BUILD)/train-language-model $(BUILD)/train-pseudo-expert $(BUILD)/train-autoregressive-expert $(BUILD)/train-wikipedia-cpu $(BUILD)/train-single-expert $(BUILD)/train-hierarchical $(BUILD)/nism-studio

$(BUILD):
	mkdir -p $(BUILD)

$(CORE_OBJ): src/core.cpp include/nism/core.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(NIXPRT_OBJ): src/nixprt.cpp include/nism/nixprt.hpp include/nism/core.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(TENSOR_OBJ): src/tensor.cpp include/nism/tensor.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(TRAINING_OBJ): src/training.cpp include/nism/training.hpp include/nism/tensor.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(LANGUAGE_MODEL_OBJ): src/language_model.cpp include/nism/language_model.hpp include/nism/training.hpp include/nism/tensor.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(HIERARCHICAL_MODEL_OBJ): src/hierarchical_model.cpp include/nism/hierarchical_model.hpp include/nism/experts.hpp include/nism/language_model.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(EXPERT_CELL_MODEL_OBJ): src/expert_cell_model.cpp include/nism/expert_cell_model.hpp include/nism/experts.hpp include/nism/language_model.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(CUDA_DISPATCHER_OBJ): src/cuda_dispatcher.cpp include/nism/cuda_dispatcher.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(CUDA_OPTIMIZER_OBJ): src/cuda_optimizer.cpp include/nism/cuda_optimizer.hpp include/nism/cuda_backend.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(CUDA_EXPERTS_OBJ): src/cuda_experts.cpp include/nism/cuda_experts.hpp include/nism/cuda_tensor.hpp include/nism/experts.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(CUDA_HIERARCHICAL_OBJ): src/cuda_hierarchical_model.cpp include/nism/cuda_hierarchical_model.hpp include/nism/cuda_experts.hpp include/nism/cuda_optimizer.hpp include/nism/hierarchical_model.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(DATA_OBJ): src/data.cpp include/nism/data.hpp include/nism/tensor.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(TRAINER_OBJ): src/trainer.cpp include/nism/trainer.hpp include/nism/data.hpp include/nism/language_model.hpp include/nism/training.hpp include/nism/tensor.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(RISCV_OBJ): src/riscv_backend.cpp include/nism/riscv_backend.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(EXPERTS_OBJ): src/experts.cpp include/nism/experts.hpp include/nism/training.hpp include/nism/tensor.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD)/nism-info: tools/nism-info.cpp $(CORE_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/core-test: tests/core_test.cpp $(CORE_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/nixprt-test: tests/nixprt_test.cpp $(NIXPRT_OBJ) $(CORE_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/training-test: tests/training_test.cpp $(TRAINING_OBJ) $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/freeze-test: tests/freeze_test.cpp $(TRAINING_OBJ) $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/language-model-test: tests/language_model_test.cpp $(LANGUAGE_MODEL_OBJ) $(TRAINING_OBJ) $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/hierarchical-model-test: tests/hierarchical_model_test.cpp $(HIERARCHICAL_MODEL_OBJ) $(CUDA_DISPATCHER_OBJ) $(EXPERTS_OBJ) $(LANGUAGE_MODEL_OBJ) $(TRAINING_OBJ) $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/data-test: tests/data_test.cpp $(DATA_OBJ) $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/tensor-gemm-test: tests/tensor_gemm_test.cpp $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/trainer-test: tests/trainer_test.cpp $(TRAINER_OBJ) $(DATA_OBJ) $(LANGUAGE_MODEL_OBJ) $(TRAINING_OBJ) $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/trainer-validation-test: tests/trainer_validation_test.cpp $(TRAINER_OBJ) $(DATA_OBJ) $(LANGUAGE_MODEL_OBJ) $(TRAINING_OBJ) $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/riscv-backend-test: tests/riscv_backend_test.cpp $(RISCV_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/experts-test: tests/experts_test.cpp $(EXPERTS_OBJ) $(TRAINING_OBJ) $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/expert-cell-model-test: tests/expert_cell_model_test.cpp $(EXPERT_CELL_MODEL_OBJ) $(EXPERTS_OBJ) $(LANGUAGE_MODEL_OBJ) $(TRAINING_OBJ) $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/train-linear: examples/train_linear.cpp $(TRAINING_OBJ) $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/train-language-model: examples/train_language_model.cpp $(TRAINER_OBJ) $(DATA_OBJ) $(LANGUAGE_MODEL_OBJ) $(TRAINING_OBJ) $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/train-pseudo-expert: examples/train_pseudo_expert.cpp $(EXPERTS_OBJ) $(LANGUAGE_MODEL_OBJ) $(TRAINING_OBJ) $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/train-autoregressive-expert: examples/train_autoregressive_expert.cpp $(EXPERTS_OBJ) $(DATA_OBJ) $(LANGUAGE_MODEL_OBJ) $(TRAINING_OBJ) $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/train-wikipedia-cpu: examples/train_wikipedia_cpu.cpp $(TRAINER_OBJ) $(DATA_OBJ) $(LANGUAGE_MODEL_OBJ) $(TRAINING_OBJ) $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/train-single-expert: examples/train_single_expert.cpp $(EXPERTS_OBJ) $(LANGUAGE_MODEL_OBJ) $(TRAINING_OBJ) $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/train-hierarchical: examples/train_hierarchical.cpp $(HIERARCHICAL_MODEL_OBJ) $(EXPERTS_OBJ) $(TRAINER_OBJ) $(DATA_OBJ) $(LANGUAGE_MODEL_OBJ) $(TRAINING_OBJ) $(TENSOR_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(STUDIO_OBJ): apps/nism-studio/src/studio.cpp apps/nism-studio/include/studio.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) -Iapps/nism-studio/include $(CXXFLAGS) -c $< -o $@

$(STUDIO_UI_OBJ): apps/nism-studio/src/imgui_frontend.cpp apps/nism-studio/include/imgui_frontend.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) -Iapps/nism-studio/include $(CXXFLAGS) -c $< -o $@

$(STUDIO_EXEC_OBJ): apps/nism-studio/src/execution.cpp apps/nism-studio/include/execution.hpp apps/nism-studio/include/studio.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) -Iapps/nism-studio/include $(CXXFLAGS) -c $< -o $@

$(BUILD)/nism-studio: apps/nism-studio/src/main.cpp $(STUDIO_OBJ) $(STUDIO_UI_OBJ) $(STUDIO_EXEC_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) -Iapps/nism-studio/include $(CXXFLAGS) $^ -o $@

$(BUILD)/studio-execution-test: apps/nism-studio/src/execution_test.cpp $(STUDIO_EXEC_OBJ) $(STUDIO_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) -Iapps/nism-studio/include $(CXXFLAGS) $^ -o $@

test: $(BUILD)/core-test $(BUILD)/nixprt-test $(BUILD)/training-test $(BUILD)/freeze-test $(BUILD)/language-model-test $(BUILD)/hierarchical-model-test $(BUILD)/data-test $(BUILD)/tensor-gemm-test $(BUILD)/trainer-test $(BUILD)/trainer-validation-test $(BUILD)/riscv-backend-test $(BUILD)/experts-test $(BUILD)/expert-cell-model-test $(BUILD)/nism-studio $(BUILD)/studio-execution-test
	$(BUILD)/core-test
	$(BUILD)/nixprt-test
	$(BUILD)/training-test
	$(BUILD)/freeze-test
	$(BUILD)/language-model-test
	$(BUILD)/hierarchical-model-test
	$(BUILD)/data-test
	$(BUILD)/tensor-gemm-test
	$(BUILD)/trainer-test
	$(BUILD)/trainer-validation-test
	$(BUILD)/riscv-backend-test
	$(BUILD)/experts-test
	$(BUILD)/expert-cell-model-test
	$(BUILD)/nism-studio
	$(BUILD)/studio-execution-test

cuda: | $(BUILD)
	@command -v nvcc >/dev/null || (echo "nvcc is required for the CUDA target"; exit 1)
	nvcc -std=c++17 -arch=$(CUDA_ARCH) -Iinclude -c kernels/cuda/ternary_matvec.cu -o $(BUILD)/ternary_matvec.o
	nvcc -std=c++17 -arch=$(CUDA_ARCH) -Iinclude -c kernels/cuda/batched_matmul.cu -o $(BUILD)/batched_matmul.o
	nvcc -std=c++17 -arch=$(CUDA_ARCH) -Iinclude -c kernels/cuda/batched_norm.cu -o $(BUILD)/batched_norm.o
	nvcc -std=c++17 -arch=$(CUDA_ARCH) -Iinclude -c kernels/cuda/runtime.cu -o $(BUILD)/cuda_runtime.o
	nvcc -std=c++17 -arch=$(CUDA_ARCH) -Iinclude -c kernels/cuda/tensor.cu -o $(BUILD)/cuda_tensor.o
	nvcc -std=c++17 -arch=$(CUDA_ARCH) -Iinclude -c kernels/cuda/language_model.cu -o $(BUILD)/cuda_language_model.o
	nvcc -std=c++17 -arch=$(CUDA_ARCH) -Iinclude -c kernels/cuda/adamw.cu -o $(BUILD)/adamw.o

cuda-test: cuda $(LANGUAGE_MODEL_OBJ) $(HIERARCHICAL_MODEL_OBJ) $(TRAINING_OBJ) $(TENSOR_OBJ) $(CUDA_OPTIMIZER_OBJ) $(CUDA_EXPERTS_OBJ) $(CUDA_HIERARCHICAL_OBJ) $(EXPERTS_OBJ) | $(BUILD)
	nvcc -std=c++17 -arch=$(CUDA_ARCH) -Iinclude tests/cuda_forward_test.cpp \
		$(BUILD)/ternary_matvec.o $(BUILD)/batched_matmul.o $(BUILD)/batched_norm.o \
		$(BUILD)/cuda_runtime.o $(BUILD)/cuda_tensor.o $(BUILD)/cuda_language_model.o \
		$(BUILD)/adamw.o $(CUDA_OPTIMIZER_OBJ) \
		$(LANGUAGE_MODEL_OBJ) $(TRAINING_OBJ) $(TENSOR_OBJ) $(CUDA_LIBS) -o $(BUILD)/cuda-forward-test
		$(BUILD)/cuda-forward-test
	nvcc -std=c++17 -arch=$(CUDA_ARCH) -Iinclude tests/cuda_backward_test.cpp \
		$(BUILD)/batched_matmul.o $(BUILD)/batched_norm.o $(BUILD)/cuda_runtime.o $(BUILD)/cuda_tensor.o \
		$(BUILD)/adamw.o $(CUDA_OPTIMIZER_OBJ) $(TENSOR_OBJ) $(CUDA_LIBS) -o $(BUILD)/cuda-backward-test
	$(BUILD)/cuda-backward-test
	nvcc -std=c++17 -arch=$(CUDA_ARCH) -Iinclude tests/cuda_expert_test.cpp \
		$(BUILD)/batched_matmul.o $(BUILD)/batched_norm.o $(BUILD)/cuda_runtime.o \
		$(BUILD)/cuda_tensor.o $(BUILD)/adamw.o $(CUDA_OPTIMIZER_OBJ) \
		$(CUDA_EXPERTS_OBJ) $(CUDA_HIERARCHICAL_OBJ) \
		$(EXPERTS_OBJ) $(LANGUAGE_MODEL_OBJ) \
		$(HIERARCHICAL_MODEL_OBJ) \
		$(TRAINING_OBJ) $(TENSOR_OBJ) $(CUDA_LIBS) \
		-o $(BUILD)/cuda-expert-test
	$(BUILD)/cuda-expert-test

riscv: | $(BUILD)
	@command -v $(RISCV_CXX) >/dev/null || (echo "$(RISCV_CXX) is required for the RISC-V target; install a RISC-V GNU cross toolchain"; exit 1)
	$(RISCV_CXX) -std=c++20 -O2 -Wall -Wextra -Wpedantic -Iinclude -c src/core.cpp -o $(BUILD)/riscv_core.o
	$(RISCV_CXX) -std=c++20 -O2 -Wall -Wextra -Wpedantic -Iinclude -c src/riscv_backend.cpp -o $(BUILD)/riscv_backend.o

imgui: | $(BUILD)
	@test -f $(IMGUI_DIR)/imgui.h || (echo "Dear ImGui submodule is missing; run git submodule update --init"; exit 1)
	mkdir -p $(BUILD)/imgui
	$(CXX) $(CPPFLAGS) -I$(IMGUI_DIR) -I$(IMGUI_DIR)/misc/cpp $(CXXFLAGS) -DNISM_ENABLE_IMGUI -c $(IMGUI_DIR)/imgui.cpp -o $(BUILD)/imgui/imgui.o
	$(CXX) $(CPPFLAGS) -I$(IMGUI_DIR) -I$(IMGUI_DIR)/misc/cpp $(CXXFLAGS) -DNISM_ENABLE_IMGUI -c $(IMGUI_DIR)/imgui_draw.cpp -o $(BUILD)/imgui/imgui_draw.o
	$(CXX) $(CPPFLAGS) -I$(IMGUI_DIR) -I$(IMGUI_DIR)/misc/cpp $(CXXFLAGS) -DNISM_ENABLE_IMGUI -c $(IMGUI_DIR)/imgui_tables.cpp -o $(BUILD)/imgui/imgui_tables.o
	$(CXX) $(CPPFLAGS) -I$(IMGUI_DIR) -I$(IMGUI_DIR)/misc/cpp $(CXXFLAGS) -DNISM_ENABLE_IMGUI -c $(IMGUI_DIR)/imgui_widgets.cpp -o $(BUILD)/imgui/imgui_widgets.o
	$(CXX) $(CPPFLAGS) -I$(IMGUI_DIR) -I$(IMGUI_DIR)/misc/cpp $(CXXFLAGS) -DNISM_ENABLE_IMGUI -c $(IMGUI_DIR)/misc/cpp/imgui_stdlib.cpp -o $(BUILD)/imgui/imgui_stdlib.o
	$(CXX) $(CPPFLAGS) -Iapps/nism-studio/include -I$(IMGUI_DIR) -I$(IMGUI_DIR)/misc/cpp $(CXXFLAGS) -DNISM_ENABLE_IMGUI -c apps/nism-studio/src/imgui_frontend.cpp -o $(BUILD)/imgui/nism_imgui_frontend.o

clean:
	rm -rf $(BUILD)
