CXX ?= g++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Wpedantic
CPPFLAGS := -Iinclude
BUILD := build

CORE_OBJ := $(BUILD)/core.o
NIXPRT_OBJ := $(BUILD)/nixprt.o

.PHONY: all clean test

all: $(BUILD)/nism-info $(BUILD)/core-test $(BUILD)/nixprt-test

$(BUILD):
	mkdir -p $(BUILD)

$(CORE_OBJ): src/core.cpp include/nism/core.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(NIXPRT_OBJ): src/nixprt.cpp include/nism/nixprt.hpp include/nism/core.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD)/nism-info: tools/nism-info.cpp $(CORE_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/core-test: tests/core_test.cpp $(CORE_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD)/nixprt-test: tests/nixprt_test.cpp $(NIXPRT_OBJ) $(CORE_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

test: $(BUILD)/core-test $(BUILD)/nixprt-test
	$(BUILD)/core-test
	$(BUILD)/nixprt-test

clean:
	rm -rf $(BUILD)
