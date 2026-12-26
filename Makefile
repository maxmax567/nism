CXX ?= g++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Wpedantic
CPPFLAGS := -Iinclude
BUILD := build

CORE_OBJ := $(BUILD)/core.o
NIXPRT_OBJ := $(BUILD)/nixprt.o
STUDIO_OBJ := $(BUILD)/studio.o

.PHONY: all clean test

all: $(BUILD)/nism-info $(BUILD)/core-test $(BUILD)/nixprt-test $(BUILD)/nism-studio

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

$(STUDIO_OBJ): apps/nism-studio/src/studio.cpp apps/nism-studio/include/studio.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) -Iapps/nism-studio/include $(CXXFLAGS) -c $< -o $@

$(BUILD)/nism-studio: apps/nism-studio/src/main.cpp $(STUDIO_OBJ) | $(BUILD)
	$(CXX) $(CPPFLAGS) -Iapps/nism-studio/include $(CXXFLAGS) $^ -o $@

test: $(BUILD)/core-test $(BUILD)/nixprt-test $(BUILD)/nism-studio
	$(BUILD)/core-test
	$(BUILD)/nixprt-test
	$(BUILD)/nism-studio

clean:
	rm -rf $(BUILD)
