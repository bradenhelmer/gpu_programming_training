# GPU Programming Pillars Build System
# Simple Makefile for CUDA learning projects

# Compiler and flags
NVCC := nvcc
COMPUTE_CAP ?= 89

# Compiler flags optimized for learning and debugging
NVCC_FLAGS := -arch=sm_$(COMPUTE_CAP) \
              -g -G \
              --std=c++17 \
              -O2

# Directories
BUILD_DIR := build

# Output binaries (one per pillar)
TARGETS := $(BUILD_DIR)/pillar1

# Default target
.PHONY: all
all: $(BUILD_DIR) $(TARGETS)

# Create build directory
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Pillar 1 executable
$(BUILD_DIR)/pillar1: pillar1/pillar1.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

# Clean build artifacts
.PHONY: clean
clean:
	rm -rf $(BUILD_DIR)

# Run a specific pillar (example: make run-pillar1)
.PHONY: run-pillar1
run-pillar1: $(BUILD_DIR)/pillar1
	@echo "=== Running Pillar 1 ==="
	./$(BUILD_DIR)/pillar1

# Help target
.PHONY: help
help:
	@echo "GPU Programming Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  all          - Build all pillars (default)"
	@echo "  clean        - Remove build directory"
	@echo "  run-pillar1  - Build and run pillar 1"
	@echo ""
	@echo "Options:"
	@echo "  COMPUTE_CAP  - Set GPU compute capability (default: 80)"
	@echo "                 Examples: 75 (Turing), 80 (Ampere), 86 (RTX 30xx), 89 (RTX 40xx)"
	@echo ""
	@echo "Examples:"
	@echo "  make                    # Build all with default sm_80"
	@echo "  make COMPUTE_CAP=86     # Build for RTX 3090"
	@echo "  make run-pillar1        # Build and run pillar 1"
