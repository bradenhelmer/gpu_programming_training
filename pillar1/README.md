
# Pillar 1: Execution Model, Synchronization, & Communication

## Part 1: The Hardware Execution Hierarchy

Before examining each level, you need to internalize the **physical reality** of GPU execution. This isn't software abstraction—it's silicon.

### The Execution Unit Stack

```
┌─────────────────────────────────────────────────────────────────────┐
│                              DEVICE                                 │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │                           GRID                                 | │
│  │   (Logical grouping of all thread blocks for one kernel)       │ │
│  │  ┌──────────────────────┐  ┌──────────────────────┐            │ │
│  │  │   THREAD BLOCK 0     │  │   THREAD BLOCK 1     │  ...       │ │
│  │  │  ┌────────────────┐  │  │  ┌────────────────┐  │            │ │
│  │  │  │  WARP 0 (32)   │  │  │  │  WARP 0 (32)   │  │            │ │
│  │  │  │  WARP 1 (32)   │  │  │  │  WARP 1 (32)   │  │            │ │
│  │  │  │     ...        │  │  │  │     ...        │  │            │ │
│  │  │  └────────────────┘  │  │  └────────────────┘  │            │ │
│  │  │   Shared Memory      │  │   Shared Memory      │            │ │
│  │  └──────────────────────┘  └──────────────────────┘            │ │
│  └────────────────────────────────────────────────────────────────┘ │
│                         Global Memory (HBM)                         │
└─────────────────────────────────────────────────────────────────────┘
```

### Critical Mapping: Software → Hardware

| Software Concept | Hardware Reality | Key Constraint |
|------------------|------------------|----------------|
| **Thread** | CUDA core lane (1 of 32 in warp) | Cannot execute independently |
| **Warp** (32 threads) | Single SIMT execution unit | Lockstep execution; divergence serializes |
| **Thread Block** | Scheduled to ONE SM, never migrates | Limited by SM resources (regs, smem, warps) |
| **Grid** | Distributed across ALL SMs | Blocks execute in undefined order |
| **Kernel** | Single program for entire grid | Blocks cannot synchronize (without tricks) |

### The Scheduling Reality

This is where CPU intuition fails completely:

**CPU**: The OS scheduler time-slices threads. Context switches are expensive (~10μs) but threads are truly independent.

**GPU**: The warp scheduler on each SM switches between **resident warps** every cycle at near-zero cost. When warp A stalls on a 400-cycle memory access, warps B, C, D, ... execute immediately. Latency is *hidden*, not *reduced*.

```
Time →
Warp 0:  [EXEC][EXEC][STALL............memory...........][EXEC][EXEC]
Warp 1:       [EXEC][EXEC][STALL.......memory......][EXEC][EXEC]
Warp 2:            [EXEC][EXEC][EXEC][STALL...memory...][EXEC]
Warp 3:                 [EXEC][EXEC][EXEC][EXEC][STALL...memory...]
         ↑
         Scheduler interleaves warps → hardware never idle
```

**The consequence**: Your kernel design must provide *enough warps* to keep the hardware saturated. This is the occupancy vs. ILP trade-off.

---

## Part 2: Warp-Level Execution (The Fundamental Unit)

### 2.1 SIMT: Single Instruction, Multiple Thread

A warp is **NOT** 32 independent threads that happen to run together. It is a **single instruction stream** applied to 32 data elements simultaneously. The Program Counter (PC) is shared across all 32 lanes.

```
     ┌─────────────────────────────────────────┐
     │         Warp Instruction Unit           │
     │   ┌─────────────────────────────────┐   │
     │   │      Program Counter (PC)       │   │  ← ONE PC for all 32 lanes
     │   └─────────────────────────────────┘   │
     │                    │                    │
     │   ┌────┬────┬────┬─┴──┬────┬────┬────┐  │
     │   │ L0 │ L1 │ L2 │... │L30 │L31 │    │  │  ← 32 Lanes
     │   │R0-R│R0-R│R0-R│    │R0-R│R0-R│    │  │  ← Each lane: own registers
     │   └────┴────┴────┴────┴────┴────┴────┘  │
     └─────────────────────────────────────────┘
```

### 2.2 Divergence: The Performance Cliff

When threads in a warp take different branches, the hardware must serialize:

```cpp
// DIVERGENT: 2-way serialization
if (threadIdx.x < 16) {
    path_A();  // Lanes 0-15 execute, lanes 16-31 are MASKED (predicated off)
} else {
    path_B();  // Lanes 16-31 execute, lanes 0-15 are MASKED
}
// Total cycles: cycles(path_A) + cycles(path_B)
```

**The mask register**: Each lane has a predicate bit. When masked, the lane's instruction completes but its results are discarded. The lane still consumes execution slots.

**GPU-Mindset Translation**:

| CPU Approach | GPU Approach |
|--------------|--------------|
| Branch prediction makes conditionals "free" | All paths execute; divergence multiplies cost |
| Optimize for the common case | Restructure to eliminate divergence entirely |
| Short-circuit evaluation (`&&`, `\|\|`) | Use branchless arithmetic or warp-vote early exit |

### 2.3 Warp Shuffle: The Register-to-Register Network

The shuffle instructions expose hardware that allows lanes to read each other's registers **without memory access**.

**Architectural Reality**: Inside each warp, there's a crossbar network connecting all 32 lanes' register files. Shuffles use this network directly.

```
Lane 0  Lane 1  Lane 2  Lane 3  ...  Lane 31
  R4      R4      R4      R4           R4
   │       │       │       │            │
   └───────┴───────┴───────┴────────────┘
                   │
          ┌────────┴────────┐
          │  Shuffle Network │
          └────────┬────────┘
                   │
   ┌───────┬───────┬───────┬────────────┐
   │       │       │       │            │
  R5      R5      R5      R5           R5
Lane 0  Lane 1  Lane 2  Lane 3  ...  Lane 31
```

**The Four Shuffle Variants**:

```cpp
// All require a mask indicating which lanes participate
unsigned mask = 0xFFFFFFFF;  // All 32 lanes

// 1. DIRECT INDEX: Lane reads from any specific lane
float val = __shfl_sync(mask, src_val, src_lane);
// Lane i gets: src_val from lane src_lane (same src_lane for all!)

// 2. RELATIVE DOWN: Lane reads from lane (self + delta)
float val = __shfl_down_sync(mask, src_val, delta);
// Lane i gets: src_val from lane (i + delta)
// Lane 31 reading delta=1 wraps or returns own value (architecture-dependent)

// 3. RELATIVE UP: Lane reads from lane (self - delta)
float val = __shfl_up_sync(mask, src_val, delta);
// Lane i gets: src_val from lane (i - delta)
// Lane 0 reading delta=1 wraps or returns own value

// 4. XOR: Lane reads from lane (self XOR delta)
float val = __shfl_xor_sync(mask, src_val, lane_mask);
// Lane i gets: src_val from lane (i ^ lane_mask)
// CRITICAL for butterfly patterns (FFT, reductions)
```

### 2.4 Implementation Scaffold: Warp-Level Inclusive Scan

An inclusive scan computes prefix sums: `[a, b, c, d] → [a, a+b, a+b+c, a+b+c+d]`

**Conceptual Algorithm** (Hillis-Steele):
```
Step 0 (offset=1):  Lane i adds value from lane i-1
Step 1 (offset=2):  Lane i adds value from lane i-2
Step 2 (offset=4):  Lane i adds value from lane i-4
Step 3 (offset=8):  Lane i adds value from lane i-8
Step 4 (offset=16): Lane i adds value from lane i-16
```

**Skeleton for your implementation**:

```cpp
__device__ __forceinline__
float warp_inclusive_scan(float val) {
    const unsigned FULL_MASK = 0xFFFFFFFF;
    
    // TODO: Implement 5 steps
    // For each offset in {1, 2, 4, 8, 16}:
    //   1. Use __shfl_up_sync to get value from (lane - offset)
    //   2. If lane >= offset, add the received value to val
    //   3. Result accumulates the running prefix sum
    
    // HINT: __shfl_up_sync returns the lane's own value if delta > lane_id
    // You need to handle this: only add if lane_id >= offset
    
    return val;
}
```

**Your task**: Implement this function. Test with input where lane `i` holds value `i+1`, expecting output lane `i` to hold `(i+1)(i+2)/2`.

### 2.5 Vote Functions: Collective Predicates

Vote functions evaluate a predicate across all warp lanes and return a collective result:

```cpp
unsigned mask = 0xFFFFFFFF;
bool my_predicate = (data[idx] > threshold);

// BALLOT: Bitmask of which lanes have true predicate
unsigned vote = __ballot_sync(mask, my_predicate);
// Bit i of 'vote' is set if lane i's predicate is true

// POPULATION COUNT: How many lanes voted true?
int count = __popc(vote);

// FIND FIRST SET: Which is the first lane with true predicate?
int first_lane = __ffs(vote) - 1;  // __ffs is 1-indexed, returns 0 if none

// ALL: Do ALL lanes have true predicate?
bool all_true = __all_sync(mask, my_predicate);

// ANY: Does ANY lane have true predicate?
bool any_true = __any_sync(mask, my_predicate);
```

**Use Case: Warp-Level Early Exit**

```cpp
__device__ void process_warp(float* data, int base_idx, float threshold) {
    int idx = base_idx + (threadIdx.x % 32);
    float val = data[idx];
    
    // If NO lane has work, entire warp exits together (no divergence)
    if (__all_sync(0xFFFFFFFF, val <= threshold)) {
        return;
    }
    
    // At least one lane has work—all lanes continue
    // ... expensive computation ...
}
```

**Use Case: Warp-Level Compaction (Stream Compaction)**

```cpp
// Problem: Select elements matching predicate, pack them contiguously
__device__ int warp_compact(float val, bool predicate, float* output, int* output_count) {
    unsigned mask = 0xFFFFFFFF;
    unsigned vote = __ballot_sync(mask, predicate);
    
    // Count how many lanes BEFORE me have true predicate (exclusive scan on bits)
    int lane = threadIdx.x % 32;
    unsigned mask_below = (1u << lane) - 1;  // Bits set for lanes < me
    int my_offset = __popc(vote & mask_below);
    
    if (predicate) {
        output[*output_count + my_offset] = val;
    }
    
    // Lane 0 updates count (all lanes computed same vote)
    if (lane == 0) {
        *output_count += __popc(vote);
    }
    
    return __popc(vote);  // Return number of elements written
}
```

### ⚠️ Pitfall: The `__activemask()` Trap

```cpp
// DANGEROUS assumption: "I'll just use activemask to get current participants"
unsigned active = __activemask();
float val = __shfl_down_sync(active, data, 1);

// PROBLEM: __activemask() is a SNAPSHOT of currently executing lanes
// It can change due to compiler optimizations or instruction reordering!

// The CUDA Programming Guide explicitly warns:
// "The result of __activemask() is not guaranteed to be stable"

// CORRECT: Track participation explicitly via your algorithm's logic
// Or use Cooperative Groups (discussed later)
```

---

## Part 3: Block-Level Execution (The Cooperative Unit)

### 3.1 The Block as a Scheduling Unit

A thread block is the unit of **SM assignment**. Once a block starts executing on an SM, it runs to completion there—it never migrates. This has profound implications:

1. **All warps in a block share the SM's resources** (shared memory, L1 cache, register file)
2. **All warps in a block can synchronize** via `__syncthreads()`
3. **The block's lifetime determines resource occupation** on that SM

```
SM 0                              SM 1
┌────────────────────────┐       ┌────────────────────────┐
│  Block 0 (Warps 0-7)   │       │  Block 2 (Warps 0-7)   │
│  Block 1 (Warps 0-7)   │       │  Block 3 (Warps 0-7)   │
│  ────────────────────  │       │  ────────────────────  │
│   Shared Memory 96KB   │       │   Shared Memory 96KB   │
│   Register File        │       │   Register File        │
└────────────────────────┘       └────────────────────────┘

Blocks 4, 5, 6, ... wait in queue until resources free
```

### 3.2 Block Dimensions and Warp Formation

Threads in a block are linearized into warps:

```cpp
dim3 blockDim(8, 4, 2);  // 8 × 4 × 2 = 64 threads = 2 warps

// Linearization formula:
int linear_tid = threadIdx.x 
               + threadIdx.y * blockDim.x 
               + threadIdx.z * blockDim.x * blockDim.y;

// Warp assignment:
int warp_id = linear_tid / 32;
int lane_id = linear_tid % 32;
```

**Critical insight for 2D/3D blocks**: Threads with adjacent `threadIdx.x` values are in the same warp. This affects coalescing and divergence patterns.

```
blockDim = (8, 4, 1) → 32 threads → 1 warp
threadIdx: (0,0) (1,0) (2,0) (3,0) (4,0) (5,0) (6,0) (7,0)
           (0,1) (1,1) (2,1) (3,1) (4,1) (5,1) (6,1) (7,1)
           (0,2) (1,2) (2,2) (3,2) (4,2) (5,2) (6,2) (7,2)
           (0,3) (1,3) (2,3) (3,3) (4,3) (5,3) (6,3) (7,3)
                          All 32 in ONE warp

blockDim = (4, 8, 1) → 32 threads → 1 warp
threadIdx: (0,0) (1,0) (2,0) (3,0) (0,1) (1,1) (2,1) (3,1)
           (0,2) (1,2) (2,2) (3,2) (0,3) (1,3) (2,3) (3,3)
           (0,4) (1,4) (2,4) (3,4) (0,5) (1,5) (2,5) (3,5)
           (0,6) (1,6) (2,6) (3,6) (0,7) (1,7) (2,7) (3,7)
                          Still ONE warp, different layout
```

### 3.3 Shared Memory: The Block's Private Scratchpad

Shared memory is **on-chip SRAM** (~100× faster than global memory) visible to all threads in a block.

**Architectural Reality (Ampere)**:
- 192 KB L1/Shared memory pool per SM
- Configurable split: e.g., 128 KB shared + 64 KB L1, or 164 KB shared + 28 KB L1
- Organized into 32 banks, 4 bytes per bank
- Access latency: ~20-30 cycles (vs. ~400 cycles for global memory)

```cpp
// Static allocation (size known at compile time)
__shared__ float tile[32][32];

// Dynamic allocation (size specified at launch)
extern __shared__ float dynamic_smem[];

// Launch with dynamic shared memory:
kernel<<<grid, block, dynamic_smem_bytes>>>(args);
```

### 3.4 Bank Conflicts: The Silent Killer

Shared memory banks are accessed **in parallel**—but only if each lane accesses a different bank.

```
Address to Bank Mapping:
Address:  0    4    8   12   16   20   24   28  ...  124  128  132  ...
Bank:     0    1    2    3    4    5    6    7  ...   31    0    1  ...

Formula: bank_id = (address / 4) % 32
```

**No conflict**: 32 threads access 32 different banks → 1 cycle
**N-way conflict**: N threads access same bank (different addresses) → N cycles (serialized)
**Broadcast**: N threads access **same address** → 1 cycle (free broadcast)

```cpp
// TERRIBLE: 32-way bank conflict (all threads hit bank 0)
__shared__ float col[32][32];  // col[0][0], col[1][0], col[2][0], ... all bank 0
float val = col[threadIdx.x][0];  // Every thread reads column 0

// NO CONFLICT: Sequential access to consecutive banks
__shared__ float row[32][32];
float val = row[0][threadIdx.x];  // Thread i reads bank i

// BROADCAST (free): All threads read same address
__shared__ float scalar;
float val = scalar;  // All threads read same address → broadcast
```

**The Padding Solution**:

```cpp
// PROBLEM: Column access causes 32-way conflict
__shared__ float tile[32][32];
// tile[0][0] → bank 0, tile[1][0] → bank 0, tile[2][0] → bank 0, ...

// SOLUTION: Pad each row to shift bank alignment
__shared__ float tile[32][32 + 1];  // 33 floats per row
// tile[0][0] → bank 0
// tile[1][0] → bank 1 (offset by 33*4 = 132 bytes = 132/4 % 32 = 1)
// tile[2][0] → bank 2
// ...
// Now column access hits different banks!
```

### 3.5 Block-Level Synchronization: `__syncthreads()`

`__syncthreads()` is both a **barrier** and a **memory fence**:

1. **Barrier**: All threads in the block must reach the call before any can proceed
2. **Fence**: All writes to shared/global memory by threads in the block are visible to all threads after the barrier

```cpp
__shared__ float smem[256];

// Phase 1: All threads write to shared memory
smem[threadIdx.x] = compute_value(threadIdx.x);

__syncthreads();  // BARRIER + FENCE

// Phase 2: All threads can read any element written in Phase 1
float neighbor = smem[(threadIdx.x + 1) % 256];  // Safe!
```

**Physical Cost**: ~20-40 cycles. This seems cheap, but in a tight loop it adds up:

```cpp
// INEFFICIENT: Sync inside loop
for (int i = 0; i < 1000; i++) {
    smem[threadIdx.x] = step(smem[threadIdx.x]);
    __syncthreads();  // 1000 × 30 cycles = 30,000 cycles of pure overhead!
}

// BETTER: Batch operations to reduce sync frequency
for (int i = 0; i < 1000; i += 4) {
    smem[threadIdx.x] = step4(smem[threadIdx.x]);  // 4 steps in one
    __syncthreads();  // 250 syncs instead of 1000
}
```

### 3.6 Cooperative Groups: Modern Block-Level Primitives

Cooperative Groups (CUDA 9+) provide a more flexible and safer abstraction for synchronization:

```cpp
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void kernel() {
    // Get handle to the thread block
    cg::thread_block block = cg::this_thread_block();
    
    // Synchronize the block
    block.sync();  // Equivalent to __syncthreads()
    
    // Query block properties
    int tid = block.thread_rank();      // Linear thread index
    int size = block.size();            // Total threads in block
    
    // PARTITION into tiles (sub-groups)
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    // Now 'warp' represents exactly one warp
    
    // Warp-level operations via cooperative groups (safer than raw intrinsics)
    float val = warp.shfl_down(my_val, 1);  // Automatic mask handling!
    bool all_done = warp.all(is_done);
    
    // Partition into smaller tiles
    cg::thread_block_tile<8> tile8 = cg::tiled_partition<8>(warp);
    // 8-thread group with its own sync and shuffle operations
}
```

**Key advantage**: Cooperative groups handle warp masks automatically, avoiding the `__activemask()` pitfall.

### 3.7 Implementation Scaffold: Block-Level Reduction

**Problem**: Reduce 1024 values (one per thread) to a single sum.

**Algorithm**:
1. Each warp reduces its 32 values to 1 using warp shuffles
2. Write warp results to shared memory (32 warps → 32 values)
3. One warp reduces those 32 values to the final result

**Skeleton**:

```cpp
__global__ void block_reduce_sum(float* input, float* output, int n) {
    __shared__ float warp_results[32];  // Max 32 warps per block
    
    int tid = threadIdx.x;
    int global_idx = blockIdx.x * blockDim.x + tid;
    
    // Step 1: Load (with bounds check)
    float val = (global_idx < n) ? input[global_idx] : 0.0f;
    
    // Step 2: Warp-level reduction (YOU IMPLEMENT)
    // Use your warp_reduce_sum function from earlier
    // Result: lane 0 of each warp holds warp sum
    
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    
    // TODO: Reduce 'val' within warp using shuffles
    // val = warp_reduce_sum(val);
    
    // Step 3: Lane 0 of each warp writes to shared memory
    if (lane_id == 0) {
        warp_results[warp_id] = val;
    }
    
    __syncthreads();  // Ensure all warp results are written
    
    // Step 4: First warp reduces the warp results
    int num_warps = blockDim.x / 32;
    if (warp_id == 0) {
        // Load warp result (or 0 if lane >= num_warps)
        val = (lane_id < num_warps) ? warp_results[lane_id] : 0.0f;
        
        // TODO: Final warp reduction
        // val = warp_reduce_sum(val);
        
        // Lane 0 writes final result
        if (lane_id == 0) {
            output[blockIdx.x] = val;
        }
    }
}
```

---

## Part 4: Grid-Level Execution (The Distributed Unit)

### 4.1 The Grid as Independent Work Distribution

Blocks in a grid execute with **no defined order** and **no synchronization capability** (by default).

```cpp
kernel<<<1000, 256>>>();

// The 1000 blocks might execute:
// - In any order
// - With any number running concurrently
// - On any SM
// - At any time (limited by SM availability)
```

**This is fundamental to scalability**: If your kernel has 1000 blocks and the GPU has 100 SMs, ~10 blocks run per SM concurrently. If you move to a GPU with 200 SMs, ~5 blocks per SM—same code scales automatically.

### 4.2 Grid Dimensions and Block Indexing

```cpp
dim3 gridDim(16, 8, 4);   // 16 × 8 × 4 = 512 blocks
dim3 blockDim(128, 1, 1); // 128 threads per block

// Inside kernel:
int block_id = blockIdx.x 
             + blockIdx.y * gridDim.x 
             + blockIdx.z * gridDim.x * gridDim.y;

// Global thread index (1D data):
int global_tid = block_id * blockDim.x + threadIdx.x;

// For 2D data (images, matrices):
int global_x = blockIdx.x * blockDim.x + threadIdx.x;
int global_y = blockIdx.y * blockDim.y + threadIdx.y;
```

### 4.3 Grid-Stride Loops: Handling Variable-Size Input

A grid has a fixed number of threads, but your data can be any size. The grid-stride loop pattern handles this:

```cpp
__global__ void vector_add(float* a, float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;  // Total threads in grid
    
    // Each thread handles multiple elements, strided by total thread count
    for (int i = idx; i < n; i += stride) {
        c[i] = a[i] + b[i];
    }
}

// Launch with fixed grid size, regardless of n
int threads = 256;
int blocks = min(65535, (n + threads - 1) / threads);  // Limit blocks
vector_add<<<blocks, threads>>>(a, b, c, n);
```

**Why not just launch enough blocks for the data?**

1. **Kernel launch overhead**: More blocks = more scheduling overhead
2. **Occupancy saturation**: Beyond a point, more blocks don't help
3. **Consistency**: Same kernel handles any data size

### 4.4 Inter-Block Communication: The Hard Problem

Blocks cannot synchronize with each other within a single kernel (with one exception). This is intentional—it enables scalability.

**The Tempting Anti-Pattern (DOES NOT WORK)**:

```cpp
__device__ int counter = 0;

__global__ void broken_reduction(float* data, float* result) {
    // Each block computes partial sum
    __shared__ float block_sum;
    // ... block-level reduction to block_sum ...
    
    // BROKEN: Try to coordinate across blocks
    if (threadIdx.x == 0) {
        atomicAdd(result, block_sum);
        atomicAdd(&counter, 1);
        
        // Wait for all blocks to finish? THIS DEADLOCKS!
        while (counter < gridDim.x);  // Other blocks may not even be scheduled!
    }
}
```

**Why this deadlocks**: If you launch 1000 blocks but only 80 can fit on the GPU, blocks 0-79 run and wait for blocks 80-999, which can never start because 0-79 are hogging the SMs.

### 4.5 Safe Inter-Block Communication Patterns

**Pattern 1: Two-Kernel Approach**

```cpp
// Kernel 1: Each block writes partial result
__global__ void reduce_phase1(float* data, float* partials, int n) {
    // Block-level reduction
    // partials[blockIdx.x] = block_sum;
}

// Kernel 2: Single block reduces partials
__global__ void reduce_phase2(float* partials, float* result, int num_partials) {
    // Reduce 'num_partials' values to one
}

// Host code:
int num_blocks = (n + 255) / 256;
reduce_phase1<<<num_blocks, 256>>>(data, partials, n);
reduce_phase2<<<1, 256>>>(partials, result, num_blocks);
```

**Pattern 2: Atomic Reduction (Simple but Contentious)**

```cpp
__global__ void atomic_reduce(float* data, float* result, int n) {
    __shared__ float block_sum;
    
    // ... block-level reduction to block_sum ...
    
    if (threadIdx.x == 0) {
        atomicAdd(result, block_sum);  // One atomic per block
    }
}
```

**Pattern 3: Cooperative Launch (Device-Wide Sync)**

CUDA 9+ supports launching a grid where **all blocks are guaranteed to run concurrently**, enabling safe device-wide synchronization:

```cpp
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void cooperative_reduce(float* data, float* result, int n) {
    cg::grid_group grid = cg::this_grid();
    
    // Phase 1: Each block computes partial sum in shared memory
    // ...
    
    grid.sync();  // DEVICE-WIDE BARRIER
    
    // Phase 2: Block 0 aggregates all partial sums
    if (blockIdx.x == 0) {
        // ...
    }
}

// Launch requires special API:
void* args[] = { &data, &result, &n };
cudaLaunchCooperativeKernel((void*)cooperative_reduce, grid, block, args);
```

**Constraint**: Grid must fit entirely on the GPU (all blocks run simultaneously).

### 4.6 Thread Block Clusters (Hopper Architecture)

Hopper introduces **clusters**—groups of blocks that can access each other's shared memory:

```cpp
// Define cluster size at compile time
__cluster_dims__(2, 2, 1)  // 2×2×1 = 4 blocks per cluster
__global__ void cluster_kernel() {
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    
    __shared__ float my_smem[256];
    
    // Access shared memory of another block in my cluster
    unsigned neighbor_rank = (cluster.block_rank() + 1) % cluster.num_blocks();
    float* neighbor_smem = cluster.map_shared_rank(my_smem, neighbor_rank);
    
    // Sync within cluster
    cluster.sync();
    
    // Now I can read neighbor_smem!
    float val = neighbor_smem[threadIdx.x];
}
```

**Use cases**: Larger effective shared memory, halo exchange for stencils without global memory round-trips.

---

## Part 5: Synchronization and Memory Ordering Deep Dive

### 5.1 The Memory Hierarchy and Visibility

```
Thread Registers (per thread, ~256 per thread typical)
        │ Writes visible only to same thread
        ▼
    Shared Memory (per block, ~100 KB)
        │ Writes visible to same block after __syncthreads()
        ▼
    L1 Cache (per SM, ~128 KB, volatile)
        │ Coherent within SM, NOT across SMs
        ▼
    L2 Cache (device-wide, ~40 MB on Ampere)
        │ Coherent across device (eventually)
        ▼
    Global Memory (HBM, ~40-80 GB)
        │ Coherent across device (eventually)
        ▼
    System Memory (CPU RAM, via PCIe)
        │ Requires __threadfence_system() for visibility
```

### 5.2 Memory Fences: Ordering, Not Synchronization

**Critical distinction**:
- **Barrier** (`__syncthreads()`): All threads wait + memory visibility
- **Fence** (`__threadfence()`): Memory ordering, threads keep running

```cpp
// Fences ensure ORDER of memory operations, not TIMING

// Thread A (producer):
data = 42;
__threadfence();  // Ensure data is visible before flag
flag = 1;

// Thread B (consumer):
while (flag == 0);  // Spin-wait
__threadfence();     // Ensure flag read before data read
int x = data;        // Now guaranteed to read 42

// WITHOUT fences, the hardware/compiler could reorder:
// Thread A might: flag = 1; data = 42;  (reordered!)
// Thread B might: int x = data; while (flag == 0);  (reordered!)
```

### 5.3 The `volatile` Keyword: Preventing Caching

The GPU caches global memory reads in registers. Without `volatile`, repeated reads may not see updates:

```cpp
__device__ int flag = 0;

// BROKEN: Compiler may cache 'flag' in register
__global__ void consumer() {
    while (flag == 0);  // Compiler might read 'flag' once, spin forever
}

// FIXED: volatile forces re-read from memory
__device__ volatile int flag_v = 0;

__global__ void consumer_v() {
    while (flag_v == 0);  // Reads from memory each iteration
}

// ALTERNATIVE: Use atomics (also prevent caching)
__global__ void consumer_atomic() {
    while (atomicAdd(&flag, 0) == 0);  // Atomic read
}
```

### 5.4 Atomic Operations: Linearization Points

Atomics provide both ordering and atomicity:

```cpp
// Atomic operations are SERIALIZED at the memory location
atomicAdd(&counter, 1);    // Read-modify-write, atomic
atomicCAS(&lock, 0, 1);    // Compare-and-swap
atomicExch(&flag, 1);      // Unconditional exchange
atomicMin(&min_val, val);  // Atomic minimum
atomicMax(&max_val, val);  // Atomic maximum
```

**Performance reality**: Atomics to the same address serialize across the entire device. High contention = performance cliff.

```cpp
// TERRIBLE: All threads compete for one counter
atomicAdd(&global_counter, 1);  // Serializes millions of threads!

// BETTER: Per-warp counting, then atomic
int lane = threadIdx.x % 32;
int warp_count = __popc(__ballot_sync(0xFFFFFFFF, predicate));
if (lane == 0) {
    atomicAdd(&global_counter, warp_count);  // 32× fewer atomics
}

// EVEN BETTER: Per-block counting
__shared__ int block_count;
if (threadIdx.x == 0) block_count = 0;
__syncthreads();

atomicAdd(&block_count, my_count);  // Shared memory atomic (faster)
__syncthreads();

if (threadIdx.x == 0) {
    atomicAdd(&global_counter, block_count);  // One global atomic per block
}
```

### 5.5 Memory Fence Levels

| Fence | Scope | Use Case |
|-------|-------|----------|
| `__threadfence_block()` | Block | Ensure visibility to same block |
| `__threadfence()` | Device | Ensure visibility to all blocks |
| `__threadfence_system()` | System | Ensure visibility to CPU and other GPUs |

```cpp
// Pattern: Lock-free queue between blocks
__device__ int queue_head = 0;
__device__ int queue_data[MAX_QUEUE];

// Producer (any block)
__device__ void enqueue(int item) {
    int slot = atomicAdd(&queue_head, 1);
    queue_data[slot] = item;
    __threadfence();  // Ensure item visible before consumer reads
}

// Consumer (different block)
__device__ int dequeue() {
    // ... synchronization to know slot is ready ...
    __threadfence();  // Ensure we see latest data
    return queue_data[slot];
}
```

---

## Part 6: Occupancy vs. Latency Hiding—The Balancing Act

### 6.1 The Latency Hiding Equation

Memory latency on modern GPUs: ~400-600 cycles (global memory)

To hide this latency, you need enough **warps per SM** such that while one stalls, others execute:

```
Required Warps ≈ Memory Latency (cycles) / Average Cycles per Instruction

Example (Ampere A100):
- Memory latency: ~400 cycles
- Execution throughput: ~4 warps can issue per cycle (4 schedulers)
- Required warps: 400 / 4 ≈ 100 warps? 

But max warps per SM is 64! 

Solution: ILP (Instruction-Level Parallelism)
If each thread has 4 independent memory loads in flight:
Required warps: 400 / (4 × 4) = 25 warps (achievable!)
```

### 6.2 Resource-Limited Occupancy

Three resources limit how many blocks/warps can reside on an SM:

**Registers**:
```
65,536 registers per SM (Ampere)
If kernel uses 64 regs/thread, 256 threads/block:
- Regs per block: 64 × 256 = 16,384
- Max blocks per SM: 65,536 / 16,384 = 4
- Warps per SM: 4 × 8 = 32 (50% occupancy)
```

**Shared Memory**:
```
164 KB shared memory per SM (Ampere, max config)
If kernel uses 48 KB shared per block:
- Max blocks per SM: 164 / 48 ≈ 3
- If block has 256 threads: 3 × 8 = 24 warps (37.5% occupancy)
```

**Warp Slots**:
```
64 warp slots per SM (Ampere)
If block has 1024 threads (32 warps):
- Max blocks per SM: 64 / 32 = 2
- Warps per SM: 64 (100% occupancy, but only if regs/smem allow)
```

### 6.3 `__launch_bounds__`: Compiler Hints

```cpp
// Tell compiler: max 256 threads/block, min 4 blocks/SM
__global__ __launch_bounds__(256, 4) void my_kernel() {
    // Compiler will try to limit register usage to enable 4 blocks
    // This may cause register spilling if kernel is complex!
}
```

**Trade-off**:
- Higher `minBlocks` → compiler uses fewer registers → more spilling
- Lower `minBlocks` → compiler uses more registers → less spilling but lower occupancy

### 6.4 ILP as an Occupancy Substitute

Instead of more warps, give each thread more independent work:

```cpp
// LOW ILP: Serial dependency chain
float acc = 0;
for (int i = 0; i < 16; i++) {
    acc += data[idx + i * stride];  // Load depends on previous add!
}

// HIGH ILP: Independent loads, combined later
float acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
for (int i = 0; i < 16; i += 4) {
    acc0 += data[idx + (i+0) * stride];  // 4 independent loads
    acc1 += data[idx + (i+1) * stride];
    acc2 += data[idx + (i+2) * stride];
    acc3 += data[idx + (i+3) * stride];
}
float acc = acc0 + acc1 + acc2 + acc3;  // Combine at end
```

**The key insight**: 4 independent loads per thread means each warp issues 4× as many memory requests. With 4× the outstanding requests, you need 4× fewer warps to hide latency.

### 6.5 Profiling Occupancy Issues

Use Nsight Compute to identify the bottleneck:

```
Metric                              Value    Limit    Issue?
─────────────────────────────────────────────────────────────
Theoretical Occupancy               50%      100%     Check resources
├─ Registers per Thread             64       255      
├─ Shared Memory per Block          48 KB    164 KB   
└─ Threads per Block                256      1024     

Achieved Occupancy                  48%      50%      Close to theoretical
Warp Stall: Long Scoreboard         35%      -        Memory latency
Warp Stall: Not Selected            40%      -        Scheduler has warps
Warp Stall: Barrier                 5%       -        __syncthreads()
```

**Interpretation**:
- If "Long Scoreboard" is high: Memory latency dominates → need more occupancy or ILP
- If "Not Selected" is high: Enough warps, scheduler is working well
- If "Barrier" is high: Too much synchronization overhead

---

## Practical Exercises

### Exercise 1: Warp-Level Histogram (Intermediate)

**Problem Statement**:
Implement a warp-level histogram for values in range [0, 31]. Each warp processes 32 values (one per lane) and produces a 32-bin histogram in shared memory **without using atomics**.

**Conceptual Approach**:
1. Use `__ballot_sync` to count how many lanes have each value
2. Each lane can compute the count for one bin

**Scaffold**:
```cpp
__device__ void warp_histogram(int value, int* histogram) {
    // value is in range [0, 31], one per lane
    // Output: histogram[i] = count of lanes with value == i
    
    int lane = threadIdx.x % 32;
    
    // TODO: For each possible value (0-31), count lanes that have it
    // HINT: Lane i is responsible for bin i
    // HINT: Use __ballot_sync(0xFFFFFFFF, value == target_bin)
    // HINT: Use __popc() to count set bits
    
    histogram[lane] = /* your computation */;
}
```

**Success Criteria**:
- Zero atomics used
- Exactly 5 instructions per lane (ballot + popc + store)
- Test: 32 lanes with values [0,1,2,...,31] → histogram all 1s
- Test: 32 lanes all with value 5 → histogram[5] = 32, rest 0

**Constraints**:
- No shared memory (besides output)
- No `__syncwarp()` needed (ballot implicitly syncs)

---

### Exercise 2: Block-Level Scan with Decoupled Look-Back (Advanced)

**Problem Statement**:
Implement a block-level inclusive scan (prefix sum) that can process arrays larger than a single block by using the decoupled look-back algorithm.

**Background**:
The decoupled look-back algorithm allows blocks to compute their prefix sums before all previous blocks have finished. Each block publishes:
1. An "aggregate" (sum of all its elements) when it finishes summing
2. A "prefix" (inclusive sum including all previous blocks) when it computes it

Subsequent blocks look back at previous blocks, aggregating partials until they find a prefix.

**Scaffold**:
```cpp
enum State { INVALID = 0, AGGREGATE = 1, PREFIX = 2 };

struct BlockState {
    int state;
    float value;
};

__device__ BlockState block_states[MAX_BLOCKS];

__global__ void decoupled_scan(float* data, int n) {
    __shared__ float smem[BLOCK_SIZE];
    
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    
    // Step 1: Load data and compute block-local inclusive scan
    // TODO: Use your warp_inclusive_scan and block reduction pattern
    float my_val = data[bid * BLOCK_SIZE + tid];
    // ... local scan ...
    // block_aggregate = sum of all elements in block
    // my_prefix = inclusive scan result for this thread
    
    // Step 2: Thread 0 publishes aggregate
    if (tid == 0) {
        block_states[bid].value = block_aggregate;
        __threadfence();  // Ensure value visible before state
        atomicExch(&block_states[bid].state, AGGREGATE);
    }
    
    // Step 3: Thread 0 performs look-back
    float exclusive_prefix = 0;
    if (tid == 0 && bid > 0) {
        // TODO: Look back at previous blocks
        // Walk backwards from bid-1, accumulating aggregates
        // Until you find a PREFIX state or reach block 0
        // Use atomicAdd(&block_states[i].state, 0) to read without modifying
        
        // HINT: This is the tricky part. You need to handle:
        // - Block i has INVALID: spin-wait
        // - Block i has AGGREGATE: accumulate and continue looking back
        // - Block i has PREFIX: add its prefix, done
    }
    
    // Step 4: Broadcast prefix to block via shared memory
    __shared__ float prefix_bcast;
    if (tid == 0) prefix_bcast = exclusive_prefix;
    __syncthreads();
    
    // Step 5: Add prefix to local results
    my_prefix += prefix_bcast;
    
    // Step 6: Thread 0 publishes prefix
    if (tid == 0) {
        block_states[bid].value = my_prefix_of_last_element;
        __threadfence();
        atomicExch(&block_states[bid].state, PREFIX);
    }
    
    // Step 7: Write result
    data[bid * BLOCK_SIZE + tid] = my_prefix;
}
```

**Success Criteria**:
- Correct prefix sum for array of 1M elements
- No deadlocks (each block eventually makes progress)
- \> 80% of theoretical memory bandwidth

**Constraints**:
- Single kernel launch (no multi-phase)
- Must handle arbitrary number of blocks

---

### Exercise 3: Producer-Consumer Pipeline with Warp Specialization (Expert)

**Problem Statement**:
Implement a pipelined matrix transpose where:
- **Producer warps** load tiles from global memory to shared memory
- **Consumer warps** read from shared memory and write transposed tiles to global memory
- Producers and consumers overlap using double buffering

**Scaffold**:
```cpp
__global__ void pipelined_transpose(float* in, float* out, int N) {
    // Double buffer in shared memory
    __shared__ float tile[2][TILE_DIM][TILE_DIM + 1];  // +1 for bank conflicts
    __shared__ int producer_done[2];  // Signaling
    __shared__ int consumer_done[2];
    
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int num_warps = blockDim.x / 32;
    
    // Initialize signals
    if (threadIdx.x < 2) {
        producer_done[threadIdx.x] = 0;
        consumer_done[threadIdx.x] = 1;  // Buffer initially "consumed" (free)
    }
    __syncthreads();
    
    // Determine role: first half of warps are producers
    bool is_producer = (warp_id < num_warps / 2);
    
    // Number of tiles this block processes
    int tiles_x = N / TILE_DIM;
    int tiles_y = N / TILE_DIM;
    int num_tiles = tiles_x * tiles_y;
    
    for (int tile_idx = 0; tile_idx < num_tiles; tile_idx++) {
        int buf = tile_idx % 2;  // Current buffer
        
        if (is_producer) {
            // TODO: Wait for consumer to finish with this buffer
            // Use atomicAdd(&consumer_done[buf], 0) to poll
            
            // TODO: Load tile from global memory to tile[buf]
            // Multiple producer warps should cooperate
            // HINT: Each producer warp loads a subset of rows
            
            // TODO: Signal producers done
            // __threadfence_block();
            // atomicExch(&producer_done[buf], 1);
        } else {
            // TODO: Wait for producers to fill this buffer
            
            // TODO: Read from tile[buf] with transposed indices, write to global
            
            // TODO: Signal consumers done
        }
        
        // Reset signals for next iteration (careful about timing!)
    }
}
```

**Success Criteria**:
- Correct transposition of 4096×4096 matrix
- Demonstrate overlapping of load and store via Nsight timeline
- Achieve > 80% of theoretical bandwidth

**Constraints**:
- Single kernel (no host-side orchestration)
- Must handle tiles_per_block > 2 (pipeline depth)

---

## Summary: Mental Model Checklist

Before writing any GPU kernel, ask yourself:

1. **Warp level**: Can I restructure to eliminate divergence? Can shuffles replace shared memory?

2. **Block level**: Am I using the minimum `__syncthreads()` needed? Are there bank conflicts in my shared memory access pattern?

3. **Grid level**: Are my blocks truly independent? If not, can I use atomic operations or do I need multiple kernels?

4. **Memory ordering**: Do I need fences for inter-block communication? Am I using volatile or atomics correctly?

5. **Occupancy**: Is my kernel register-bound, smem-bound, or compute-bound? Am I hiding memory latency with enough warps or ILP?

These questions become second nature with practice. The exercises above are designed to force you through each of these decision points explicitly.

---
