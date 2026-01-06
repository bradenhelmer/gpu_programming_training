# GPU Performance Engineering: Advanced Training Curriculum from Claude

> **Audience**: Proficient C99/C++ developer with CUDA syntax familiarity  
> **Goal**: Mental model transformation from sequential CPU to massively parallel GPU computation  
> **Approach**: Guided implementation with scaffolding—not complete solutions

---

**ALL EXPLANATIONS/THEORY ARE GENERATED WITH CLAUDE**


## Foundational Mental Model Shift

Before diving into specifics, internalize this fundamental truth:

**CPU Optimization**: Minimize latency of a single instruction stream via deep pipelines, branch prediction, speculative execution, and large caches.

**GPU Optimization**: Maximize throughput of thousands of concurrent instruction streams by hiding latency through massive parallelism, not reducing it.

The GPU doesn't try to make any single thread fast—it makes millions of threads *collectively* fast by ensuring the hardware is never idle. When one warp stalls on memory, another warp executes. Your job is to give the scheduler enough warps and enough independent work to hide all latency.

---

# Pillar 1: Execution Model, Synchronization, & Communication

## 1.1 Warp-Level Mastery

### The GPU-Mindset Translation

| CPU Thinking | GPU Thinking |
|--------------|--------------|
| Threads are independent, communicate via shared memory with locks | 32 threads (warp) execute in lockstep; they *are* the communication fabric |
| Reduce memory accesses by caching in registers | Exploit warp shuffles to broadcast/share register values without memory |
| Branch prediction hides control flow cost | Divergent branches serialize execution; predication or warp-voting restructures control flow |

### Architectural Reality

A warp is not a software abstraction—it's the physical execution unit. All 32 threads in a warp execute the same instruction simultaneously (SIMT). The shuffle instructions (`__shfl_sync`, `__shfl_up_sync`, `__shfl_down_sync`, `__shfl_xor_sync`) expose the warp's internal register file interconnect, allowing direct register-to-register communication without touching memory.

### Scaffold: Warp-Level Reduction (No Shared Memory)

```cuda
// Conceptual flow for reducing 32 values within a warp
// Input: Each lane holds one value in 'val'
// Output: Lane 0 holds the sum of all 32 values

__device__ __forceinline__ 
float warp_reduce_sum(float val) {
    // All 32 threads participate
    const unsigned FULL_WARP_MASK = 0xFFFFFFFF;
    
    // Butterfly reduction pattern:
    // Step 1: Lanes 0-15 get values from lanes 16-31, add them
    // Step 2: Lanes 0-7 get values from lanes 8-15, add them
    // ... continue halving
    
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(FULL_WARP_MASK, val, offset);
    }
    // Result is in lane 0
    return val;
}
```

**Your Implementation Task**: Extend this to a warp-level parallel prefix sum (inclusive scan) using `__shfl_up_sync`. The pattern requires log₂(32) = 5 steps, where at step `i`, each lane adds the value from `2^i` positions earlier.

### Vote Functions: Warp-Level Predicate Evaluation

```cuda
// __ballot_sync: Returns 32-bit mask where bit i is set if lane i's predicate is true
// __any_sync:    Returns non-zero if ANY lane's predicate is true
// __all_sync:    Returns non-zero if ALL lanes' predicates are true
// __popc():      Population count (number of set bits)

__device__ int count_positive_in_warp(float val) {
    unsigned mask = __ballot_sync(0xFFFFFFFF, val > 0.0f);
    return __popc(mask);  // Count how many lanes have positive values
}

// Use case: Early exit when entire warp has no work
if (__all_sync(0xFFFFFFFF, local_work == 0)) {
    return;  // All 32 threads have no work—exit together, no divergence
}
```

### ⚠️ Pitfall: Incomplete Warp Masks

```cuda
// DANGEROUS: If fewer than 32 threads reach this point
float result = __shfl_down_sync(0xFFFFFFFF, val, 1);  // Undefined behavior!

// CORRECT: Use __activemask() or track which threads participate
unsigned active = __activemask();
float result = __shfl_down_sync(active, val, 1);

// BETTER (Hopper+): Cooperative groups handle this automatically
```

**Silent Performance Killer**: Using shared memory for intra-warp communication when shuffles suffice. Shared memory has bank conflicts, consumes limited resources, and requires explicit synchronization. Shuffles are essentially free and happen within a single cycle.

---

## 1.2 Synchronization Nuances

### The Physical Cost

| Primitive | Scope | Cost | What It Actually Does |
|-----------|-------|------|----------------------|
| `__syncthreads()` | Block | ~20-40 cycles | Barrier + memory fence; ALL threads in block must reach it |
| `__syncwarp()` | Warp | ~4-8 cycles | Reconvergence point; ensures predicated-off threads rejoin |
| `__threadfence_block()` | Block | Memory ordering | Ensures stores visible to block before proceeding |
| `__threadfence()` | Device | Memory ordering | Ensures stores visible to ALL blocks (expensive) |
| `__threadfence_system()` | System | Memory ordering | Visible to CPU and other devices (very expensive) |

### Critical Insight: Fences ≠ Barriers

```cuda
// WRONG mental model: "threadfence is like a barrier"
// CORRECT: Fences order memory operations, they do NOT synchronize threads

__device__ int flag = 0;
__device__ int data = 0;

// Producer thread
data = 42;
__threadfence();  // Ensure 'data' is visible before 'flag'
flag = 1;

// Consumer thread (DIFFERENT BLOCK)
while (flag == 0);  // Spin-wait (also needs acquire semantics)
__threadfence();     // Ensure we see 'data' after seeing 'flag'
int x = data;        // Now guaranteed to be 42
```

### Scaffold: Lock-Free Inter-Block Communication

```cuda
// Pattern: Producer-consumer with atomics and fences
// Block 0 produces data, signals Block 1

__device__ int mailbox_data;
__device__ int mailbox_flag;  // 0 = empty, 1 = full

// Producer (one thread from Block 0)
if (blockIdx.x == 0 && threadIdx.x == 0) {
    mailbox_data = compute_result();
    __threadfence();  // Order: data write before flag write
    atomicExch(&mailbox_flag, 1);  // Signal
}

// Consumer (one thread from Block 1)
if (blockIdx.x == 1 && threadIdx.x == 0) {
    while (atomicAdd(&mailbox_flag, 0) == 0);  // Spin until flag set
    __threadfence();  // Order: flag read before data read
    int received = mailbox_data;
}
```

### ⚠️ Pitfall: Deadlock from Conditional `__syncthreads()`

```cuda
// INSTANT DEADLOCK: Not all threads reach the barrier
if (threadIdx.x < 16) {
    // ... some work ...
    __syncthreads();  // Only threads 0-15 reach this
}
// Threads 16-31 never sync → Block hangs forever

// CORRECT: Barrier outside conditional, or use warp-level primitives
__syncthreads();
if (threadIdx.x < 16) {
    // ... work on result ...
}
```

---

## 1.3 Occupancy vs. Latency Hiding

### The Mental Model

Occupancy = (Active Warps per SM) / (Maximum Warps per SM)

**The fallacy**: "Higher occupancy = better performance"  
**The truth**: Occupancy is a means to hide latency, not an end goal

### The Trade-off Equation

Each SM has fixed resources:
- **Registers**: 65,536 per SM (Ampere)
- **Shared Memory**: 164 KB configurable (Ampere)
- **Warp Slots**: 64 warps max per SM

If your kernel uses 64 registers per thread:
- 256 threads/block → 256 × 64 = 16,384 registers
- Max 4 blocks per SM → 4 × 256 / 32 = 32 warps → 50% occupancy

### When Low Occupancy Wins: Instruction-Level Parallelism (ILP)

```cuda
// LOW ILP: Each instruction depends on the previous one
for (int i = 0; i < N; i++) {
    sum += data[i];  // Read → Add → Write → Read → Add → Write ...
}

// HIGH ILP: Multiple independent instruction streams
float sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
for (int i = 0; i < N; i += 4) {
    sum0 += data[i];      // These four loads can issue simultaneously
    sum1 += data[i + 1];  // No dependency between them
    sum2 += data[i + 2];
    sum3 += data[i + 3];
}
float sum = sum0 + sum1 + sum2 + sum3;
```

With 4x ILP, you need only 1/4 the occupancy to achieve the same latency hiding.

### The Sweet Spot Algorithm

```
1. Start with maximum occupancy configuration
2. Profile: Check "Warp Stall" reasons in Nsight Compute
   - Stall on memory? → You need MORE occupancy (more warps to hide latency)
   - Stall on execution? → You may have register pressure, consider FEWER registers
   - No stalls but low throughput? → You're compute-bound; ILP may help more than occupancy
3. Experiment: Try reducing threads/block to allow more registers
4. Measure actual throughput, not occupancy percentage
```

### Scaffold: Occupancy Calculator Usage

```cuda
#include <cuda_runtime.h>

void query_occupancy(void (*kernel)(float*, int), int block_size) {
    int min_grid_size, optimal_block_size;
    
    // Let CUDA suggest optimal block size
    cudaOccupancyMaxPotentialBlockSize(
        &min_grid_size, 
        &optimal_block_size, 
        kernel, 
        0,  // dynamic shared memory
        0   // block size limit (0 = no limit)
    );
    
    // Query achievable occupancy for your chosen block size
    int max_active_blocks;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_active_blocks, 
        kernel, 
        block_size, 
        0  // dynamic shared memory
    );
    
    // Calculate occupancy
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    float occupancy = (max_active_blocks * block_size / 32.0f) / 
                      prop.maxThreadsPerMultiProcessor * 32;
}
```

### ⚠️ Pitfall: Occupancy-Obsessed Optimization

**Scenario**: Kernel runs at 75% occupancy. Developer reduces register usage via `__launch_bounds__` to achieve 100% occupancy.

**Result**: Performance *decreases* because:
1. Register spilling to local memory (L1 cache) increased
2. Memory bandwidth became the new bottleneck
3. The original 75% occupancy was sufficient to hide latency

**Rule**: Profile first. Only optimize occupancy if "Warp Stall Reasons" show memory latency as the dominant stall.

---

# Pillar 2: The Memory Hierarchy & Data Movement

## 2.1 Coalescing & Vectorized Access

### The GPU-Mindset Translation

| CPU Thinking | GPU Thinking |
|--------------|--------------|
| Sequential access is fast (prefetcher helps) | Coalesced access is fast (all 32 threads access contiguous 128-byte segment) |
| Structure-of-Arrays (SoA) vs Array-of-Structures (AoS) is style | SoA is mandatory for performance; AoS kills coalescing |
| Load 1 float at a time, compiler vectorizes | Explicitly load float4 (16 bytes) per thread for 4x bandwidth |

### Memory Transaction Mechanics

When a warp executes a load instruction:
1. Hardware collects all 32 addresses
2. Coalesces into minimum number of 32-byte or 128-byte transactions
3. Best case: 32 threads × 4 bytes = 128 bytes → 1 transaction
4. Worst case: 32 threads scattered → up to 32 transactions (32x overhead!)

### Scaffold: Vectorized Memory Access

```cuda
// BASELINE: 4 bytes per thread, 1 transaction per 32 threads
__global__ void copy_scalar(float* dst, const float* src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = src[idx];  // 1 load + 1 store per thread
    }
}

// OPTIMIZED: 16 bytes per thread, 4x fewer transactions for same data
__global__ void copy_vectorized(float4* dst, const float4* src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n / 4) {
        dst[idx] = src[idx];  // 1 load + 1 store moves 4 floats
    }
}

// PRACTICAL: Handle non-multiple-of-4 sizes
__global__ void copy_vectorized_safe(float* dst, const float* src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int vec_idx = idx * 4;
    
    if (vec_idx + 3 < n) {
        // Full vector load/store
        reinterpret_cast<float4*>(dst)[idx] = 
            reinterpret_cast<const float4*>(src)[idx];
    } else {
        // Scalar fallback for tail elements
        for (int i = vec_idx; i < n && i < vec_idx + 4; i++) {
            dst[i] = src[i];
        }
    }
}
```

### Alignment Requirements

```cuda
// float4 loads REQUIRE 16-byte alignment
// If base pointer is misaligned, you get UNDEFINED BEHAVIOR (silent corruption)

// SAFE: Use cudaMalloc (always 256-byte aligned)
float* d_data;
cudaMalloc(&d_data, n * sizeof(float));  // Aligned

// DANGEROUS: Pointer arithmetic can break alignment
float4* vec_ptr = reinterpret_cast<float4*>(d_data + 1);  // MISALIGNED!

// CHECK alignment at runtime in debug builds
assert(reinterpret_cast<uintptr_t>(ptr) % 16 == 0);
```

### ⚠️ Pitfall: AoS Memory Layout

```cuda
// TERRIBLE: Array of Structures
struct Particle {
    float x, y, z;
    float vx, vy, vz;
};
Particle particles[N];

// Thread i accesses particles[i].x
// Addresses: 0, 24, 48, 72, ... (stride of 24 bytes)
// Result: Completely non-coalesced, ~6x bandwidth waste

// CORRECT: Structure of Arrays
struct ParticlesSoA {
    float* x;   // x[0], x[1], x[2], ... contiguous
    float* y;
    float* z;
    float* vx;
    float* vy;
    float* vz;
};
// Thread i accesses x[i] → Addresses: 0, 4, 8, 12, ... (stride of 4)
// Result: Perfectly coalesced
```

---

## 2.2 Shared Memory & Tiling

### Bank Conflict Mechanics

Shared memory is divided into 32 banks (4 bytes per bank). A bank conflict occurs when multiple threads in a warp access *different* addresses in the *same* bank.

```
Bank assignment: bank_index = (address / 4) % 32

Address:  0   4   8  12  16 ... 124 128 132 ...
Bank:     0   1   2   3   4 ...  31   0   1 ...
```

**No conflict**: All threads access same address (broadcast) or different banks  
**N-way conflict**: N threads access different addresses in same bank → serialized

### Scaffold: Bank-Conflict-Free Transpose

```cuda
// NAIVE: Direct mapping causes 32-way bank conflicts
__shared__ float tile[32][32];
// tile[0][0], tile[1][0], tile[2][0], ... all in bank 0!

// SOLUTION: Padding shifts each row
__shared__ float tile[32][32 + 1];  // +1 padding element per row
// tile[0][0] → bank 0
// tile[1][0] → bank 1 (shifted by padding)
// tile[2][0] → bank 2
// ... no conflicts on column access

// ALTERNATIVE: XOR indexing (no wasted memory)
#define TILE_DIM 32
__shared__ float tile[TILE_DIM][TILE_DIM];

// Write: normal indexing
tile[threadIdx.y][threadIdx.x] = input[...];
__syncthreads();

// Read with XOR to avoid conflicts
int xor_idx = threadIdx.x ^ threadIdx.y;  // Rotate access pattern
float val = tile[threadIdx.x][xor_idx];
```

### Advanced Tiling: Double Buffering

```cuda
// Concept: Overlap data loading with computation using 2 tile buffers

__shared__ float tile_A[2][TILE_SIZE][TILE_SIZE];
__shared__ float tile_B[2][TILE_SIZE][TILE_SIZE];

int curr = 0;  // Current buffer for computation
int next = 1;  // Next buffer for loading

// Load first tiles
load_tile(tile_A[curr], tile_B[curr], 0);
__syncthreads();

for (int t = 0; t < num_tiles; t++) {
    // Async load next tile while computing on current
    if (t + 1 < num_tiles) {
        load_tile_async(tile_A[next], tile_B[next], t + 1);
    }
    
    // Compute on current tile
    compute_tile(tile_A[curr], tile_B[curr], result);
    
    __syncthreads();
    
    // Swap buffers
    curr ^= 1;
    next ^= 1;
}
```

### ⚠️ Pitfall: Shared Memory Overuse Killing Occupancy

```cuda
// Each block needs 48 KB shared memory
__shared__ float big_tile[128][96];  // 128 * 96 * 4 = 49,152 bytes

// Ampere L2 cache: 164 KB configurable for shared memory
// Max blocks per SM: 164 / 48 = 3 blocks
// If block has 256 threads: 3 * 256 / 32 = 24 warps
// Max warps per SM: 64 → Occupancy = 24/64 = 37.5%

// SOLUTION: Reduce tile size or use double buffering with smaller tiles
```

---

## 2.3 Cache Management

### L2 Cache Residency Control (Ampere+)

```cuda
// Hint to L2: This data should persist in cache
cudaStreamAttrValue attr;
attr.accessPolicyWindow.base_ptr = reinterpret_cast<void*>(d_frequently_accessed);
attr.accessPolicyWindow.num_bytes = size;
attr.accessPolicyWindow.hitRatio = 1.0f;  // 100% should hit L2
attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;

cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);

// Reset after kernel
attr.accessPolicyWindow.num_bytes = 0;
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
```

### Constant Memory

```cuda
// Declared at file scope
__constant__ float filter_weights[256];  // Max 64 KB total

// Host code: copy to constant memory
cudaMemcpyToSymbol(filter_weights, h_weights, 256 * sizeof(float));

// Device code: read-only, broadcast to entire warp for free
float w = filter_weights[shared_index];  // All threads read same index → 1 transaction
```

**When to use**:
- Data is read-only during kernel execution
- All threads in a warp access the *same* index
- Data fits in 64 KB limit

**When NOT to use**:
- Threads access different indices (worse than global memory!)
- Data changes between kernel launches frequently

### ⚠️ Pitfall: Unified Memory Hidden Costs

```cuda
// Unified Memory: Convenient but hides critical costs
int* data;
cudaMallocManaged(&data, N * sizeof(int));

// HIDDEN COST 1: Page fault on first GPU access
// Each 4KB page faults individually → massive latency spikes

// HIDDEN COST 2: CPU-GPU thrashing
for (int i = 0; i < iterations; i++) {
    kernel<<<...>>>(data);      // GPU accesses data
    cudaDeviceSynchronize();
    data[0] = update(data[0]);  // CPU accesses data → page migrates back!
}

// SOLUTION: Explicit prefetch
cudaMemPrefetchAsync(data, N * sizeof(int), device_id, stream);
kernel<<<..., stream>>>(data);

// Or use explicit memory for performance-critical paths
```

---

# Pillar 3: Parallel Algorithmic Patterns & Data Structures

## 3.1 The Evolution of Reductions

### Level 0: Naive (Divergent + Non-Coalesced)

```cuda
// TERRIBLE: Everything is wrong
__global__ void reduce_naive(float* data, float* result, int n) {
    int idx = threadIdx.x;
    for (int stride = 1; stride < n; stride *= 2) {
        if (idx % (2 * stride) == 0) {  // Divergent branch!
            data[idx] += data[idx + stride];  // Non-coalesced access
        }
        __syncthreads();
    }
}
// Problem 1: Divergent branch keeps half the warp idle
// Problem 2: Strided access pattern destroys coalescing
// Problem 3: Uses global memory for all operations
```

### Level 1: Coalesced Access, Still Divergent

```cuda
// BETTER: Reverse indexing for coalescing
__global__ void reduce_coalesced(float* data, float* result, int n) {
    int idx = threadIdx.x;
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (idx < stride) {  // Still divergent, but coalesced
            data[idx] += data[idx + stride];
        }
        __syncthreads();
    }
}
// Now threads 0..stride-1 access contiguous memory
// But warps still diverge: first half active, second half idle
```

### Level 2: Warp-Level (No Divergence in Final Stages)

```cuda
// GOOD: Use warp shuffles for final 32 elements
__global__ void reduce_warp_final(float* data, float* result, int n) {
    __shared__ float sdata[256];
    int idx = threadIdx.x;
    int gidx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load to shared memory
    sdata[idx] = (gidx < n) ? data[gidx] : 0.0f;
    __syncthreads();
    
    // Block-level reduction to 32 elements
    for (int stride = blockDim.x / 2; stride > 32; stride >>= 1) {
        if (idx < stride) {
            sdata[idx] += sdata[idx + stride];
        }
        __syncthreads();
    }
    
    // Warp-level reduction (no sync needed, no divergence)
    if (idx < 32) {
        float val = sdata[idx];
        val = warp_reduce_sum(val);  // From earlier scaffold
        if (idx == 0) {
            result[blockIdx.x] = val;
        }
    }
}
```

### Level 3: Multi-Block with Atomics or Cooperative Groups

```cuda
// CHALLENGE: How to reduce across blocks?
// Option A: Two-phase kernel (reduce to partial sums, then reduce partials)
// Option B: Atomic add to global result
// Option C: Cooperative groups device-wide sync (Volta+)

// Option A scaffold (most portable):
// Phase 1: Each block reduces to one value in partial_sums[blockIdx.x]
// Phase 2: Launch single block to reduce partial_sums

// Option B (simple but has contention):
if (idx == 0) {
    atomicAdd(result, block_sum);
}

// Option C (advanced, requires cooperative launch):
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void reduce_cooperative(float* data, float* result, int n) {
    cg::grid_group grid = cg::this_grid();
    // ... reduce within block ...
    grid.sync();  // Device-wide barrier!
    // ... block 0 reduces partial results ...
}
```

### ⚠️ Pitfall: Bank Conflicts in Shared Memory Reduction

```cuda
// CONFLICT: Sequential addressing with stride 1
for (int stride = 1; stride < blockDim.x; stride *= 2) {
    int index = 2 * stride * threadIdx.x;
    if (index < blockDim.x) {
        sdata[index] += sdata[index + stride];
    }
}
// When stride = 1: threads 0,1,2,... access indices 0,2,4,...
// sdata[0] → bank 0, sdata[2] → bank 2, sdata[4] → bank 4 (OK)
// But sdata[1] → bank 0, sdata[3] → bank 0! (2-way conflict)

// NO CONFLICT: Sequential threads, strided data
for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
        sdata[threadIdx.x] += sdata[threadIdx.x + stride];
    }
}
// Threads 0,1,2,...,stride-1 access indices 0,1,2,...,stride-1
// Always different banks (when stride >= 32)
```

---

## 3.2 GPU-Native Data Structures

### Lock-Free Hash Table Design Principles

**CPU approach**: Fine-grained locks, chaining, resizable buckets  
**GPU approach**: Open addressing, atomic CAS, fixed size, linear probing

```cuda
// SCAFFOLD: Lock-free insert with linear probing

struct GPUHashTable {
    uint32_t* keys;      // EMPTY_KEY = 0xFFFFFFFF
    uint32_t* values;
    int capacity;
};

__device__ bool insert(GPUHashTable* ht, uint32_t key, uint32_t value) {
    uint32_t slot = hash(key) % ht->capacity;
    
    for (int i = 0; i < ht->capacity; i++) {
        uint32_t prev = atomicCAS(&ht->keys[slot], EMPTY_KEY, key);
        
        if (prev == EMPTY_KEY || prev == key) {
            // Successfully inserted or found existing
            ht->values[slot] = value;  // Note: not atomic, see pitfall
            return true;
        }
        
        // Linear probe to next slot
        slot = (slot + 1) % ht->capacity;
    }
    return false;  // Table full
}
```

**Your Implementation Task**: The above scaffold has a race condition. If two threads insert the same key simultaneously, they may both succeed at the CAS but write different values. Design a solution using a two-phase approach: (1) atomicCAS to claim the slot, (2) atomicExch to set the value with a "pending" marker.

### BVH Traversal on GPU

```cuda
// Concept: Stackless traversal using parent pointers and skip links

struct BVHNode {
    float3 bbox_min, bbox_max;
    int left_child;   // -1 if leaf
    int right_child;  // -1 if leaf
    int parent;
    int skip;         // Next node to visit if this subtree is skipped
    int prim_start, prim_count;  // For leaves
};

__device__ bool traverse_bvh(Ray ray, BVHNode* nodes, Hit* hit) {
    int node_idx = 0;  // Start at root
    
    while (node_idx != -1) {
        BVHNode node = nodes[node_idx];
        
        if (intersect_bbox(ray, node.bbox_min, node.bbox_max)) {
            if (node.left_child == -1) {
                // Leaf: test primitives
                test_primitives(ray, node, hit);
                node_idx = node.skip;  // Move to skip target
            } else {
                // Internal: descend to left child
                node_idx = node.left_child;
            }
        } else {
            // Miss: skip this subtree
            node_idx = node.skip;
        }
    }
    return hit->valid;
}
```

### ⚠️ Pitfall: Pointer Chasing Destroys Parallelism

```cuda
// TERRIBLE: Linked list traversal
while (node != nullptr) {
    process(node);
    node = node->next;  // Dependent load → no parallelism
}
// Each warp thread may have different list lengths → divergence
// Each load depends on previous → no memory-level parallelism

// BETTER: Flatten to array with explicit indices
// Process in batches where all threads have same number of elements
```

---

## 3.3 Work Distribution & Load Balancing

### Problem: Divergent Work Amounts

```cuda
// LOAD IMBALANCE: Some threads finish early, wait for others
__global__ void process_items(Item* items, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // items[idx].work_amount varies from 1 to 1000
        for (int i = 0; i < items[idx].work_amount; i++) {
            do_work(items[idx], i);
        }
    }
}
// Thread with 1 work unit waits for thread with 1000 units
// Entire warp limited by slowest thread
```

### Solution 1: Warp-Level Work Aggregation

```cuda
// Concept: Threads with no work help threads with excess work

__device__ void balanced_process(Item* items, int my_idx) {
    unsigned work_mask = __ballot_sync(0xFFFFFFFF, items[my_idx].work_amount > 0);
    
    while (work_mask != 0) {
        // Find thread with work
        int donor_lane = __ffs(work_mask) - 1;  // First set bit
        
        // Broadcast work item to entire warp
        int work_idx = __shfl_sync(0xFFFFFFFF, my_idx, donor_lane);
        
        // All threads in warp cooperatively process this item
        Item item = items[work_idx];
        for (int i = threadIdx.x % 32; i < item.work_amount; i += 32) {
            do_work(item, i);
        }
        
        // Mark this item as done
        if (threadIdx.x % 32 == donor_lane) {
            items[my_idx].work_amount = 0;
        }
        work_mask = __ballot_sync(0xFFFFFFFF, items[my_idx].work_amount > 0);
    }
}
```

### Solution 2: Persistent Threads + Work Queue

```cuda
// Concept: Fixed number of threads, grab work from queue until empty

__device__ int work_queue_head;  // Atomic counter

__global__ void persistent_kernel(Task* tasks, int num_tasks, Result* results) {
    while (true) {
        // Atomically grab next task
        int task_idx = atomicAdd(&work_queue_head, 1);
        
        if (task_idx >= num_tasks) break;  // No more work
        
        // Process task
        results[task_idx] = process_task(tasks[task_idx]);
    }
}

// Launch with fewer blocks than tasks:
// persistent_kernel<<<num_SMs * 2, 256>>>(tasks, 10000, results);
// Blocks will loop until all 10000 tasks are done
```

### ⚠️ Pitfall: Atomics Becoming the Bottleneck

```cuda
// CONTENTION: All threads compete for one counter
int task_idx = atomicAdd(&global_counter, 1);  // Serialization point!

// SOLUTION: Per-warp work fetching
__shared__ int warp_task_base[WARPS_PER_BLOCK];

int warp_id = threadIdx.x / 32;
int lane_id = threadIdx.x % 32;

if (lane_id == 0) {
    // Only lane 0 of each warp does atomic
    warp_task_base[warp_id] = atomicAdd(&global_counter, 32);
}
__syncwarp();

int my_task = warp_task_base[warp_id] + lane_id;
// Now 32 threads got tasks with 1 atomic instead of 32
```

---

# Pillar 4: Hardware-Specific & Asynchronous Optimization

## 4.1 Asynchronous Data Movement

### The Mental Shift

**CPU model**: Load instruction blocks until data arrives  
**GPU model (traditional)**: Launch loads, do independent work, eventually use data  
**GPU model (modern)**: Explicit async copy to shared memory, compute on previous batch

### `cuda::memcpy_async` and Pipeline Primitives

```cuda
#include <cuda/pipeline>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

__global__ void async_copy_kernel(float* global_data, int n) {
    __shared__ float smem[2][256];  // Double buffer
    
    auto block = cg::this_thread_block();
    __shared__ cuda::pipeline_shared_state<cuda::thread_scope_block, 2> pipe_state;
    auto pipe = cuda::make_pipeline(block, &pipe_state);
    
    int stage = 0;
    
    // PROLOGUE: Fill first buffer
    pipe.producer_acquire();
    cuda::memcpy_async(
        block,
        smem[0],
        global_data,
        sizeof(float) * 256,
        pipe
    );
    pipe.producer_commit();
    
    for (int i = 256; i < n; i += 256) {
        // Start loading NEXT batch
        pipe.producer_acquire();
        cuda::memcpy_async(
            block,
            smem[(stage + 1) % 2],
            global_data + i,
            sizeof(float) * 256,
            pipe
        );
        pipe.producer_commit();
        
        // Wait for CURRENT batch to arrive
        pipe.consumer_wait();
        
        // Compute on CURRENT batch while NEXT batch loads
        process_data(smem[stage % 2]);
        
        pipe.consumer_release();
        stage++;
    }
    
    // EPILOGUE: Process final batch
    pipe.consumer_wait();
    process_data(smem[stage % 2]);
    pipe.consumer_release();
}
```

### Hopper TMA (Tensor Memory Accelerator)

```cuda
// Hopper introduces hardware-accelerated tensor copies
// The TMA unit handles address generation, bounds checking, and async copy

// Conceptual usage (requires CUDA 12+):
#include <cuda/barrier>

__global__ void tma_kernel(const __grid_constant__ CUtensorMap tensor_map) {
    __shared__ alignas(128) float smem[TILE_SIZE];
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;
    
    if (threadIdx.x == 0) {
        init(&bar, blockDim.x);
        // One thread initiates TMA, all threads wait
        cuda::memcpy_async(
            smem,
            tensor_map,
            bar
        );
    }
    __syncthreads();
    
    bar.arrive_and_wait();  // Efficient wait for TMA completion
    
    // smem now contains data, copied by dedicated hardware
}
```

### ⚠️ Pitfall: Async Copy Alignment Requirements

```cuda
// cuda::memcpy_async has strict alignment requirements:
// - Source must be 4-byte aligned minimum
// - Destination must be 16-byte aligned for best performance
// - Size must be multiple of 4 bytes

// WRONG: Unaligned destination
__shared__ float smem[257];
cuda::memcpy_async(smem + 1, ...);  // Misaligned!

// CORRECT: Ensure alignment
__shared__ alignas(16) float smem[256];
cuda::memcpy_async(smem, ...);
```

---

## 4.2 Streams & CUDA Graphs

### Stream Concurrency Model

```cuda
// Streams enable concurrent kernel execution and copy overlap

cudaStream_t stream1, stream2;
cudaStreamCreate(&stream1);
cudaStreamCreate(&stream2);

// These operations can overlap:
// Stream 1: H2D copy → Kernel A → D2H copy
// Stream 2: H2D copy → Kernel B → D2H copy

cudaMemcpyAsync(d_a, h_a, size, cudaMemcpyHostToDevice, stream1);
cudaMemcpyAsync(d_b, h_b, size, cudaMemcpyHostToDevice, stream2);

kernel_A<<<grid, block, 0, stream1>>>(d_a);
kernel_B<<<grid, block, 0, stream2>>>(d_b);

cudaMemcpyAsync(h_out_a, d_a, size, cudaMemcpyDeviceToHost, stream1);
cudaMemcpyAsync(h_out_b, d_b, size, cudaMemcpyDeviceToHost, stream2);
```

### CUDA Graphs: Eliminating Launch Overhead

```cuda
// Problem: Launching kernels has ~5-10µs overhead each
// For small, fast kernels, launch overhead dominates!

// Solution: Capture execution into a graph, replay with minimal overhead

cudaGraph_t graph;
cudaGraphExec_t graph_exec;

// Method 1: Stream capture
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
{
    // Everything here is recorded, not executed
    kernelA<<<...>>>();
    kernelB<<<...>>>();
    cudaMemcpyAsync(...);
    kernelC<<<...>>>();
}
cudaStreamEndCapture(stream, &graph);

// Instantiate (optimize) the graph
cudaGraphInstantiate(&graph_exec, graph, NULL, NULL, 0);

// Launch entire graph with single API call
for (int iter = 0; iter < 1000; iter++) {
    cudaGraphLaunch(graph_exec, stream);  // ~1µs overhead for ALL operations
}
```

### Method 2: Explicit Graph Construction

```cuda
// For dynamic graphs or conditional nodes

cudaGraphCreate(&graph, 0);

// Create nodes
cudaGraphNode_t kernelNode, memcpyNode;

cudaKernelNodeParams kernelParams = {};
kernelParams.func = (void*)myKernel;
kernelParams.gridDim = dim3(100);
kernelParams.blockDim = dim3(256);
// ... other params ...

cudaGraphAddKernelNode(&kernelNode, graph, nullptr, 0, &kernelParams);

// Add dependency: memcpy must complete before kernel
cudaGraphAddMemcpyNode(&memcpyNode, graph, &kernelNode, 1, &copyParams);

cudaGraphInstantiate(&graph_exec, graph, NULL, NULL, 0);
```

### ⚠️ Pitfall: Graph Update vs. Reinstantiation

```cuda
// WRONG: Reinstantiating graph every frame to change parameters
for (int frame = 0; frame < NUM_FRAMES; frame++) {
    params.data_ptr = frame_data[frame];
    cudaGraphInstantiate(&exec, graph, ...);  // EXPENSIVE! ~100µs
    cudaGraphLaunch(exec, stream);
}

// CORRECT: Update existing graph exec in-place
cudaGraphExecKernelNodeSetParams(exec, kernelNode, &newParams);  // ~1µs
cudaGraphLaunch(exec, stream);
```

---

## 4.3 Tensor Cores for Non-AI Workloads

### What Tensor Cores Actually Do

Tensor Cores perform matrix multiply-accumulate on small tiles:
- D = A × B + C
- Where A, B, C, D are small matrices (e.g., 16×16)
- Operations are fused, avoiding intermediate memory traffic

### Using WMMA (Warp Matrix Multiply Accumulate)

```cuda
#include <mma.h>
using namespace nvcuda::wmma;

// Each WARP (not thread!) operates on matrix tiles
// A: 16×16, B: 16×16, C: 16×16 → D = A×B + C

__global__ void tensor_core_matmul(half* A, half* B, float* C, float* D) {
    // Declare fragments (distributed across warp lanes)
    fragment<matrix_a, 16, 16, 16, half, row_major> a_frag;
    fragment<matrix_b, 16, 16, 16, half, col_major> b_frag;
    fragment<accumulator, 16, 16, 16, float> c_frag;
    
    // Load from global/shared memory
    load_matrix_sync(a_frag, A + warpM * 16 * K + warpK * 16, K);
    load_matrix_sync(b_frag, B + warpK * 16 * N + warpN * 16, N);
    load_matrix_sync(c_frag, C + warpM * 16 * N + warpN * 16, N);
    
    // Execute tensor core operation
    mma_sync(c_frag, a_frag, b_frag, c_frag);
    
    // Store result
    store_matrix_sync(D + warpM * 16 * N + warpN * 16, c_frag, N, mem_row_major);
}
```

### Non-AI Applications

**High-throughput bit manipulation** (using INT8/INT4 Tensor Cores):

```cuda
// Concept: Encode bit operations as matrix multiplications
// Population count, bit reversal, error correction can be expressed as
// matrix operations over GF(2)

// Example: Hamming distance matrix (useful for locality-sensitive hashing)
// Each row of A is a bit vector, each column of B is a bit vector
// C[i][j] = popcount(A[i] XOR B[j])

// This can be decomposed into Tensor Core operations with clever encoding
```

**Sparse matrix operations**:

```cuda
// Ampere+ Structured Sparsity: 2:4 sparsity (2 zeros per 4 elements)
// Tensor Cores can exploit this for 2x throughput

// Use cuSPARSE with sparse tensor core support
cusparseSpMM(handle, ..., CUSPARSE_SPMM_ALG_DEFAULT, ...);
```

### ⚠️ Pitfall: Data Type Precision Loss

```cuda
// Tensor Cores use FP16 inputs, FP32 accumulator by default
// FP16 has only 10 bits of mantissa!

half a = __float2half(1000000.0f);
half b = __float2half(0.0001f);
half c = __hadd(a, b);  // c == a, b was lost to rounding!

// SOLUTION: Use TF32 (Tensor Float 32) on Ampere+
// 10 bits mantissa, 8 bits exponent (vs. FP16: 10/5, FP32: 23/8)

cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH);
```

---

## 4.4 Stream-Ordered Memory Allocation

### The Problem with Traditional Allocation

```cuda
// cudaMalloc is SYNCHRONOUS and SERIALIZING
cudaMalloc(&ptr, size);  // Blocks until all prior work completes!

// In iterative algorithms, this kills concurrency:
for (int i = 0; i < iterations; i++) {
    cudaMalloc(&temp, size);       // SYNC POINT - kills overlap
    kernel<<<...>>>(temp);
    cudaFree(temp);                // Another sync point
}
```

### Memory Pools: Amortized Allocation

```cuda
// Create a memory pool
cudaMemPool_t pool;
cudaDeviceGetDefaultMemPool(&pool, device);

// Configure pool properties
cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);

// Allocations from pool are FAST (no sync)
cudaMallocAsync(&ptr1, size1, stream);
kernel1<<<..., stream>>>(ptr1);
cudaFreeAsync(ptr1, stream);  // Returned to pool, not OS

cudaMallocAsync(&ptr2, size2, stream);  // May reuse ptr1's memory!
kernel2<<<..., stream>>>(ptr2);
```

### Stream-Ordered Semantics

```cuda
// Memory is "allocated" when all prior work in stream completes
// Memory is "freed" when all prior work in stream completes

cudaStream_t stream1, stream2;

cudaMallocAsync(&ptr, size, stream1);
kernel_A<<<..., stream1>>>(ptr);

// ptr is NOT safe to use in stream2 yet!
// Must synchronize or establish dependency

cudaEventRecord(event, stream1);
cudaStreamWaitEvent(stream2, event);
kernel_B<<<..., stream2>>>(ptr);  // Now safe
```

### ⚠️ Pitfall: Pool Fragmentation

```cuda
// Different allocation sizes can fragment the pool
for (int i = 0; i < 1000; i++) {
    cudaMallocAsync(&ptrs[i], random_size(), stream);  // Varying sizes!
}
// Pool becomes fragmented → future large allocations may fail

// SOLUTION: Use size classes or separate pools for different sizes
cudaMemPoolCreate(&small_pool, &props);  // For < 1 MB
cudaMemPoolCreate(&large_pool, &props);  // For >= 1 MB
```

---

# Pillar 5: Profiling, Bottlenecks, & Debugging

## 5.1 Nsight Compute: The Performance X-Ray

### Key Metrics to Focus On

| Metric | What It Tells You | Target |
|--------|-------------------|--------|
| **SM Throughput (SOL %)** | Are SMs doing useful work? | >80% |
| **Memory Throughput (SOL %)** | Are you bandwidth-limited? | Compare to compute SOL |
| **Achieved Occupancy** | Are there enough warps to hide latency? | Depends on kernel |
| **Warp Stall Reasons** | WHY are warps waiting? | Find dominant stall |

### Warp Stall Reason Interpretation

```
Stall Reason             Meaning                         Solution
───────────────────────────────────────────────────────────────────────────────
stall_long_scoreboard    Waiting for global memory       Increase occupancy, 
                                                         prefetch, improve 
                                                         coalescing
                                                         
stall_short_scoreboard   Waiting for shared/local mem    Resolve bank conflicts
                                                         
stall_barrier            Waiting at __syncthreads()      Reduce sync frequency
                                                         
stall_tex                Waiting for texture cache       Use L1 instead, 
                                                         prefetch
                                                         
stall_mio_throttle       Memory instruction queue full   Reduce memory ops, 
                                                         increase compute
                                                         
stall_not_selected       Warp ready but not scheduled    Usually OK (scheduler 
                                                         is working)
```

### Roofline Model Interpretation

```
        Compute                Memory
       Bound Region           Bound Region
            │                     │
   ┌────────┼─────────────────────┼────────┐
   │        │      Peak Compute   │        │
   │   ████████████████████████  │        │
   │   ████            /         │        │
   │   █        Roofline         │        │
   │         /                   │        │
   │      /                      │        │
   │   /     Arithmetic          │        │
   │ /       Intensity           │        │
   └─────────────────────────────┴────────┘
          ops/byte

Your kernel's position tells you:
- Below roofline → Not hitting peak (optimization opportunity)
- Left of ridge point → Memory bound
- Right of ridge point → Compute bound
```

### Nsight Compute Command Line

```bash
# Basic profiling
ncu -o profile_output ./my_cuda_app

# Target specific kernel
ncu --kernel-name "myKernel" -o output ./app

# Collect specific metrics
ncu --metrics \
    sm__throughput.avg.pct_of_peak_sustained_elapsed,\
    dram__throughput.avg.pct_of_peak_sustained_elapsed,\
    sm__warps_active.avg.pct_of_peak_sustained_active \
    ./app

# Full analysis (slower but comprehensive)
ncu --set full -o full_analysis ./app
```

---

## 5.2 Resource Pressure Diagnostics

### Register Spilling Detection

```bash
# Check register usage at compile time
nvcc -Xptxas -v my_kernel.cu 2>&1 | grep "registers"
# Output: ptxas info: Used 64 registers, 0 bytes smem, ...

# If you see "spill stores" or "spill loads", you're spilling!
# Output: ptxas info: 8 bytes spill stores, 12 bytes spill loads
```

### Controlling Register Usage

```cuda
// Method 1: Launch bounds hint
__global__ __launch_bounds__(256, 4)  // max 256 threads, min 4 blocks per SM
void my_kernel() {
    // Compiler will try to limit registers to allow 4 blocks
}

// Method 2: Compiler flag
// nvcc --maxrregcount=32 my_kernel.cu

// Method 3: #pragma unroll control
#pragma unroll 4  // Instead of full unroll, limit register pressure
for (int i = 0; i < N; i++) { ... }
```

### Local Memory (Slow Spill Storage)

```cuda
// Local memory looks like registers in code but lives in global memory!
// Arrays that can't be indexed at compile time → local memory

// THIS GOES TO LOCAL MEMORY (bad):
int arr[10];
arr[variable_index] = x;  // Index not known at compile time

// THIS STAYS IN REGISTERS (good):
int arr[10];
arr[3] = x;  // Constant index → compiler can use registers

// To check local memory usage:
// nvcc -Xptxas -v → look for "lmem" (local memory)
```

### Instruction Cache Misses

```cuda
// Large kernels or many divergent paths → instruction cache pressure
// Symptoms: Low IPC despite low memory stalls

// SOLUTIONS:
// 1. Break into smaller kernels
// 2. Reduce code duplication (inline functions can bloat code)
// 3. Use __forceinline__ sparingly
// 4. Move cold paths to separate functions with __noinline__

__noinline__ __device__ void rare_error_handler(...) {
    // This code rarely executes, don't pollute I-cache
}
```

---

## 5.3 Debugging Strategies

### Race Condition Detection

```bash
# cuda-memcheck (older) / compute-sanitizer (newer)
compute-sanitizer --tool racecheck ./my_app

# Output shows:
# - Shared memory races
# - Global memory races
# - Hazard type (WAW, RAW, WAR)
```

### Out-of-Bounds Access

```bash
compute-sanitizer --tool memcheck ./my_app

# Detects:
# - Global memory out-of-bounds
# - Shared memory out-of-bounds
# - Misaligned accesses
# - Use of uninitialized memory
```

### Printf Debugging (Last Resort)

```cuda
// Use sparingly! Printf from GPU is SLOW and serializing

__global__ void debug_kernel(float* data) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    // Only print from specific threads to avoid flood
    if (idx == 0 || (idx == blockDim.x - 1 && blockIdx.x == 0)) {
        printf("Thread %d, Block %d: data = %f\n", 
               threadIdx.x, blockIdx.x, data[idx]);
    }
}
```

### ⚠️ Pitfall: Silent Kernel Failures

```cuda
// Kernels fail SILENTLY by default!

kernel<<<grid, block>>>(data);
// If this fails, execution continues with garbage

// ALWAYS check for errors:
kernel<<<grid, block>>>(data);
cudaError_t err = cudaGetLastError();
if (err != cudaSuccess) {
    printf("Kernel launch failed: %s\n", cudaGetErrorString(err));
}

// Or use this macro:
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

CUDA_CHECK(cudaMemcpy(...));
```

---

# Pillar 6: PTX/SASS Analysis & Compiler Interaction

## 6.1 The Compilation Pipeline

### Understanding the Layers

```
CUDA C++ Source
      │
      ▼ (nvcc frontend)
    PTX (Parallel Thread Execution)
      │  - Virtual ISA
      │  - Unlimited virtual registers
      │  - Architecture-independent
      ▼ (ptxas)
    SASS (Shader Assembly)
      │  - Native machine code
      │  - Physical registers
      │  - Architecture-specific
      ▼
  Binary (cubin/fatbin)
```

### Extracting Intermediate Representations

```bash
# Generate PTX (virtual ISA)
nvcc -ptx kernel.cu -o kernel.ptx

# Generate SASS (native assembly) from compiled binary
cuobjdump -sass kernel.o

# Generate both PTX and SASS with source correlation
nvcc -lineinfo -ptx kernel.cu
cuobjdump -sass -source kernel.o

# See all compiler decisions
nvcc -Xptxas -v kernel.cu 2>&1
# Output:
# ptxas info: Compiling entry function '_Z8myKernelPfS_i'
# ptxas info: Used 32 registers, 4096 bytes smem, 0 bytes cmem[0]
```

---

## 6.2 PTX Fundamentals

### Virtual Register Model

```ptx
// PTX uses unlimited virtual registers
// Compiler (ptxas) maps these to physical registers

.reg .f32 %f<100>;    // Declare 100 float registers
.reg .pred %p<10>;    // Declare 10 predicate registers
.reg .b32 %r<50>;     // Declare 50 32-bit registers

// Actual usage
ld.global.f32 %f1, [%rd1];
add.f32 %f2, %f1, %f3;
st.global.f32 [%rd2], %f2;
```

### Memory Space Qualifiers

```ptx
// Global memory (device DRAM)
ld.global.f32 %f1, [%rd1];

// Shared memory (on-chip, per-block)
ld.shared.f32 %f2, [%r1];

// Local memory (per-thread, but in DRAM - slow!)
ld.local.f32 %f3, [%r2];

// Constant memory (cached, broadcast)
ld.const.f32 %f4, [const_data];

// Parameter memory (kernel arguments)
ld.param.f32 %f5, [param0];
```

### Predication vs. Branching

```ptx
// BRANCHING: Divergent path
@%p1 bra LABEL1;      // If p1, jump to LABEL1
    // ... false path ...
    bra LABEL2;
LABEL1:
    // ... true path ...
LABEL2:

// PREDICATION: No divergence, both paths execute
// Instruction only commits if predicate is true
@%p1 add.f32 %f1, %f2, %f3;   // Only executes if p1 is true
@!%p1 sub.f32 %f1, %f2, %f3;  // Only executes if p1 is false
```

---

## 6.3 SASS Analysis

### Instruction Format

```sass
// SASS instructions have this general format:
/*ADDR*/  /*PRED*/ OPCODE.MODIFIER DEST, SRC1, SRC2;

// Example:
/*0090*/  @P0 FFMA R4, R2, R3, R4;
//  │      │   │    │    │   │   └── Source 3 (accumulator)
//  │      │   │    │    │   └────── Source 2
//  │      │   │    │    └────────── Source 1
//  │      │   │    └─────────────── Destination register
//  │      │   └──────────────────── Fused Multiply-Add (Float)
//  │      └──────────────────────── Predicate (execute if P0 true)
//  └─────────────────────────────── Instruction address
```

### Key SASS Instructions to Recognize

```sass
// Memory Operations
LDG.E.128 R4, [R2];          // Load Global, 128-bit (float4)
STG.E.128 [R2], R4;          // Store Global, 128-bit
LDS.128 R4, [R2];            // Load Shared, 128-bit
STS.128 [R2], R4;            // Store Shared, 128-bit

// Compute Operations  
FFMA R4, R2, R3, R4;         // Fused Multiply-Add: R4 = R2*R3 + R4
FADD R4, R2, R3;             // Float Add
FMUL R4, R2, R3;             // Float Multiply

// Control Flow
BRA 0x100;                   // Branch (unconditional)
@P0 BRA 0x100;               // Branch if P0
SYNC;                        // Warp synchronization
BAR.SYNC 0;                  // Block barrier (__syncthreads)

// Warp Operations (Volta+)
SHFL.IDX R4, R2, R3, 0x1f;   // Warp shuffle
VOTE.ALL P0, PT, P1;         // Warp vote
```

### Identifying Performance Issues in SASS

```sass
// PROBLEM: Register spilling (look for local memory)
STL [R1], R4;                // Store Local - SPILL!
LDL R4, [R1];                // Load Local - SPILL!

// PROBLEM: Uncoalesced access (multiple memory ops for same request)
LDG.E R4, [R2];              // Load 1
LDG.E R5, [R2+0x4];          // Load 2  (should be single LDG.E.64)

// PROBLEM: Bank conflicts (look for LDS with stride patterns)
LDS R4, [R2];
LDS R5, [R2+0x80];           // Same bank if stride = 128 bytes!

// GOOD: Instruction-level parallelism (independent operations)
LDG.E R4, [R2];              // Load 1
LDG.E R5, [R6];              // Load 2 (independent, can overlap)
FFMA R8, R10, R11, R12;      // Compute (can execute during loads)
```

---

## 6.4 Compiler Behavior & Control

### Influencing Register Allocation

```cuda
// __launch_bounds__ tells compiler expected occupancy
__global__ __launch_bounds__(256, 4)  // 256 threads/block, 4 blocks/SM
void kernel() {
    // Compiler targets 256*4 = 1024 threads per SM
    // With 65536 regs/SM: 65536/1024 = 64 regs/thread max
}

// Explicit register limit (can cause spilling!)
// nvcc --maxrregcount=32 kernel.cu
```

### Controlling Unrolling

```cuda
// Full unroll (increases register pressure, code size)
#pragma unroll
for (int i = 0; i < 8; i++) { ... }

// Partial unroll (balance between ILP and pressure)
#pragma unroll 4
for (int i = 0; i < N; i++) { ... }

// No unroll (minimize code size)
#pragma unroll 1
for (int i = 0; i < N; i++) { ... }
```

### Inlining Control

```cuda
// Force inline (may bloat code)
__forceinline__ __device__ float helper(float x) { ... }

// Prevent inline (reduce I-cache pressure for cold paths)
__noinline__ __device__ void error_handler() { ... }
```

### ⚠️ Pitfall: Compiler Reordering Memory Operations

```cuda
// You write:
data[idx] = value;
__threadfence();
flag = 1;

// Compiler MIGHT reorder (without volatile):
flag = 1;              // Moved up!
data[idx] = value;
__threadfence();       // Now useless

// SOLUTION: Use volatile for synchronization variables
volatile int* flag_ptr = &flag;
```

---

## 6.5 Reverse-Engineering Compiler Decisions

### Methodology

```bash
# Step 1: Compile with debug info
nvcc -G -lineinfo kernel.cu -o kernel

# Step 2: Extract SASS with source correlation
cuobjdump -sass -source kernel

# Step 3: Look for:
# - Register count (does it match expectations?)
# - Spill operations (STL/LDL)
# - Memory operation width (LDG.E vs LDG.E.128)
# - Branch vs predication
# - Unroll factor
```

### Example Analysis

```cuda
// Source code
__global__ void vectorAdd(float* a, float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}
```

```sass
// Compiled SASS (simplified)
/*0000*/  MOV R1, c[0x0][0x28];           // Load blockDim.x
/*0010*/  S2R R0, SR_CTAID.X;             // blockIdx.x
/*0020*/  S2R R3, SR_TID.X;               // threadIdx.x
/*0030*/  IMAD R0, R0, R1, R3;            // idx = blockIdx.x * blockDim.x + threadIdx.x
/*0040*/  ISETP.GE.AND P0, PT, R0, c[0x0][0x170], PT;  // idx >= n?
/*0050*/  @P0 EXIT;                       // Early exit if out of bounds
/*0060*/  SHL R2, R0, 0x2;                // idx * 4 (byte offset)
/*0070*/  IADD R4, R2, c[0x0][0x160];     // a + offset
/*0080*/  IADD R6, R2, c[0x0][0x168];     // b + offset
/*0090*/  LDG.E R4, [R4];                 // Load a[idx]
/*00a0*/  LDG.E R5, [R6];                 // Load b[idx]
/*00b0*/  IADD R2, R2, c[0x0][0x158];     // c + offset
/*00c0*/  FADD R4, R4, R5;                // a[idx] + b[idx]
/*00d0*/  STG.E [R2], R4;                 // Store c[idx]
/*00e0*/  EXIT;
```

**Analysis**:
- Uses 7 registers (R0-R6) - efficient
- No spilling (no STL/LDL)
- Scalar loads (LDG.E) - could be vectorized for better bandwidth
- Clean predicated exit - no warp divergence for boundary check

---

# Pillar 7: Kernel Fusion Strategies

## 7.1 The Fusion Imperative

### The GPU-Mindset Translation

| CPU Thinking | GPU Thinking |
|--------------|--------------|
| Function calls are cheap | Kernel launches have 5-10µs overhead each |
| Memory hierarchy handles intermediates | Global memory round-trips dominate runtime |
| Compilers auto-optimize across functions | Kernel boundaries are optimization barriers |

### The Mathematics of Fusion

```
Unfused (3 kernels):
- Memory traffic: 3×N reads + 3×N writes = 6×N×sizeof(float)
- Launch overhead: 3 × 5µs = 15µs

Fused (1 kernel):
- Memory traffic: N reads + N writes = 2×N×sizeof(float)
- Launch overhead: 1 × 5µs = 5µs

Savings: 67% bandwidth reduction + 67% launch overhead reduction
```

---

## 7.2 Vertical Fusion (Pipeline Fusion)

### Pattern: Sequential Operations

```cuda
// UNFUSED: Each kernel reads from and writes to global memory
__global__ void relu(float* in, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = fmaxf(0, in[idx]);
}

__global__ void add(float* a, float* b, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] + b[idx];
}

__global__ void scale(float* in, float* out, float s, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = in[idx] * s;
}

// Usage: 3 kernel launches, 3 global memory round-trips
relu<<<grid, block>>>(x, tmp1, n);
add<<<grid, block>>>(tmp1, bias, tmp2, n);
scale<<<grid, block>>>(tmp2, out, 0.5f, n);
```

```cuda
// FUSED: Single kernel, single memory round-trip
__global__ void fused_relu_add_scale(
    float* x, float* bias, float* out, float s, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = x[idx];
        val = fmaxf(0, val);           // ReLU
        val = val + bias[idx];         // Add
        val = val * s;                 // Scale
        out[idx] = val;
    }
}
```

### When Vertical Fusion Helps

- **Element-wise operations**: Each output depends on inputs at same index
- **Low arithmetic intensity**: Memory bandwidth is the bottleneck
- **Sequential dependencies**: B needs A's output, C needs B's output

### When Vertical Fusion Hurts

- **Register pressure explosion**: Too many temporaries live simultaneously
- **Divergent control flow**: Different operations have different conditionals
- **Reduced parallelism**: Fusion might reduce block count

---

## 7.3 Horizontal Fusion (Width Fusion)

### Pattern: Independent Operations

```cuda
// UNFUSED: Two independent kernels, two launches
__global__ void process_A(float* a, float* out_a, int n) { ... }
__global__ void process_B(float* b, float* out_b, int n) { ... }

// Usage: 2 launches, but kernels might not fill GPU
process_A<<<grid_a, block>>>(a, out_a, n_a);
process_B<<<grid_b, block>>>(b, out_b, n_b);
```

```cuda
// FUSED: Single kernel handles both, better occupancy
__global__ void fused_process_AB(
    float* a, float* out_a, int n_a,
    float* b, float* out_b, int n_b
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // First half of blocks process A
    if (blockIdx.x < gridDim.x / 2) {
        if (idx < n_a) {
            out_a[idx] = process_element_A(a[idx]);
        }
    }
    // Second half process B  
    else {
        int b_idx = idx - (gridDim.x / 2) * blockDim.x;
        if (b_idx < n_b) {
            out_b[b_idx] = process_element_B(b[b_idx]);
        }
    }
}
```

### When Horizontal Fusion Helps

- **Small kernels**: Neither alone saturates the GPU
- **Similar resource requirements**: Both need similar registers/shared memory
- **Independent work**: No data dependencies between them

---

## 7.4 Tiled Fusion with Shared Memory

### Pattern: Operations with Data Reuse

```cuda
// CONCEPT: Fuse operations that share data through shared memory
// Example: Matrix multiply followed by bias add and activation

__global__ void fused_matmul_bias_relu(
    float* A, float* B, float* bias, float* C,
    int M, int N, int K
) {
    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];
    
    float sum = 0.0f;
    
    // Tiled matrix multiply
    for (int t = 0; t < K; t += TILE_SIZE) {
        // Load tiles...
        tileA[ty][tx] = A[row * K + t + tx];
        tileB[ty][tx] = B[(t + ty) * N + col];
        __syncthreads();
        
        // Compute partial dot product
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += tileA[ty][k] * tileB[k][tx];
        }
        __syncthreads();
    }
    
    // FUSED: Bias add and ReLU happen in registers
    // No extra global memory traffic!
    sum += bias[col];
    sum = fmaxf(0, sum);
    
    C[row * N + col] = sum;
}
```

---

## 7.5 Automatic Fusion Considerations

### Framework-Level Fusion (PyTorch, TensorFlow)

```python
# PyTorch 2.0+ automatic fusion
@torch.compile
def model(x):
    x = F.relu(x)
    x = x + bias
    x = x * scale
    return x

# torch.compile will fuse these into a single kernel
```

### When Manual Fusion Beats Automatic

- **Complex access patterns**: Frameworks may not recognize reuse opportunities
- **Domain-specific knowledge**: You know the data characteristics
- **Precision requirements**: Control over intermediate precision

### ⚠️ Pitfall: Over-Fusion

```cuda
// TOO MUCH FUSION: Register pressure kills occupancy
__global__ void mega_fused_kernel(...) {
    float r1, r2, r3, r4, r5, r6, r7, r8;  // Need all these live
    float r9, r10, r11, r12, r13, r14, r15, r16;
    // ... 50 more registers ...
    
    // Result: Spilling to local memory, worse than unfused!
}

// SOLUTION: Profile register usage, split if occupancy drops too low
```

---

# Pillar 8: Warp Specialization

## 8.1 The Concept

### Beyond Uniform Execution

Traditional GPU programming assumes all threads do the same work. Warp specialization breaks this assumption: different warps within a block play different roles.

```
Traditional:
┌─────────────────────────────────────────────────┐
│ All warps: Load → Compute → Store               │
└─────────────────────────────────────────────────┘

Warp Specialized:
┌─────────────────────────────────────────────────┐
│ Warp 0-3: Load data (producers)                 │
│ Warp 4-7: Compute on loaded data (consumers)    │
│           ↕ Communicate via shared memory       │
└─────────────────────────────────────────────────┘
```

### Why Specialize?

- **Asymmetric resource needs**: Loading needs memory bandwidth, computing needs ALUs
- **Pipeline overlap**: Producers load next tile while consumers process current
- **Reduced synchronization**: Warps don't need full-block barriers

---

## 8.2 Producer-Consumer Pattern

### Basic Structure

```cuda
__global__ void warp_specialized_kernel(float* input, float* output, int n) {
    __shared__ float buffer[2][TILE_SIZE];  // Double buffer
    __shared__ int ready[2];                 // Signaling flags
    
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int num_warps = blockDim.x / 32;
    
    // Initialize flags
    if (threadIdx.x < 2) ready[threadIdx.x] = 0;
    __syncthreads();
    
    // PRODUCER WARPS (first half)
    if (warp_id < num_warps / 2) {
        for (int tile = warp_id; tile < num_tiles; tile += num_warps / 2) {
            int buf_idx = tile % 2;
            
            // Wait for consumers to finish with this buffer
            while (atomicAdd(&ready[buf_idx], 0) != 0) {}
            
            // Load tile to shared memory
            load_tile(buffer[buf_idx], input, tile, lane_id);
            __threadfence_block();
            
            // Signal consumers
            if (lane_id == 0) atomicExch(&ready[buf_idx], 1);
        }
    }
    // CONSUMER WARPS (second half)
    else {
        int consumer_id = warp_id - num_warps / 2;
        
        for (int tile = consumer_id; tile < num_tiles; tile += num_warps / 2) {
            int buf_idx = tile % 2;
            
            // Wait for producers to fill this buffer
            while (atomicAdd(&ready[buf_idx], 0) != 1) {}
            __threadfence_block();
            
            // Process tile
            process_tile(buffer[buf_idx], output, tile, lane_id);
            
            // Signal producers
            if (lane_id == 0) atomicExch(&ready[buf_idx], 0);
        }
    }
}
```

---

## 8.3 Named Barriers (Hopper)

### Efficient Warp-Group Synchronization

```cuda
// Hopper introduces named barriers for fine-grained sync
#include <cuda/barrier>

__global__ void hopper_specialized_kernel(...) {
    // Create barrier for producer-consumer sync
    __shared__ cuda::barrier<cuda::thread_scope_block> producer_barrier;
    __shared__ cuda::barrier<cuda::thread_scope_block> consumer_barrier;
    
    int warp_id = threadIdx.x / 32;
    
    if (threadIdx.x == 0) {
        init(&producer_barrier, NUM_PRODUCER_THREADS);
        init(&consumer_barrier, NUM_CONSUMER_THREADS);
    }
    __syncthreads();
    
    if (warp_id < NUM_PRODUCER_WARPS) {
        // Producer work
        load_data(...);
        producer_barrier.arrive_and_wait();  // Signal consumers
    } else {
        // Consumer work
        producer_barrier.arrive_and_wait();  // Wait for producers
        process_data(...);
        consumer_barrier.arrive_and_wait();  // Signal ready for next iteration
    }
}
```

---

## 8.4 When to Use Warp Specialization

### Good Candidates

- **High memory bandwidth kernels**: Separate memory and compute to overlap
- **Complex pipelines**: Multiple stages with different resource requirements
- **Persistent kernels**: Long-running kernels that process streams of data

### Poor Candidates

- **Simple element-wise operations**: Overhead exceeds benefit
- **Uniform workloads**: No asymmetry to exploit
- **Short-running kernels**: Synchronization overhead dominates

### ⚠️ Pitfall: Load Imbalance Between Roles

```cuda
// PROBLEM: Producers finish before consumers
// Producers: 1000 cycles to load
// Consumers: 5000 cycles to compute
// Result: Producers idle 80% of the time!

// SOLUTION: Adjust warp allocation
// Use 2 producer warps, 6 consumer warps instead of 4/4
```

---

# Pillar 9: Dynamic Parallelism

## 9.1 The Concept

### Kernels Launching Kernels

```cuda
// Parent kernel launches child kernels from device code
__global__ void parent_kernel(Node* nodes, int root) {
    Node& node = nodes[root];
    
    if (needs_subdivision(node)) {
        // Launch child kernels for each sub-node
        for (int i = 0; i < node.num_children; i++) {
            child_kernel<<<1, 256>>>(nodes, node.children[i]);
        }
        cudaDeviceSynchronize();  // Wait for children
    }
    
    // Process this node after children complete
    process_node(node);
}
```

---

## 9.2 Use Cases

### Adaptive Refinement

```cuda
// Quadtree/Octree adaptive mesh refinement
__global__ void refine_cell(Cell* cells, int cell_idx, float threshold) {
    Cell& cell = cells[cell_idx];
    
    float error = compute_error(cell);
    
    if (error > threshold) {
        // Subdivide: create 4 children (quadtree)
        int child_base = allocate_children(cells);
        cell.children = child_base;
        
        // Launch refinement for each child
        for (int i = 0; i < 4; i++) {
            refine_cell<<<1, 256>>>(cells, child_base + i, threshold);
        }
        cudaDeviceSynchronize();
    }
    
    // Compute this cell's contribution
    cell.value = compute_cell_value(cell);
}
```

### Irregular Graph Traversal

```cuda
// BFS on irregular graph
__global__ void bfs_level(Graph* g, int* frontier, int* next_frontier,
                          int frontier_size, int* next_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < frontier_size) {
        int node = frontier[idx];
        int degree = g->degree[node];
        
        // High-degree nodes get their own kernel
        if (degree > 1000) {
            process_high_degree<<<(degree+255)/256, 256>>>(
                g, node, next_frontier, next_size
            );
        } else {
            // Low-degree nodes processed inline
            process_low_degree(g, node, next_frontier, next_size);
        }
    }
}
```

---

## 9.3 The Hidden Costs

### Launch Overhead

```cuda
// Device-side kernel launch: ~5-20µs overhead
// This is NOT free recursion!

// TERRIBLE: Launching one kernel per element
__global__ void bad_recursive(int* data, int n) {
    if (n == 1) {
        process_element(data[0]);
        return;
    }
    
    // Launch 2 children - OVERHEAD DISASTER
    bad_recursive<<<1, 1>>>(data, n/2);
    bad_recursive<<<1, 1>>>(data + n/2, n - n/2);
    cudaDeviceSynchronize();
}
// For n=1000000, this creates millions of launches!
```

### Memory Visibility

```cuda
// Parent and child have SEPARATE views of global memory

__global__ void parent() {
    data[0] = 42;
    // Child might NOT see this write yet!
    child<<<1, 1>>>();
    cudaDeviceSynchronize();
}

__global__ void child() {
    int x = data[0];  // Might read stale value!
}

// SOLUTION: Explicit synchronization
__global__ void parent_correct() {
    data[0] = 42;
    __threadfence();  // Ensure visibility
    child<<<1, 1>>>();
    cudaDeviceSynchronize();
}
```

### Nesting Depth Limits

```cuda
// Default max depth: 24 levels
// Can be configured:
cudaDeviceSetLimit(cudaLimitDevRuntimeSyncDepth, 10);

// Exceeding depth causes launch failure!
```

---

## 9.4 When to Avoid Dynamic Parallelism

### Usually Better Alternatives

| Scenario | Dynamic Parallelism | Better Alternative |
|----------|--------------------|--------------------|
| Fixed recursion depth | Kernel per level | Single kernel with loop |
| Irregular work | Child per work unit | Persistent threads + queue |
| Tree traversal | Child per node | Stackless traversal |
| Small work items | Many tiny children | Batch work, single kernel |

### ⚠️ Pitfall: Using DP When Flattening Works

```cuda
// WRONG: Dynamic parallelism for parallel-for
__global__ void outer(float* data, int n) {
    for (int i = threadIdx.x; i < num_chunks; i += blockDim.x) {
        process_chunk<<<1, 256>>>(data + i * CHUNK_SIZE);  // NO!
    }
}

// CORRECT: Single kernel with proper indexing
__global__ void flat(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) process_element(data[idx]);
}
```

---

# Pillar 10: Multi-GPU & Distributed GPU Programming

## 10.1 Topology Awareness

### The Physical Reality

```
Multi-GPU System Topology:

┌─────────────┐     NVLink 4.0      ┌─────────────┐
│   GPU 0     │◄──────────────────►│   GPU 1     │
│   (A100)    │    900 GB/s         │   (A100)    │
└──────┬──────┘                     └──────┬──────┘
       │ PCIe 4.0 x16                      │
       │ 32 GB/s                           │
       ▼                                   ▼
┌──────────────────────────────────────────────────┐
│                 CPU (Host)                       │
│              PCIe Root Complex                   │
└──────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────┐
│           Network (InfiniBand HDR)               │
│              200 Gb/s per GPU                    │
└──────────────────────────────────────────────────┘
```

### Querying Topology

```cuda
// Check peer access capability
int can_access;
cudaDeviceCanAccessPeer(&can_access, gpu_0, gpu_1);

// Enable peer access (allows direct GPU-to-GPU transfers)
cudaSetDevice(gpu_0);
cudaDeviceEnablePeerAccess(gpu_1, 0);

cudaSetDevice(gpu_1);
cudaDeviceEnablePeerAccess(gpu_0, 0);

// Check connection type
cudaDeviceP2PAttr attr;
cudaDeviceGetP2PAttribute(&attr, cudaDevP2PAttrPerformanceRank, gpu_0, gpu_1);
// Higher rank = faster connection (NVLink > PCIe)
```

---

## 10.2 Data Transfer Strategies

### Peer-to-Peer (P2P) Transfers

```cuda
// Direct GPU-to-GPU copy (requires peer access enabled)
cudaMemcpyPeer(dst_ptr, dst_device, src_ptr, src_device, size);

// Async version with streams
cudaMemcpyPeerAsync(dst_ptr, dst_device, src_ptr, src_device, size, stream);

// Direct access from kernel (slower but simpler)
__global__ void kernel_on_gpu0(float* data_on_gpu1) {
    // Can directly read/write data_on_gpu1
    // But each access goes over NVLink/PCIe!
    float val = data_on_gpu1[idx];  // Remote access
}
```

### Staged Transfers (CPU as Intermediary)

```cuda
// When P2P not available, stage through host
// GPU0 → Host → GPU1

cudaSetDevice(gpu_0);
cudaMemcpyAsync(host_buffer, gpu0_data, size, cudaMemcpyDeviceToHost, stream0);
cudaEventRecord(event, stream0);

cudaSetDevice(gpu_1);
cudaStreamWaitEvent(stream1, event);
cudaMemcpyAsync(gpu1_data, host_buffer, size, cudaMemcpyHostToDevice, stream1);

// host_buffer MUST be pinned memory for async!
cudaMallocHost(&host_buffer, size);
```

---

## 10.3 NCCL: Collective Communication

### Overview

NCCL (NVIDIA Collective Communications Library) provides optimized multi-GPU collective operations.

```cuda
#include <nccl.h>

// Initialize communicator for 4 GPUs
ncclComm_t comms[4];
int devices[4] = {0, 1, 2, 3};
ncclCommInitAll(comms, 4, devices);

// AllReduce: Sum across all GPUs, result on all GPUs
for (int i = 0; i < 4; i++) {
    cudaSetDevice(i);
    ncclAllReduce(
        send_buffs[i],      // Input on this GPU
        recv_buffs[i],      // Output on this GPU
        count,              // Number of elements
        ncclFloat,          // Data type
        ncclSum,            // Reduction operation
        comms[i],           // Communicator for this GPU
        streams[i]          // Stream
    );
}

// Synchronize all streams
for (int i = 0; i < 4; i++) {
    cudaSetDevice(i);
    cudaStreamSynchronize(streams[i]);
}
```

### Common Collectives

| Operation | Description | Use Case |
|-----------|-------------|----------|
| `AllReduce` | Reduce + broadcast result to all | Gradient averaging |
| `Broadcast` | Send from one to all | Parameter distribution |
| `AllGather` | Gather from all, result on all | Embedding lookup |
| `ReduceScatter` | Reduce + scatter result | Distributed batch norm |
| `Send/Recv` | Point-to-point | Pipeline parallelism |

---

## 10.4 GPU Direct RDMA

### Bypassing CPU for Network Transfers

```
Traditional Path:
GPU → PCIe → CPU Memory → Network Adapter → Network

GPU Direct RDMA:
GPU → NVLink/PCIe → Network Adapter → Network
     (CPU bypassed!)
```

### Setup Requirements

```cuda
// Register GPU memory for RDMA
cudaMalloc(&gpu_buffer, size);
cudaPointerAttributes attrs;
cudaPointerGetAttributes(&attrs, gpu_buffer);

// Use with MPI (CUDA-aware MPI required)
MPI_Send(gpu_buffer, count, MPI_FLOAT, dest, tag, comm);
// Data sent directly from GPU!
```

---

## 10.5 Multi-GPU Patterns

### Data Parallelism

```cuda
// Same model on each GPU, different data batches
void train_step(float* gradients, int num_gpus) {
    // 1. Each GPU computes gradients on its batch
    for (int i = 0; i < num_gpus; i++) {
        cudaSetDevice(i);
        compute_gradients<<<grid, block, 0, streams[i]>>>(
            models[i], batches[i], local_grads[i]
        );
    }
    
    // 2. AllReduce gradients (NCCL handles ring/tree topology)
    ncclGroupStart();
    for (int i = 0; i < num_gpus; i++) {
        ncclAllReduce(local_grads[i], global_grads[i], 
                      grad_count, ncclFloat, ncclSum, comms[i], streams[i]);
    }
    ncclGroupEnd();
    
    // 3. Each GPU applies averaged gradients
    for (int i = 0; i < num_gpus; i++) {
        cudaSetDevice(i);
        apply_gradients<<<grid, block, 0, streams[i]>>>(
            models[i], global_grads[i]
        );
    }
}
```

### Model Parallelism (Pipeline)

```cuda
// Different layers on different GPUs
// GPU0: Layers 1-3
// GPU1: Layers 4-6
// GPU2: Layers 7-9

void forward_pipeline(float* input) {
    // Stage 1: GPU0 processes layers 1-3
    cudaSetDevice(0);
    layers_1_3<<<...>>>(input, activations_3);
    
    // Transfer activations to GPU1
    cudaMemcpyPeerAsync(gpu1_input, 1, activations_3, 0, size, stream);
    
    // Stage 2: GPU1 processes layers 4-6
    cudaSetDevice(1);
    layers_4_6<<<...>>>(gpu1_input, activations_6);
    
    // Transfer to GPU2...
}
```

### ⚠️ Pitfall: Synchronization Overhead

```cuda
// WRONG: Synchronizing after every transfer
for (int i = 0; i < iterations; i++) {
    cudaMemcpyPeerAsync(...);
    cudaDeviceSynchronize();  // Kills pipelining!
    kernel<<<...>>>();
    cudaDeviceSynchronize();  // More stalls!
}

// CORRECT: Use events for minimal synchronization
cudaEvent_t transfer_done;
cudaEventCreate(&transfer_done);

cudaMemcpyPeerAsync(..., stream);
cudaEventRecord(transfer_done, stream);

// On receiving GPU, wait only in stream
cudaStreamWaitEvent(compute_stream, transfer_done, 0);
kernel<<<..., compute_stream>>>();
```

---

# Pillar 11: Architecture-Specific Deep Dives

## 11.1 Ampere Architecture (SM80/SM86)

### Key Features

| Feature | Specification | Impact |
|---------|---------------|--------|
| L1 Cache | 192 KB per SM (configurable) | Larger working sets in cache |
| L2 Cache | Up to 40 MB | Cross-SM data sharing |
| Memory | HBM2e, 1.5-2 TB/s | Higher bandwidth ceiling |
| Tensor Cores | 3rd gen, TF32/BF16 | 2x throughput vs. Volta |
| Async Copy | `cuda::memcpy_async` | True overlap of copy and compute |

### Ampere-Specific Optimizations

```cuda
// 1. L2 Cache Residency Control
cudaStreamAttrValue attr;
attr.accessPolicyWindow.base_ptr = (void*)frequently_accessed;
attr.accessPolicyWindow.num_bytes = size;
attr.accessPolicyWindow.hitRatio = 1.0f;
attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);

// 2. TF32 for Training (19-bit precision, good for gradients)
cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH);

// 3. Async Copy to Shared Memory
#include <cuda/pipeline>
__shared__ float smem[256];
cuda::memcpy_async(smem, global_ptr, sizeof(float) * 256, pipe);
```

---

## 11.2 Hopper Architecture (SM90)

### Revolutionary Features

| Feature | Specification | Impact |
|---------|---------------|--------|
| Thread Block Clusters | Up to 16 blocks | Cross-block shared memory |
| TMA | Tensor Memory Accelerator | Hardware-managed tensor copies |
| DPX Instructions | Dynamic programming | 7x speedup for DP algorithms |
| FP8 Tensor Cores | E4M3/E5M2 formats | 2x throughput vs. FP16 |
| Distributed Shared Memory | 228 KB accessible across cluster | Larger tile sizes |

### Thread Block Clusters

```cuda
// Cluster: Group of cooperating thread blocks
// Can access each other's shared memory!

__cluster_dims__(2, 2, 1)  // 2x2 cluster of blocks
__global__ void cluster_kernel(float* data) {
    // Get cluster info
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    
    // Distributed shared memory: access other blocks' shared memory
    __shared__ float local_smem[256];
    
    // Get pointer to neighbor block's shared memory
    unsigned int neighbor_rank = (cluster.block_rank() + 1) % cluster.num_blocks();
    float* neighbor_smem = cluster.map_shared_rank(local_smem, neighbor_rank);
    
    // Can now read/write neighbor_smem!
    float val = neighbor_smem[threadIdx.x];
}
```

### Tensor Memory Accelerator (TMA)

```cuda
// TMA: Hardware unit for async tensor copies
// Handles address generation, bounds checking, format conversion

#include <cuda/barrier>

__global__ void tma_kernel(const __grid_constant__ CUtensorMap tensor_map) {
    __shared__ alignas(128) float smem[TILE_M][TILE_N];
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;
    
    if (threadIdx.x == 0) {
        init(&bar, blockDim.x);
        
        // TMA copy: ONE thread initiates, hardware does the rest
        uint64_t* mbar_ptr = (uint64_t*)&bar;
        cuda::memcpy_async(
            &smem[0][0],
            tensor_map,
            {blockIdx.x * TILE_M, blockIdx.y * TILE_N},  // Coordinates
            mbar_ptr
        );
    }
    __syncthreads();
    
    bar.arrive_and_wait();  // Efficient barrier with TMA completion
    
    // smem now contains the tile
}
```

### DPX Instructions

```cuda
// Hardware acceleration for dynamic programming primitives
// Smith-Waterman, Needleman-Wunsch, Viterbi, etc.

// Example: Accelerated max and add (common in DP)
__device__ int dp_step(int diag, int up, int left, int match_score) {
    // DPX instruction: computes max of 3 values + adds
    return __viaddmax_s32(diag + match_score, up - GAP, left - GAP);
}
```

---

## 11.3 Cross-Architecture Compatibility

### Version Detection

```cuda
// Compile-time architecture detection
#if __CUDA_ARCH__ >= 900
    // Hopper-specific code
    #define USE_TMA 1
    #define USE_CLUSTERS 1
#elif __CUDA_ARCH__ >= 800
    // Ampere-specific code
    #define USE_ASYNC_COPY 1
#elif __CUDA_ARCH__ >= 700
    // Volta-specific code
    #define USE_TENSOR_CORES 1
#endif

// Runtime detection
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, 0);
int sm_version = prop.major * 10 + prop.minor;

if (sm_version >= 90) {
    // Use Hopper features
} else if (sm_version >= 80) {
    // Use Ampere features
}
```

### Fat Binary Compilation

```bash
# Compile for multiple architectures
nvcc -gencode arch=compute_80,code=sm_80 \  # Ampere
     -gencode arch=compute_90,code=sm_90 \  # Hopper
     -gencode arch=compute_90,code=compute_90 \  # PTX for future
     kernel.cu -o kernel
```

---

# Summary: The 10 Commandments of GPU Performance

1. **Coalesce memory accesses**: Adjacent threads → Adjacent addresses
2. **Maximize occupancy OR ILP**: One or the other hides latency
3. **Avoid warp divergence**: Same instruction for all 32 threads
4. **Use shared memory wisely**: Eliminate bank conflicts, don't kill occupancy
5. **Prefer warp primitives**: Shuffles over shared memory for intra-warp communication
6. **Minimize synchronization**: Each `__syncthreads()` is a pipeline bubble
7. **Overlap compute and memory**: Async copies, double buffering, multiple streams
8. **Profile, don't guess**: Nsight Compute tells you the truth
9. **Think in warps, not threads**: The warp is the fundamental unit
10. **Balance work distribution**: Load imbalance wastes parallelism

---

# Recommended Study Sequence

```
Phase 1: Foundations (Weeks 1-4)
├── Pillar 1: Execution Model, Synchronization, Communication
├── Pillar 2: Memory Hierarchy & Data Movement
└── Pillar 5: Profiling, Bottlenecks, Debugging

Phase 2: Algorithms & Patterns (Weeks 5-8)
├── Pillar 3: Parallel Algorithmic Patterns & Data Structures
├── Pillar 7: Kernel Fusion Strategies
└── Pillar 8: Warp Specialization

Phase 3: Hardware & Async (Weeks 9-12)
├── Pillar 4: Hardware-Specific & Asynchronous Optimization
├── Pillar 9: Dynamic Parallelism
└── Pillar 11: Architecture-Specific Deep Dives

Phase 4: Advanced & Distributed (Weeks 13-16)
├── Pillar 6: PTX/SASS Analysis & Compiler Interaction
└── Pillar 10: Multi-GPU & Distributed GPU Programming
```

---

# Additional Resources

- **CUDA C++ Programming Guide**: The definitive reference
- **Nsight Compute Documentation**: Metric explanations
- **GTC Presentations**: "CUDA Optimization" sessions (annual updates)
- **GPU Gems 3, Chapter 39**: Parallel Prefix Sum
- **"Programming Massively Parallel Processors"** by Kirk & Hwu
- **CUTLASS**: NVIDIA's template library for efficient GEMM
- **NCCL Documentation**: Multi-GPU collective operations

---

*This curriculum prioritizes understanding over syntax. You have the C++/CUDA syntax knowledge—what you need is the parallel mindset. Work through each section with an interactive profiler running. Measure everything. Trust the hardware counters, not your intuition.*
