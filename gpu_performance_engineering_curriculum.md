# GPU Performance Engineering: Advanced Training Curriculum

> **Audience**: Proficient C99/C++ developer with CUDA syntax familiarity  
> **Goal**: Mental model transformation from sequential CPU to massively parallel GPU computation  
> **Approach**: Guided implementation with scaffolding—not complete solutions

---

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

# Practical Exercises

These exercises are designed to force the mental model shift. You'll need to think parallel-first, not sequential-first.

---

## Exercise 1: Histogram (Intermediate)

### Problem Statement

Implement a histogram kernel for 1 million 8-bit values (0-255) into 256 bins.

**Baseline (naive atomics)**: ~15 GB/s effective bandwidth due to atomic contention.

### Success Criteria

1. Achieve **>150 GB/s** effective bandwidth (10x improvement)
2. Handle any input size (not just powers of 2)
3. Results must be bit-exact with CPU reference

### Constraints

- Must use **shared memory privatization** (per-block histograms)
- Must use **warp-level aggregation** before atomics
- Must NOT have shared memory bank conflicts

### Scaffolding & Hints

```
Phase 1: Per-Warp Private Histograms
- Each warp maintains 256 bins in shared memory
- 8 warps × 256 bins × 4 bytes = 8 KB shared memory per block
- No atomics within warp (use warp shuffle to aggregate identical values)

Phase 2: Intra-Block Reduction
- Reduce 8 warp histograms → 1 block histogram
- Use parallel reduction pattern

Phase 3: Global Accumulation
- Each block atomicAdds its histogram to global result
- 256 atomics per block (acceptable)

Bank Conflict Avoidance:
- Interleave warp histograms: hist[warp_id + bin * NUM_WARPS]
- Or use padding: hist[warp_id][bin + (bin / 32)]
```

### Key Insight

The naive approach has 32 threads competing for potentially the same bin. With warp-level vote functions, you can count duplicates BEFORE the atomic, reducing contention by up to 32x.

---

## Exercise 2: Parallel Merge Sort (Advanced)

### Problem Statement

Implement GPU merge sort for 100 million 32-bit integers.

**Baseline (thrust::sort)**: ~450 M elements/second on modern GPU.

### Success Criteria

1. Achieve **>300 M elements/second** (within 70% of thrust)
2. Implement from scratch—no cuDNN, thrust, or CUB
3. Must handle non-power-of-2 sizes

### Constraints

- Must implement a **bitonic sort** for small tiles in shared memory
- Must implement **parallel merge** using binary search for large segments
- Must use **multiple streams** for concurrent operations

### Scaffolding & Hints

```
Stage 1: Small-Tile Sorting (shared memory)
- Load 1024-2048 elements into shared memory
- Use bitonic sort (no compare-exchange branches, just min/max)
- Bank-conflict-free indexing for butterfly pattern

Stage 2: Parallel Merge of Sorted Tiles
- Given two sorted sequences A[m] and B[n], merge to C[m+n]
- For each output position i in C:
  - Binary search to find split points in A and B
  - C[i] = min of candidates

Stage 3: Multi-Level Merge
- First merge: 1K + 1K → 2K (many parallel merges)
- Second merge: 2K + 2K → 4K
- Continue until single sorted array
- Use different streams for independent merges at each level

Optimization Targets:
- Bitonic sort: Fully utilize shared memory bandwidth
- Parallel merge: Coalesced writes to output
- Multi-level: Overlap computation across merge levels
```

### Key Insight

The merge phase is memory-bound. The binary search is compute-bound. Balance them by having the right granularity—too-fine binary searches waste compute; too-coarse wastes memory bandwidth on unneeded reads.

---

## Exercise 3: Sparse Matrix-Vector (SpMV) on Irregular Graph (Expert/Architect)

### Problem Statement

Implement SpMV for a **power-law graph** stored in CSR format. The graph has 10M vertices and 100M edges with highly skewed degree distribution (some vertices have 100,000+ neighbors, most have <10).

**Baseline (cuSPARSE)**: ~12 GFLOPS on this irregular structure.

### Success Criteria

1. Achieve **>15 GFLOPS** (exceed cuSPARSE on irregular data)
2. Achieve **>80% of theoretical peak bandwidth** for your access pattern
3. Demonstrate **<10% load imbalance** via profiling

### Constraints

- Must implement **warp-centric processing** (one warp per row)
- Must implement **load balancing** for high-degree vertices
- Must use **L2 cache persistence hints** for frequently accessed vector elements
- Must provide **Nsight Compute report** showing warp efficiency metrics

### Scaffolding & Hints

```
Challenge 1: Degree Skew
- Power-law: degree distribution follows Zipf's law
- Some rows have 100K non-zeros (one warp is overwhelmed)
- Some rows have 1 non-zero (31 threads idle)

Solution Approaches:

Approach A: Row Binning
- Pre-partition rows by degree:
  - Bin 1 (degree 1-32): One row per warp, threads handle elements
  - Bin 2 (degree 33-1024): Multiple warps per row
  - Bin 3 (degree 1024+): Entire block per row, parallel reduction
- Launch separate kernels per bin

Approach B: Merge-Based Distribution
- Treat all elements as a flat array
- Partition into equal chunks across all threads
- Each thread binary-searches to find its row boundaries
- Requires per-row atomic reduction

Challenge 2: Irregular Vector Access
- y[row] += A[row][col] * x[col]
- x[col] accesses are scattered (cache misses)

Solution:
- Sort columns within each row (improves cache hits)
- Use L2 persistence hints for x vector
- Consider storing x in texture memory (spatial locality cache)

Challenge 3: Output Reduction
- Multiple threads/warps contributing to same y[row]
- Atomics would serialize

Solution:
- Warp-level shuffle to aggregate before writing
- Use warp-aggregated atomics (one atomic per warp, not per thread)
```

### Key Insight

This problem has no single optimal solution. The expert approach is to **profile the input distribution** and select (or combine) algorithms accordingly. Your implementation should include:
1. A degree histogram analyzer
2. Algorithm selection based on distribution
3. Documented trade-offs in your design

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

# Recommended Implementation Sequence

```
Week 1-2: Pillar 1 (Execution Model)
├── Day 1-3: Warp shuffle exercises
├── Day 4-5: Synchronization experiments
└── Day 6-7: Occupancy vs. ILP benchmarks

Week 3-4: Pillar 2 (Memory Hierarchy)
├── Day 1-3: Coalescing and vectorization
├── Day 4-5: Shared memory tiling
└── Day 6-7: Cache experiments

Week 5-6: Pillar 3 (Algorithms) + Exercise 1
├── Day 1-3: Reduction evolution
├── Day 4-5: Histogram implementation
└── Day 6-7: Profile and optimize

Week 7-8: Pillar 4 (Async/Hardware) + Exercise 2
├── Day 1-3: Async copy experiments
├── Day 4-5: CUDA Graphs
└── Day 6-7: Merge sort implementation

Week 9-10: Pillar 5 (Profiling) + Exercise 3
├── Day 1-3: Nsight Compute deep dive
├── Day 4-7: SpMV implementation
└── Final: Profile, iterate, optimize
```

---

# Additional Resources

- CUDA C++ Programming Guide: The definitive reference
- Nsight Compute Documentation: Metric explanations
- GTC Presentations: "CUDA Optimization" sessions (annual updates)
- GPU Gems 3, Chapter 39: Parallel Prefix Sum
- "Programming Massively Parallel Processors" by Kirk & Hwu

---

*This curriculum prioritizes understanding over syntax. You have the C++/CUDA syntax knowledge—what you need is the parallel mindset. Work through each section with an interactive profiler running. Measure everything. Trust the hardware counters, not your intuition.*
