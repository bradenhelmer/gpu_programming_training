/*
 * pillar1.cu - Implementations for pillar 1 - Execution Model, Synchronization,
 * & Communication
 */
#include <cstdio>
#include <stdio.h>

// ==============================================================================
// 2.4: Warp-Level Inclusive Scan
// ==============================================================================

__device__ __forceinline__ float warp_inclusive_scan(float val) {
    const unsigned FULL_MASK = 0xFFFFFFFF;
    int lane_id = threadIdx.x % 32;

    for (int offset = 1; offset <= 16; offset <<= 1) {
        float received = __shfl_up_sync(FULL_MASK, val, offset);
        if (lane_id >= offset) {
            val += received;
        }
    }
    return val;
}

__global__ void warp_inclusive_scan_kernel(float *d_out, float *d_in) {
    int tid = threadIdx.x;

    // Each thread loads its value
    float val = d_in[tid];

    // Perform scan
    float result = warp_inclusive_scan(val);

    // Write back
    d_out[tid] = result;
}

void test_warp_inclusive_scan() {

    printf("Running Warp-Level Inclusive Scan Test...\n");

    const int N = 32;
    const int N_bytes = sizeof(float) * N;
    float h_in[N];
    float h_out[N];
    float h_expected[N];

    // Case 1: All ones, output should be [1, 2, 3, ..., 32]
    printf("Test Case 1: All ones\n");
    for (int i = 0; i < N; i++) {
        h_in[i] = 1.0f;
        h_expected[i] = (float)(i + 1); // Inclusive scan of all ones.
    }

    float *d_in, *d_out;
    cudaMalloc((void **)&d_in, N_bytes);
    cudaMalloc((void **)&d_out, N_bytes);
    cudaMemcpy(d_in, h_in, N_bytes, cudaMemcpyHostToDevice);

    // Launch exactly one warp
    warp_inclusive_scan_kernel<<<1, 32>>>(d_out, d_in);
    cudaMemcpy(h_out, d_out, N_bytes, cudaMemcpyDeviceToHost);

    // Verify
    bool passed = true;
    for (int i = 0; i < N; i++) {
        if (h_out[i] != h_expected[i]) {
            printf("  FAIL at lane %d: got %.1f, expected %.1f\n", i, h_out[i], h_expected[i]);
            passed = false;
        }
    }
    if (passed) {
        printf("  PASSED!\n");
    }

    // Case 2: Sequential values [1, 2, 3, ..., 32]
    // Expected output: [1, 3, 6, 10, 15, ...] (triangular numbers)
    printf("\nTest Case 2: Sequential values [1, 2, ..., 32]\n");
    for (int i = 0; i < N; i++) {
        h_in[i] = (float)(i + 1);
        h_expected[i] = (float)((i + 1) * (i + 2) / 2); // Sum of 1...(i+i)
    }

    cudaMemcpy(d_in, h_in, N_bytes, cudaMemcpyHostToDevice);

    // Launch exactly one warp
    warp_inclusive_scan_kernel<<<1, 32>>>(d_out, d_in);
    cudaMemcpy(h_out, d_out, N_bytes, cudaMemcpyDeviceToHost);

    passed = true;
    for (int i = 0; i < N; i++) {
        if (h_out[i] != h_expected[i]) {
            printf("  FAIL at lane %d: got %.1f, expected %.1f\n", i, h_out[i], h_expected[i]);
            passed = false;
        }
    }
    if (passed) {
        printf("  PASSED!\n");
    }

    cudaFree(d_out);
    cudaFree(d_in);
}

// ==============================================================================
// Main Test Invocation
// ==============================================================================

int main(void) {

    printf("Running Pillar 1 tests...\n\n");
    test_warp_inclusive_scan();
    return 0;
}
