
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

// Check CUDA operations for errors
#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t err = (call);                                  \
    if (err != cudaSuccess) {                                 \
        fprintf(stderr, "CUDA error: %s at line %d\n",         \
                cudaGetErrorString(err), __LINE__);           \
        exit(EXIT_FAILURE);                                   \
    }                                                         \
} while (0)

// GPU kernel
__global__ void vectorAdd(
    const float* A,
    const float* B,
    float* C,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N)
    {
        C[i] = A[i] + B[i];
    }
}

int main()
{
    const int N = 1000000;
    const size_t bytes = N * sizeof(float);

    printf("GPU Vector Addition\n");
    printf("-------------------\n");
    printf("Elements: %d\n", N);

    // 1. Allocate CPU memory
    std::vector<float> h_A(N);
    std::vector<float> h_B(N);
    std::vector<float> h_C(N);

    // 2. Initialize input arrays
    for (int i = 0; i < N; i++)
    {
        h_A[i] = static_cast<float>(i);
        h_B[i] = static_cast<float>(i * 2);
    }

    // 3. Allocate GPU memory
    float *d_A, *d_B, *d_C;

    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    // 4. Copy inputs from CPU to GPU
    CUDA_CHECK(cudaMemcpy(
        d_A, h_A.data(), bytes,
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_B, h_B.data(), bytes,
        cudaMemcpyHostToDevice));

    // 5. Configure CUDA threads
    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;

    printf("Threads per block: %d\n", threads);
    printf("Number of blocks: %d\n", blocks);
    printf("Total threads: %d\n", blocks * threads);

    // Warm-up kernel
    vectorAdd<<<blocks, threads>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 6. Create GPU timing events
    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    // 7. Execute GPU kernel
    vectorAdd<<<blocks, threads>>>(d_A, d_B, d_C, N);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0;

    CUDA_CHECK(cudaEventElapsedTime(
        &milliseconds, start, stop));

    // 8. Copy result from GPU to CPU
    CUDA_CHECK(cudaMemcpy(
        h_C.data(), d_C, bytes,
        cudaMemcpyDeviceToHost));

    // 9. Verify every result
    int errors = 0;

    for (int i = 0; i < N; i++)
    {
        if (h_C[i] != h_A[i] + h_B[i])
        {
            errors++;
        }
    }

    printf("\nFirst 10 results:\n");

    for (int i = 0; i < 10; i++)
    {
        printf("%.0f + %.0f = %.0f\n",
               h_A[i], h_B[i], h_C[i]);
    }

    printf("\nGPU kernel time: %.6f ms\n",
           milliseconds);

    printf("Verification errors: %d\n", errors);

    printf("Result: %s\n",
           errors == 0 ? "PASSED" : "FAILED");

    // 10. Release GPU resources
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return errors == 0 ? 0 : 1;
}
