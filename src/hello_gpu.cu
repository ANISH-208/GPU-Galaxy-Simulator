
#include <cstdio>
#include <cuda_runtime.h>

// GPU kernel
__global__ void helloGPU()
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    printf("Hello from GPU thread %d | Block %d\n",
           id, blockIdx.x);
}

int main()
{
    printf("Hello from CPU!\n\n");

    cudaDeviceProp prop;

    cudaError_t error = cudaGetDeviceProperties(&prop, 0);

    if (error != cudaSuccess)
    {
        printf("CUDA error: %s\n", cudaGetErrorString(error));
        return 1;
    }

    printf("GPU: %s\n", prop.name);
    printf("Compute capability: %d.%d\n", prop.major, prop.minor);
    printf("VRAM: %.2f GB\n",
           prop.totalGlobalMem / (1024.0 * 1024 * 1024));
    printf("Streaming multiprocessors: %d\n", prop.multiProcessorCount);
    printf("Maximum threads per block: %d\n\n", prop.maxThreadsPerBlock);

    // Launch 2 blocks, each containing 8 threads
    helloGPU<<<2, 8>>>();

    error = cudaGetLastError();

    if (error != cudaSuccess)
    {
        printf("Launch error: %s\n", cudaGetErrorString(error));
        return 1;
    }

    error = cudaDeviceSynchronize();

    if (error != cudaSuccess)
    {
        printf("Execution error: %s\n", cudaGetErrorString(error));
        return 1;
    }

    printf("\nGPU execution successful!\n");

    return 0;
}
