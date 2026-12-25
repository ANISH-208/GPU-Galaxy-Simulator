
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <cuda_runtime.h>

#include "../include/particle.h"
#include "../include/galaxy.h"
#include <fstream>
#include <iomanip>

constexpr float G = 1.0f;
constexpr float SOFTENING = 0.01f;
constexpr float DT = 0.001f;

#define CUDA_CHECK(call)                              \
do {                                                  \
    cudaError_t err = (call);                          \
    if (err != cudaSuccess) {                         \
        fprintf(stderr, "CUDA error: %s, line %d\n",   \
                cudaGetErrorString(err), __LINE__);   \
        exit(EXIT_FAILURE);                           \
    }                                                 \
} while (0)

// KERNEL 1: Calculate gravitational acceleration

__global__ void computeForcesGPU(
    const Particle* particles,
    Acceleration* accelerations,
    int N)
{
    // Dynamic shared memory
    // x, y, z, mass for each particle
    extern __shared__ float4 tile[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    bool active = i < N;

    float px = 0.0f;
    float py = 0.0f;
    float pz = 0.0f;

    if (active)
    {
        px = particles[i].x;
        py = particles[i].y;
        pz = particles[i].z;
    }

    float ax = 0.0f;
    float ay = 0.0f;
    float az = 0.0f;

    // Process particles one tile at a time
    for (int base = 0; base < N;
         base += blockDim.x)
    {
        int j = base + tid;

        // Each thread loads one particle
        if (j < N)
        {
            tile[tid] = make_float4(
                particles[j].x,
                particles[j].y,
                particles[j].z,
                particles[j].mass
            );
        }
        else
        {
            tile[tid] = make_float4(
                0.0f, 0.0f, 0.0f, 0.0f
            );
        }

        // Wait until the tile is loaded
        __syncthreads();

        int remaining = N - base;

        int tileSize =
            remaining < static_cast<int>(blockDim.x)
            ? remaining
            : static_cast<int>(blockDim.x);

        if (active)
        {
            for (int k = 0; k < tileSize; k++)
            {
                if (base + k == i)
                    continue;

                float4 other = tile[k];

                float dx = other.x - px;
                float dy = other.y - py;
                float dz = other.z - pz;

                float distSquared =
                    dx * dx +
                    dy * dy +
                    dz * dz +
                    SOFTENING * SOFTENING;

                float invDist =
                    rsqrtf(distSquared);

                float invDistCube =
                    invDist * invDist * invDist;

                float factor =
                    G * other.w * invDistCube;

                ax += dx * factor;
                ay += dy * factor;
                az += dz * factor;
            }
        }

        // Finish using the tile before overwriting it
        __syncthreads();
    }

    if (active)
    {
        accelerations[i] = {ax, ay, az};
    }
}

// KERNEL 2: Update velocities and positions
__global__ void integrateGPU(
    Particle* particles,
    const Acceleration* accelerations,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N)
        return;

    particles[i].vx += accelerations[i].ax * DT;
    particles[i].vy += accelerations[i].ay * DT;
    particles[i].vz += accelerations[i].az * DT;

    particles[i].x += particles[i].vx * DT;
    particles[i].y += particles[i].vy * DT;
    particles[i].z += particles[i].vz * DT;
}

// CPU reference for numerical verification
void referenceStep(std::vector<Particle>& particles)
{
    int N = static_cast<int>(particles.size());

    std::vector<Acceleration> accelerations(N);

    for (int i = 0; i < N; i++)
    {
        float ax = 0.0f;
        float ay = 0.0f;
        float az = 0.0f;

        for (int j = 0; j < N; j++)
        {
            if (i == j)
                continue;

            float dx = particles[j].x - particles[i].x;
            float dy = particles[j].y - particles[i].y;
            float dz = particles[j].z - particles[i].z;

            float distSquared =
                dx * dx +
                dy * dy +
                dz * dz +
                SOFTENING * SOFTENING;

            float invDist =
                1.0f / std::sqrt(distSquared);

            float invDistCube =
                invDist * invDist * invDist;

            float factor =
                G * particles[j].mass * invDistCube;

            ax += dx * factor;
            ay += dy * factor;
            az += dz * factor;
        }

        accelerations[i] = {ax, ay, az};
    }

    for (int i = 0; i < N; i++)
    {
        particles[i].vx += accelerations[i].ax * DT;
        particles[i].vy += accelerations[i].ay * DT;
        particles[i].vz += accelerations[i].az * DT;

        particles[i].x += particles[i].vx * DT;
        particles[i].y += particles[i].vy * DT;
        particles[i].z += particles[i].vz * DT;
    }
}

int main(int argc, char* argv[])
{
    int N = 1000;
    int steps = 10;
    int threads = 256;

    if (argc > 1)
        N = std::atoi(argv[1]);

    if (argc > 2)
        steps = std::atoi(argv[2]);

    if (argc > 3)
        threads = std::atoi(argv[3]);

    if (N < 4 || steps <= 0 ||
        threads <= 0 || threads > 1024)
    {
        printf("Invalid simulation parameters\n");
        return 1;
    }

    int blocks = (N + threads - 1) / threads;

    printf("GPU Galaxy Collision Simulator\n");
    printf("----------------------\n");
    printf("Particles: %d\n", N);
    printf("Simulation steps: %d\n", steps);
    printf("Threads per block: %d\n", threads);
    printf("CUDA blocks: %d\n", blocks);
    printf("Time step: %.3f\n\n", DT);

    std::vector<Particle> h_particles(N);
    initializeGalaxies(h_particles);

    std::vector<Particle> reference = h_particles;

    Particle* d_particles = nullptr;
    Acceleration* d_accelerations = nullptr;

    size_t particleBytes = N * sizeof(Particle);
    size_t accelerationBytes = N * sizeof(Acceleration);

    CUDA_CHECK(cudaMalloc(
        &d_particles, particleBytes));

    CUDA_CHECK(cudaMalloc(
        &d_accelerations, accelerationBytes));

    CUDA_CHECK(cudaMemcpy(
        d_particles,
        h_particles.data(),
        particleBytes,
        cudaMemcpyHostToDevice));

    // Warm-up GPU
    computeForcesGPU<<<blocks, threads, threads * sizeof(float4)>>>(
        d_particles, d_accelerations, N);

    CUDA_CHECK(cudaGetLastError());

    integrateGPU<<<blocks, threads>>>(
        d_particles, d_accelerations, N);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Restore original initial conditions
    CUDA_CHECK(cudaMemcpy(
        d_particles,
        h_particles.data(),
        particleBytes,
        cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    double totalTime = 0.0;

    std::ofstream output("results/galaxy_frames.csv");
    if (!output)
    {
        fprintf(stderr, "Cannot open output file\n");
        return 1;
    }

    output << "step,id,galaxy,x,y,z\n";
    output << std::setprecision(9);

    auto saveFrame = [&](int step)
    {
        for (int i = 0; i < N; i++)
        {
            const auto& p = h_particles[i];
            output << step << "," << i << ","
                   << (i < N / 2 ? 0 : 1) << ","
                   << p.x << "," << p.y << "," << p.z << "\n";
        }
    };

    saveFrame(0);

    for (int step = 0; step < steps; step++)
    {
        CUDA_CHECK(cudaEventRecord(start));

        computeForcesGPU<<<blocks, threads, threads * sizeof(float4)>>>(
            d_particles, d_accelerations, N);

        CUDA_CHECK(cudaGetLastError());

        integrateGPU<<<blocks, threads>>>(
            d_particles, d_accelerations, N);

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float milliseconds = 0.0f;

        CUDA_CHECK(cudaEventElapsedTime(
            &milliseconds, start, stop));

        totalTime += milliseconds;

        if ((step + 1) % 50 == 0 || step + 1 == steps)
        {
            CUDA_CHECK(cudaMemcpy(
                h_particles.data(), d_particles,
                particleBytes, cudaMemcpyDeviceToHost));

            saveFrame(step + 1);
            printf("Step %d / %d: %.6f ms\n",
                   step + 1, steps, milliseconds);
        }
    }

    CUDA_CHECK(cudaMemcpy(
        h_particles.data(),
        d_particles,
        particleBytes,
        cudaMemcpyDeviceToHost));

    double averageTime = totalTime / steps;

    long long interactions =
        static_cast<long long>(N) * (N - 1);

    double interactionsPerSecond =
        interactions / (averageTime / 1000.0);

    printf("\nResults\n");
    printf("-------\n");
    printf("Total time: %.6f ms\n", totalTime);
    printf("Average time per step: %.6f ms\n",
           averageTime);

    printf("Interactions per step: %lld\n",
           interactions);

    printf("Interactions per second: %.4f million\n",
           interactionsPerSecond / 1e6);

    printf("GPU simulation buffers: %.3f MB\n",
           (particleBytes + accelerationBytes) / 1e6);

    int invalidParticles = 0;

    for (const auto& p : h_particles)
    {
        if (!std::isfinite(p.x) ||
            !std::isfinite(p.y) ||
            !std::isfinite(p.z) ||
            !std::isfinite(p.vx) ||
            !std::isfinite(p.vy) ||
            !std::isfinite(p.vz))
        {
            invalidParticles++;
        }
    }

    printf("Invalid particles: %d\n", invalidParticles);

    printf("\nFirst 5 particle positions:\n");

    for (int i = 0; i < N && i < 5; i++)
    {
        printf("Particle %d: (%.4f, %.4f, %.4f)\n",
               i,
               h_particles[i].x,
               h_particles[i].y,
               h_particles[i].z);
    }

    bool verified = true;

    // CPU comparison for manageable workloads
    if (N <= 10000 && steps <= 20)
    {
        printf("\nRunning CPU reference verification...\n");

        for (int step = 0; step < steps; step++)
        {
            referenceStep(reference);
        }

        float maxPositionError = 0.0f;
        float maxVelocityError = 0.0f;

        for (int i = 0; i < N; i++)
        {
            const auto& a = h_particles[i];
            const auto& b = reference[i];

            maxPositionError = std::max({
                maxPositionError,
                std::fabs(a.x - b.x),
                std::fabs(a.y - b.y),
                std::fabs(a.z - b.z)
            });

            maxVelocityError = std::max({
                maxVelocityError,
                std::fabs(a.vx - b.vx),
                std::fabs(a.vy - b.vy),
                std::fabs(a.vz - b.vz)
            });

            if (!std::isfinite(b.x) ||
                !std::isfinite(b.y) ||
                !std::isfinite(b.z) ||
                !std::isfinite(b.vx) ||
                !std::isfinite(b.vy) ||
                !std::isfinite(b.vz))
            {
                verified = false;
            }
        }

        verified = verified &&
            invalidParticles == 0 &&
            maxPositionError < 1e-5f &&
            maxVelocityError < 1e-5f;

        printf("Maximum position error: %.9e\n",
               maxPositionError);

        printf("Maximum velocity error: %.9e\n",
               maxVelocityError);

        printf("CPU/GPU verification: %s\n",
               verified ? "PASSED" : "FAILED");
    }
    else
    {
        printf("\nCPU verification skipped for large workload.\n");
    }

    output.close();
    bool exportOK = static_cast<bool>(output);
    if (exportOK)
        printf("\nGalaxy frames saved to results/galaxy_frames.csv\n");
    else
        fprintf(stderr, "Error writing galaxy frames\n");

    CUDA_CHECK(cudaFree(d_particles));
    CUDA_CHECK(cudaFree(d_accelerations));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    bool success = invalidParticles == 0 && verified && exportOK;

    printf("\nSimulation: %s\n",
           success ? "COMPLETED" : "FAILED");

    return success ? 0 : 1;
}
