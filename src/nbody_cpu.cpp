
#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <random>
#include <chrono>
#include <cstdlib>

#include "../include/particle.h"

constexpr float G = 1.0f;
constexpr float SOFTENING = 0.01f;
constexpr float DT = 0.001f;

// Generate reproducible random particles
void initializeParticles(std::vector<Particle>& particles)
{
    std::mt19937 generator(42);

    std::uniform_real_distribution<float>
        position(-1.0f, 1.0f);

    std::uniform_real_distribution<float>
        velocity(-0.1f, 0.1f);

    for (auto& p : particles)
    {
        p.x = position(generator);
        p.y = position(generator);
        p.z = position(generator);

        p.vx = velocity(generator);
        p.vy = velocity(generator);
        p.vz = velocity(generator);

        p.mass = 1.0f / particles.size();
    }
}

// Calculate gravitational acceleration
void computeForcesCPU(
    const std::vector<Particle>& particles,
    std::vector<Acceleration>& accelerations)
{
    const int N = static_cast<int>(particles.size());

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
}

// Update velocities and positions
void integrateCPU(
    std::vector<Particle>& particles,
    const std::vector<Acceleration>& accelerations)
{
    for (size_t i = 0; i < particles.size(); i++)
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

    if (argc > 1)
        N = std::atoi(argv[1]);

    if (argc > 2)
        steps = std::atoi(argv[2]);

    if (N <= 0 || steps <= 0)
    {
        std::cerr << "Invalid simulation parameters\n";
        return 1;
    }

    std::vector<Particle> particles(N);
    std::vector<Acceleration> accelerations(N);

    initializeParticles(particles);

    std::cout << "CPU N-Body Simulation\n";
    std::cout << "---------------------\n";
    std::cout << "Particles: " << N << "\n";
    std::cout << "Simulation steps: " << steps << "\n";
    std::cout << "Time step: " << DT << "\n\n";

    double totalTime = 0.0;

    for (int step = 0; step < steps; step++)
    {
        auto start =
            std::chrono::steady_clock::now();

        computeForcesCPU(particles, accelerations);
        integrateCPU(particles, accelerations);

        auto end =
            std::chrono::steady_clock::now();

        double milliseconds =
            std::chrono::duration<double, std::milli>(
                end - start).count();

        totalTime += milliseconds;

        std::cout << "Step " << step + 1
                  << ": "
                  << std::fixed
                  << std::setprecision(4)
                  << milliseconds << " ms\n";
    }

    double averageTime = totalTime / steps;

    long long interactions =
        static_cast<long long>(N) * (N - 1);

    double interactionsPerSecond =
        interactions / (averageTime / 1000.0);

    std::cout << "\nResults\n";
    std::cout << "-------\n";

    std::cout << "Total time: "
              << totalTime << " ms\n";

    std::cout << "Average time per step: "
              << averageTime << " ms\n";

    std::cout << "Interactions per step: "
              << interactions << "\n";

    std::cout << "Interactions per second: "
              << interactionsPerSecond / 1e6
              << " million\n";

    int invalidParticles = 0;

    for (const auto& p : particles)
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

    std::cout << "Invalid particles: "
              << invalidParticles << "\n";

    std::cout << "\nFirst 5 particle positions:\n";

    for (int i = 0; i < N && i < 5; i++)
    {
        std::cout << "Particle " << i << ": ("
                  << particles[i].x << ", "
                  << particles[i].y << ", "
                  << particles[i].z << ")\n";
    }

    std::cout << "\nSimulation: "
              << (invalidParticles == 0
                  ? "COMPLETED" : "FAILED")
              << "\n";

    return invalidParticles == 0 ? 0 : 1;
}
