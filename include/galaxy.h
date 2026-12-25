
#pragma once

#include <vector>
#include <random>
#include <cmath>
#include "particle.h"

constexpr float PI = 3.14159265358979323846f;

inline void generateGalaxy(
    std::vector<Particle>& particles,
    int start,
    int count,
    float centerX,
    float centerY,
    float centerZ,
    float bulkVX,
    float bulkVY,
    float bulkVZ,
    float radius,
    float totalMass,
    float inclination,
    float rotationDirection,
    unsigned int seed)
{
    std::mt19937 rng(seed);

    std::uniform_real_distribution<float>
        uniform(0.0f, 1.0f);

    std::normal_distribution<float>
        noise(0.0f, 1.0f);

    const float coreMass = totalMass * 0.5f;
    const float diskMass = totalMass - coreMass;
    const float starMass = diskMass / (count - 1);

    // Central massive particle
    particles[start] = {
        centerX, centerY, centerZ,
        bulkVX, bulkVY, bulkVZ,
        coreMass
    };

    float cosI = std::cos(inclination);
    float sinI = std::sin(inclination);

    for (int i = 1; i < count; i++)
    {
        // Radial distribution
        float r = radius *
            (0.08f + 0.92f *
            std::sqrt(uniform(rng)));

        // Two spiral arms
        float arm = (i % 2) * PI;

        float theta =
            arm +
            5.0f * r / radius +
            noise(rng) * 0.25f;

        float localX = r * std::cos(theta);
        float localY = r * std::sin(theta);
        float localZ = noise(rng) * 0.02f;

        // Approximate enclosed mass
        float enclosedMass =
            coreMass +
            diskMass * (r * r) /
            (radius * radius);

        // Approximate softened circular velocity
        float r2 = r * r;
        float softened = r2 + 0.0001f;

        float orbitalSpeed = std::sqrt(
            enclosedMass * r2 /
            std::pow(softened, 1.5f));

        orbitalSpeed *= rotationDirection;

        float localVX =
            -orbitalSpeed * std::sin(theta);

        float localVY =
             orbitalSpeed * std::cos(theta);

        Particle p;

        // Incline the galactic disk
        p.x = centerX + localX;

        p.y = centerY +
              localY * cosI -
              localZ * sinI;

        p.z = centerZ +
              localY * sinI +
              localZ * cosI;

        p.vx = bulkVX + localVX;
        p.vy = bulkVY + localVY * cosI;
        p.vz = bulkVZ + localVY * sinI;

        p.mass = starMass;

        particles[start + i] = p;
    }
}

inline void initializeGalaxies(
    std::vector<Particle>& particles)
{
    int N = static_cast<int>(particles.size());

    int countA = N / 2;
    int countB = N - countA;

    // Galaxy A
    generateGalaxy(
        particles,
        0,
        countA,
        -1.5f, -0.2f, 0.0f,
         0.35f, 0.0f, 0.0f,
         0.9f,
         1.0f,
         0.2f,
         1.0f,
         42
    );

    // Galaxy B
    generateGalaxy(
        particles,
        countA,
        countB,
         1.5f, 0.2f, 0.0f,
        -0.35f, 0.0f, 0.0f,
         0.9f,
         1.0f,
         0.6f,
        -1.0f,
         84
    );
}
