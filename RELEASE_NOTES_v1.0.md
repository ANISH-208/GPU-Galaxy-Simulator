# Galaxy Lab v1.0 — Final Edition

Release candidate: Windows CUDA/OpenGL application with ImGui controls and a headless validation suite. Compilation, launch, dashboard import and benchmark generation have been demonstrated on an RTX 5050 Laptop GPU. Final live workload acceptance checks remain pending.

## Changes
- Live CUDA/OpenGL interoperability and adjustable star rendering.
- Naive and shared-memory tiled force kernels, OpenMP CPU reference.
- Leapfrog KDK and semi-implicit Euler, adjustable timestep and conservation diagnostics.
- Automated orbital, benchmark and galaxy experiments; CSV results dashboard.
- Recommended defaults: 10,000 particles, tiled CUDA, 512 threads/block, Leapfrog, dt=0.0005.

## Measured results
The v0.7 full-suite benchmark at 10,000 particles (20 steps, median of three repetitions) measured 26.0637 ms/step on 24 CPU threads and 0.35161 ms/step on tiled CUDA, approximately 74.13x acceleration. The best sampled galaxy configuration had 0.005485% endpoint energy error at t=5. The larger dt=0.002 gave worse conservation for Leapfrog than Euler.

## Limitations
Timing excludes initialization, transfers and rendering. Block-size tuning is workload-specific. The galaxy model is simplified; sampled conservation and orbital endpoint errors do not establish general convergence or astrophysical accuracy. This document is not a GitHub tagged release; source publication and final acceptance checks are pending.
