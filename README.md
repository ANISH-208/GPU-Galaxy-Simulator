# Galaxy Lab v1.0

CUDA-accelerated direct N-body galaxy collision simulator with live OpenGL rendering, ImGui controls, OpenMP benchmarking and automated scientific validation.

![Validation dashboard](screenshots/validation-dashboard.webp)

## Build on Windows
Requires Visual Studio C++ tools, CUDA 13.5, CMake, Ninja and vcpkg. From an x64 developer command prompt at the repository root:

```cmd
cmake -S . -B build_ninja -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_TOOLCHAIN_FILE="%VSINSTALLDIR%VC/vcpkg/scripts/buildsystems/vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build build_ninja --target galaxy_lab_v10
build_ninja\galaxy_lab_v10.exe 10000
```

The tested GPU is RTX 5050 Laptop (SM 120); target-specific architecture settings need adjustment for other GPUs. Run from the repository root. Space pauses, R restarts, drag rotates, scroll zooms, H toggles panel, F11 fullscreen, F12 screenshot.

## Validation

```cmd
build_ninja\galaxy_validate.exe all 10000 results\v07_full
```

This generates benchmark.csv, orbit.csv and science.csv. The GUI Validation tab can launch experiments or import results/v07_full. Use the standalone validator for timing without GUI overhead.

## Results
On the i7-14650HX / RTX 5050, the v0.7 full suite measured 26.0637 ms/step (24 CPU threads) versus 0.35161 ms/step (tiled CUDA, 512 threads/block), approximately 74.13x speedup. Workload: 10,000 particles, 20 steps, median of three repetitions; excludes initial transfers and rendering. Leapfrog dt=0.0005 yielded 0.005485% endpoint energy error at t=5. At dt=0.002 Leapfrog performed worse than Euler in galaxy conservation. See results/ for separate latest benchmark and v0.7 scientific data.

![Earlier v0.4 rendering](screenshots/galaxy-v04-1.png)

## Limitations
Simplified softened gravity model, not an astrophysical prediction. Block-size optimum is workload-specific. Sampled energy peaks may miss transient errors. v1.0 launch and dashboard verified; final large-workload acceptance tests pending. Earlier source versions retained.
