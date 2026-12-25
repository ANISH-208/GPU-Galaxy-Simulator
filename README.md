# GPU Galaxy Simulator

CUDA C++ N-body gravitational simulation of two colliding model galaxies, with a Python 3D playback viewer.

## Features
- Single-threaded CPU reference and naive CUDA implementation
- Shared-memory tiled CUDA force kernel
- Softened Newtonian gravity and semi-implicit Euler integration
- CSV trajectory export and interactive Matplotlib playback

## Preliminary measured results
ASUS ROG G16, Intel Core i7 14th Gen HX, RTX 5050 Laptop GPU (8 GB), CUDA 13.5, MSVC 19.51. Times are milliseconds per physics step, excluding GPU transfers.

| Particles | CPU | Naive CUDA | Tiled CUDA |
|---:|---:|---:|---:|
|1000|2.3185|0.092710|0.098646|
|2000|9.4398|0.134288|0.141974|
|5000|56.0738|0.326995|0.311990|
|10000|220.784|0.714045|0.690518|
|25000|—|4.759034|3.404620|
|50000|—|16.251926|11.364882|
|100000|—|58.289062|42.382089|

Small workloads used 10 steps; larger workloads used 100 steps. All used 256 threads per block. CPU/GPU numerical verification passed for the short tests; larger runs checked finite values only. The 100,000-particle tiled run achieved approximately 236 billion directed interactions per second.

## Build and run (Windows)
From an x64 Visual Studio developer command prompt, with CUDA Toolkit installed and source files present:

```cmd
mkdir build
mkdir results
nvcc -O3 -arch=sm_120 -std=c++17 src\galaxy_sim.cu -o build\galaxy_sim.exe
build\galaxy_sim.exe 10000 5000 256
python -m pip install -r requirements.txt
python visualization\view_galaxy.py
```

Change the architecture flag for other GPU architectures. The simulation generates `results/galaxy_frames.csv` locally.

## Limitations
Simplified galaxy initial conditions, not an astrophysical prediction. Long-term conservation tests and live rendering remain future work. Benchmarks are preliminary and compare against a single-threaded CPU baseline.
