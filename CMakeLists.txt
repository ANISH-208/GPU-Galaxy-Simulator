
cmake_minimum_required(VERSION 3.24)

set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures")
project(GPUGalaxySimulator LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(OpenGL REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glad CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)

add_executable(opengl_test
    src/opengl_test.cpp
)

target_link_libraries(opengl_test PRIVATE
    OpenGL::GL
    glfw
    glad::glad
    glm::glm
    CUDA::cudart
)

add_executable(galaxy_live src/galaxy_live.cu)
target_link_libraries(galaxy_live PRIVATE OpenGL::GL glfw glad::glad glm::glm CUDA::cudart)

find_package(imgui CONFIG REQUIRED)
add_executable(galaxy_lab src/galaxy_lab.cu)
target_link_libraries(galaxy_lab PRIVATE OpenGL::GL glfw glad::glad glm::glm CUDA::cudart imgui::imgui)

add_executable(galaxy_lab_v04 src/galaxy_lab_v04.cu)
target_link_libraries(galaxy_lab_v04 PRIVATE OpenGL::GL glfw glad::glad glm::glm CUDA::cudart imgui::imgui)

add_executable(galaxy_lab_v05 src/galaxy_lab_v05.cu)
target_link_libraries(galaxy_lab_v05 PRIVATE OpenGL::GL glfw glad::glad glm::glm CUDA::cudart imgui::imgui)

add_executable(galaxy_lab_v06 src/galaxy_lab_v06.cu)
target_link_libraries(galaxy_lab_v06 PRIVATE OpenGL::GL glfw glad::glad glm::glm CUDA::cudart imgui::imgui)
find_package(OpenMP REQUIRED COMPONENTS CXX)
add_executable(nbody_openmp src/nbody_openmp.cpp)
target_link_libraries(nbody_openmp PRIVATE OpenMP::OpenMP_CXX)
# RTX 5050 Blackwell architecture
set_target_properties(galaxy_lab_v06 PROPERTIES
    CUDA_ARCHITECTURES 120
)

# CUDA compatibility with GLM constexpr functions
target_compile_options(galaxy_lab_v06 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
# Galaxy Lab v0.7 headless validation
add_executable(galaxy_validate src/galaxy_validate.cu)
set_target_properties(galaxy_validate PROPERTIES CUDA_ARCHITECTURES 120)
target_link_libraries(galaxy_validate PRIVATE CUDA::cudart OpenMP::OpenMP_CXX)
target_compile_options(galaxy_validate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp>)

add_executable(galaxy_lab_v10 src/galaxy_lab_v10.cu)
target_link_libraries(galaxy_lab_v10 PRIVATE OpenGL::GL glfw glad::glad glm::glm CUDA::cudart imgui::imgui)
set_target_properties(galaxy_lab_v10 PROPERTIES CUDA_ARCHITECTURES 120)
target_compile_options(galaxy_lab_v10 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
add_dependencies(galaxy_lab_v10 galaxy_validate)
