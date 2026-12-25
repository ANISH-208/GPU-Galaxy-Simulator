
#include <iostream>

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

void framebufferSizeCallback(
    GLFWwindow* window,
    int width,
    int height)
{
    glViewport(0, 0, width, height);
}

int main()
{
    std::cout << "GPU Galaxy Simulator - OpenGL Test\n";
    std::cout << "----------------------------------\n";

    if (!glfwInit())
    {
        std::cerr << "GLFW initialization failed\n";
        return 1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);

    glfwWindowHint(
        GLFW_OPENGL_PROFILE,
        GLFW_OPENGL_CORE_PROFILE
    );

    GLFWwindow* window = glfwCreateWindow(
        1280,
        720,
        "GPU Galaxy Simulator - OpenGL Test",
        nullptr,
        nullptr
    );

    if (!window)
    {
        std::cerr << "Window creation failed\n";
        glfwTerminate();
        return 1;
    }

    glfwMakeContextCurrent(window);

    if (!gladLoadGLLoader(
        (GLADloadproc)glfwGetProcAddress))
    {
        std::cerr << "GLAD initialization failed\n";
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    glfwSetFramebufferSizeCallback(
        window,
        framebufferSizeCallback
    );

    int width, height;

    glfwGetFramebufferSize(window, &width, &height);
    glViewport(0, 0, width, height);

    std::cout << "\nOpenGL Information\n";
    std::cout << "Vendor: "
              << glGetString(GL_VENDOR) << "\n";

    std::cout << "Renderer: "
              << glGetString(GL_RENDERER) << "\n";

    std::cout << "OpenGL version: "
              << glGetString(GL_VERSION) << "\n";

    // Find CUDA devices associated with OpenGL
    unsigned int deviceCount = 0;
    int devices[8];

    cudaError_t status = cudaGLGetDevices(
        &deviceCount,
        devices,
        8,
        cudaGLDeviceListAll
    );

    bool interopPassed = false;

    if (status == cudaSuccess && deviceCount > 0)
    {
        std::cout << "\nCUDA-compatible OpenGL devices: "
                  << deviceCount << "\n";

        cudaDeviceProp properties;

        status = cudaGetDeviceProperties(
            &properties,
            devices[0]
        );

        if (status == cudaSuccess)
        {
            std::cout << "CUDA device: "
                      << properties.name << "\n";
        }

        status = cudaSetDevice(devices[0]);

        if (status == cudaSuccess)
        {
            // Create a small OpenGL vertex buffer
            GLuint buffer;

            glGenBuffers(1, &buffer);
            glBindBuffer(GL_ARRAY_BUFFER, buffer);

            glBufferData(
                GL_ARRAY_BUFFER,
                1024 * sizeof(float),
                nullptr,
                GL_DYNAMIC_DRAW
            );

            glBindBuffer(GL_ARRAY_BUFFER, 0);

            cudaGraphicsResource* resource = nullptr;

            status = cudaGraphicsGLRegisterBuffer(
                &resource,
                buffer,
                cudaGraphicsRegisterFlagsWriteDiscard
            );

            if (status == cudaSuccess)
            {
                std::cout << "Buffer registration: PASSED\n";

                status = cudaGraphicsMapResources(
                    1, &resource, 0
                );

                if (status == cudaSuccess)
                {
                    void* devicePointer = nullptr;
                    size_t bytes = 0;

                    status =
                        cudaGraphicsResourceGetMappedPointer(
                            &devicePointer,
                            &bytes,
                            resource
                        );

                    if (status == cudaSuccess)
                    {
                        std::cout << "Mapped buffer size: "
                                  << bytes << " bytes\n";

                        status = cudaMemset(
                            devicePointer, 0, bytes
                        );

                        if (status == cudaSuccess)
                            status = cudaDeviceSynchronize();

                        interopPassed = status == cudaSuccess;
                    }

                    status = cudaGraphicsUnmapResources(
                        1, &resource, 0
                    );

                    interopPassed =
                        interopPassed &&
                        status == cudaSuccess;
                }

                status =
                    cudaGraphicsUnregisterResource(resource);

                interopPassed =
                    interopPassed &&
                    status == cudaSuccess;
            }
            else
            {
                std::cerr << "Registration error: "
                          << cudaGetErrorString(status)
                          << "\n";
            }

            glDeleteBuffers(1, &buffer);
        }
    }
    else
    {
        std::cerr << "CUDA/OpenGL device check failed: "
                  << cudaGetErrorString(status) << "\n";
    }

    std::cout << "CUDA/OpenGL interoperability: "
              << (interopPassed ? "PASSED" : "FAILED")
              << "\n";

    glfwSwapInterval(1);

    std::cout << "\nPress ESC to close the window.\n";

    while (!glfwWindowShouldClose(window))
    {
        if (glfwGetKey(window, GLFW_KEY_ESCAPE)
            == GLFW_PRESS)
        {
            glfwSetWindowShouldClose(window, true);
        }

        glClearColor(
            0.02f,
            0.035f,
            0.08f,
            1.0f
        );

        glClear(GL_COLOR_BUFFER_BIT);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    glfwDestroyWindow(window);
    glfwTerminate();

    return interopPassed ? 0 : 1;
}
