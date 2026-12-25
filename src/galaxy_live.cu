#define NOMINMAX

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <glad/glad.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <stdexcept>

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


// Pack positions directly into the mapped OpenGL buffer.
__global__ void packVertices(const Particle* p, float4* vertices, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) vertices[i] = make_float4(p[i].x,p[i].y,p[i].z, i < n/2 ? 0.f : 1.f);
}

static const char* vertexSource = R"GLSL(#version 330 core
layout(location=0) in vec4 particle;
uniform mat4 mvp;
uniform int count;
out vec3 tint;
void main(){
    gl_Position=mvp*vec4(particle.xyz,1.0);
    bool core=gl_VertexID==0 || gl_VertexID==count/2;
    tint=particle.w<0.5 ? vec3(0.32,0.62,1.0) : vec3(1.0,0.48,0.16);
    if(core) tint=mix(tint,vec3(1.0),0.65);
    gl_PointSize=core ? 15.0 : 3.0;
}
)GLSL";
static const char* fragmentSource = R"GLSL(#version 330 core
in vec3 tint;
out vec4 color;
void main(){
    float r=length(gl_PointCoord-vec2(0.5))*2.0;
    if(r>1.0) discard;
    float a=exp(-4.0*r*r)*(1.0-smoothstep(0.65,1.0,r));
    color=vec4(tint,a*0.8);
}
)GLSL";

GLuint compileShader(GLenum type,const char* source){
    GLuint shader=glCreateShader(type);
    glShaderSource(shader,1,&source,nullptr); glCompileShader(shader);
    GLint ok=0; glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
    if(!ok){ char log[4096]={}; glGetShaderInfoLog(shader,sizeof(log),nullptr,log); fprintf(stderr,"Shader: %s\n",log); exit(1); }
    return shader;
}
struct Camera { float yaw=0.0f,pitch=0.85f,distance=6.0f; bool dragging=false; double x=0,y=0; } camera;
void scroll(GLFWwindow*,double,double y){ camera.distance=glm::clamp(camera.distance*std::exp(float(-y)*0.12f),0.8f,60.f); }
void cursor(GLFWwindow* w,double x,double y){
    bool down=glfwGetMouseButton(w,GLFW_MOUSE_BUTTON_LEFT)==GLFW_PRESS;
    if(down && camera.dragging){ camera.yaw+=float(x-camera.x)*0.005f; camera.pitch=glm::clamp(camera.pitch+float(y-camera.y)*0.005f,-1.5f,1.5f); }
    camera.dragging=down; camera.x=x; camera.y=y;
}

int main(int argc,char** argv){
    int n=argc>1?atoi(argv[1]):10000;
    if(n<4 || n>100000){ fprintf(stderr,"Particle count must be 4 to 100000\n"); return 1; }
    if(!glfwInit()){ fprintf(stderr,"GLFW initialization failed\n"); return 1; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR,3); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,3);
    glfwWindowHint(GLFW_OPENGL_PROFILE,GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* w=glfwCreateWindow(1280,800,"Live CUDA Galaxy Simulator",nullptr,nullptr);
    if(!w){ glfwTerminate(); return 1; }
    glfwMakeContextCurrent(w);
    if(!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)){ fprintf(stderr,"GLAD initialization failed\n"); glfwDestroyWindow(w); glfwTerminate(); return 1; }
    printf("OpenGL renderer: %s\n",glGetString(GL_RENDERER));
    unsigned int count=0; int devices[8];
    CUDA_CHECK(cudaGLGetDevices(&count,devices,8,cudaGLDeviceListAll));
    if(!count){ fprintf(stderr,"No CUDA-compatible OpenGL device\n"); return 1; }
    CUDA_CHECK(cudaSetDevice(devices[0]));
    GLuint vs=compileShader(GL_VERTEX_SHADER,vertexSource),fs=compileShader(GL_FRAGMENT_SHADER,fragmentSource);
    GLuint program=glCreateProgram(); glAttachShader(program,vs); glAttachShader(program,fs); glLinkProgram(program);
    GLint ok=0; glGetProgramiv(program,GL_LINK_STATUS,&ok);
    if(!ok){ char log[4096]={}; glGetProgramInfoLog(program,sizeof(log),nullptr,log); fprintf(stderr,"Link: %s\n",log); return 1; }
    glDeleteShader(vs); glDeleteShader(fs);
    GLint mvpLoc=glGetUniformLocation(program,"mvp"),countLoc=glGetUniformLocation(program,"count");
    GLuint vao,vbo; glGenVertexArrays(1,&vao); glGenBuffers(1,&vbo);
    glBindVertexArray(vao); glBindBuffer(GL_ARRAY_BUFFER,vbo);
    glVertexAttribPointer(0,4,GL_FLOAT,GL_FALSE,sizeof(float4),nullptr); glEnableVertexAttribArray(0);
    cudaGraphicsResource* resource=nullptr; Particle* particles=nullptr; Acceleration* accelerations=nullptr;
    long long step=0;
    auto reset=[&](int size){
        if(resource){ CUDA_CHECK(cudaGraphicsUnregisterResource(resource)); resource=nullptr; }
        if(particles) CUDA_CHECK(cudaFree(particles));
        if(accelerations) CUDA_CHECK(cudaFree(accelerations));
        n=size; step=0;
        std::vector<Particle> initial(n); initializeGalaxies(initial);
        CUDA_CHECK(cudaMalloc(&particles,n*sizeof(Particle)));
        CUDA_CHECK(cudaMalloc(&accelerations,n*sizeof(Acceleration)));
        CUDA_CHECK(cudaMemcpy(particles,initial.data(),n*sizeof(Particle),cudaMemcpyHostToDevice));
        glBindBuffer(GL_ARRAY_BUFFER,vbo); glBufferData(GL_ARRAY_BUFFER,n*sizeof(float4),nullptr,GL_DYNAMIC_DRAW);
        CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&resource,vbo,cudaGraphicsRegisterFlagsWriteDiscard));
    };
    reset(n);
    glEnable(GL_PROGRAM_POINT_SIZE); glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA,GL_ONE);
    glfwSetScrollCallback(w,scroll); glfwSetCursorPosCallback(w,cursor); glfwSwapInterval(1);
    cudaEvent_t start,stop; CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
    bool paused=false; int substeps=4; bool previous[GLFW_KEY_LAST+1]={};
    auto pressed=[&](int key){ bool now=glfwGetKey(w,key)==GLFW_PRESS; bool edge=now&&!previous[key]; previous[key]=now; return edge; };
    double last=glfwGetTime(); int frames=0,physicsSamples=0; double sumMs=0;
    printf("Controls: Space pause | R reset | 1-4 particle count | Up/Down speed | Drag rotate | Scroll zoom | Esc exit\n");
    while(!glfwWindowShouldClose(w)){
        glfwPollEvents();
        if(pressed(GLFW_KEY_ESCAPE)) glfwSetWindowShouldClose(w,GL_TRUE);
        if(pressed(GLFW_KEY_SPACE)) paused=!paused;
        if(pressed(GLFW_KEY_R)) reset(n);
        if(pressed(GLFW_KEY_1)) reset(10000);
        if(pressed(GLFW_KEY_2)) reset(25000);
        if(pressed(GLFW_KEY_3)) reset(50000);
        if(pressed(GLFW_KEY_4)) reset(100000);
        if(pressed(GLFW_KEY_UP)) substeps=std::min(16,substeps+1);
        if(pressed(GLFW_KEY_DOWN)) substeps=std::max(1,substeps-1);
        int width,height; glfwGetFramebufferSize(w,&width,&height);
        if(width<=0 || height<=0){ glfwWaitEventsTimeout(0.1); continue; }
        int threads=256,blocks=(n+threads-1)/threads;
        if(!paused){
            // Limit expensive workloads to one step per frame by default.
            int actual=n>=50000?std::min(substeps,2):substeps;
            CUDA_CHECK(cudaEventRecord(start));
            for(int k=0;k<actual;k++){
                computeForcesGPU<<<blocks,threads,threads*sizeof(float4)>>>(particles,accelerations,n);
                CUDA_CHECK(cudaGetLastError());
                integrateGPU<<<blocks,threads>>>(particles,accelerations,n);
                CUDA_CHECK(cudaGetLastError());
            }
            CUDA_CHECK(cudaEventRecord(stop)); CUDA_CHECK(cudaEventSynchronize(stop));
            float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop)); sumMs+=ms; physicsSamples+=actual; step+=actual;
        }
        CUDA_CHECK(cudaGraphicsMapResources(1,&resource,0));
        float4* mapped=nullptr; size_t bytes=0;
        CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(reinterpret_cast<void**>(&mapped),&bytes,resource));
        if(bytes<n*sizeof(float4)){ fprintf(stderr,"Mapped buffer too small\n"); return 1; }
        packVertices<<<blocks,threads>>>(particles,mapped,n); CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaGraphicsUnmapResources(1,&resource,0));
        glViewport(0,0,width,height); glClearColor(0.008f,0.012f,0.025f,1.f); glClear(GL_COLOR_BUFFER_BIT);
        glm::vec3 eye=camera.distance*glm::vec3(std::cos(camera.pitch)*std::cos(camera.yaw),std::cos(camera.pitch)*std::sin(camera.yaw),std::sin(camera.pitch));
        glm::mat4 mvp=glm::perspective(glm::radians(45.f),float(width)/height,0.05f,200.f)*glm::lookAt(eye,glm::vec3(0),glm::vec3(0,0,1));
        glUseProgram(program); glUniformMatrix4fv(mvpLoc,1,GL_FALSE,glm::value_ptr(mvp)); glUniform1i(countLoc,n);
        glBindVertexArray(vao); glDrawArrays(GL_POINTS,0,n); glfwSwapBuffers(w);
        frames++; double now=glfwGetTime();
        if(now-last>=0.5){ char title[256]; snprintf(title,sizeof(title),"CUDA Galaxy | %d particles | %.1f FPS | %.3f ms/step | step %lld | %s",n,frames/(now-last),physicsSamples?sumMs/physicsSamples:0.0,step,paused?"PAUSED":"LIVE"); glfwSetWindowTitle(w,title); frames=0; sumMs=0; physicsSamples=0; last=now; }
    }
    CUDA_CHECK(cudaGraphicsUnregisterResource(resource)); CUDA_CHECK(cudaFree(particles)); CUDA_CHECK(cudaFree(accelerations));
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    glDeleteBuffers(1,&vbo); glDeleteVertexArrays(1,&vao); glDeleteProgram(program); glfwDestroyWindow(w); glfwTerminate(); return 0;
}
