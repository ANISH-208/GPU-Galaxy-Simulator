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
#include <string>
#include <cfloat>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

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

__global__ void naiveForces(const Particle* p, Acceleration* a, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float x=p[i].x,y=p[i].y,z=p[i].z,ax=0,ay=0,az=0;
    for(int j=0;j<n;j++) {
        if(j==i) continue;
        float dx=p[j].x-x,dy=p[j].y-y,dz=p[j].z-z;
        float inv=rsqrtf(dx*dx+dy*dy+dz*dz+SOFTENING*SOFTENING);
        float f=G*p[j].mass*inv*inv*inv;
        ax+=dx*f; ay+=dy*f; az+=dz*f;
    }
    a[i]={ax,ay,az};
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
uniform float starSize;
out vec3 tint;
void main(){
    gl_Position=mvp*vec4(particle.xyz,1.0);
    bool core=gl_VertexID==0 || gl_VertexID==count/2;
    tint=particle.w<0.5 ? vec3(0.32,0.62,1.0) : vec3(1.0,0.48,0.16);
    if(core) tint=mix(tint,vec3(1.0),0.65);
    gl_PointSize=core ? starSize*5.0 : starSize;
}
)GLSL";
static const char* fragmentSource = R"GLSL(#version 330 core
in vec3 tint;
out vec4 color;
uniform float brightness;
void main(){
    float r=length(gl_PointCoord-vec2(0.5))*2.0;
    if(r>1.0) discard;
    float a=exp(-4.0*r*r)*(1.0-smoothstep(0.65,1.0,r));
    color=vec4(tint,a*brightness);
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
void scroll(GLFWwindow*,double,double y){ if(ImGui::GetCurrentContext() && ImGui::GetIO().WantCaptureMouse) return; camera.distance=glm::clamp(camera.distance*std::exp(float(-y)*0.12f),0.8f,60.f); }
void cursor(GLFWwindow* w,double x,double y){
    bool down=!(ImGui::GetCurrentContext() && ImGui::GetIO().WantCaptureMouse) && glfwGetMouseButton(w,GLFW_MOUSE_BUTTON_LEFT)==GLFW_PRESS;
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
    float velocity=.35f, ratio=1.f, radius=.9f, inclination=.6f, offset=.4f;
    float starSize=3.f, brightness=.8f;
    int requested=n, threads=256; bool tiled=true;
    float history[120]={}; int historyIndex=0;
    float fps=0, avgMs=0;
    auto reset=[&](int size){
        if(resource){ CUDA_CHECK(cudaGraphicsUnregisterResource(resource)); resource=nullptr; }
        if(particles) CUDA_CHECK(cudaFree(particles));
        if(accelerations) CUDA_CHECK(cudaFree(accelerations));
        n=size; step=0;
        std::vector<Particle> initial(n); generateGalaxy(initial,0,n/2,-1.5f,-offset/2,0,velocity*2*ratio/(1+ratio),0,0,radius,1.f,.2f,1.f,42);
        generateGalaxy(initial,n/2,n-n/2,1.5f,offset/2,0,-velocity*2/(1+ratio),0,0,radius,ratio,inclination,-1.f,84);
        CUDA_CHECK(cudaMalloc(&particles,n*sizeof(Particle)));
        CUDA_CHECK(cudaMalloc(&accelerations,n*sizeof(Acceleration)));
        CUDA_CHECK(cudaMemcpy(particles,initial.data(),n*sizeof(Particle),cudaMemcpyHostToDevice));
        glBindBuffer(GL_ARRAY_BUFFER,vbo); glBufferData(GL_ARRAY_BUFFER,n*sizeof(float4),nullptr,GL_DYNAMIC_DRAW);
        CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&resource,vbo,cudaGraphicsRegisterFlagsWriteDiscard));
    };
    reset(n);
    glEnable(GL_PROGRAM_POINT_SIZE); glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA,GL_ONE);
    glfwSetScrollCallback(w,scroll); glfwSetCursorPosCallback(w,cursor); glfwSwapInterval(1);
    IMGUI_CHECKVERSION(); ImGui::CreateContext(); ImGui::StyleColorsDark();
    ImGui::GetIO().IniFilename=nullptr;
    ImGui_ImplGlfw_InitForOpenGL(w,true); ImGui_ImplOpenGL3_Init("#version 330 core");
    cudaEvent_t start,stop; CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
    bool paused=false; int substeps=4; bool previous[GLFW_KEY_LAST+1]={};
    auto pressed=[&](int key){ bool now=glfwGetKey(w,key)==GLFW_PRESS; bool edge=now&&!previous[key]; previous[key]=now; return edge; };
    double last=glfwGetTime(); int frames=0,physicsSamples=0; double sumMs=0;
    printf("Controls: Space pause | R reset | 1-4 particle count | Up/Down speed | Drag rotate | Scroll zoom | Esc exit\n");
    while(!glfwWindowShouldClose(w)){
        glfwPollEvents();
        if(pressed(GLFW_KEY_ESCAPE)) glfwSetWindowShouldClose(w,GL_TRUE);
        if(pressed(GLFW_KEY_SPACE) && !ImGui::GetIO().WantCaptureKeyboard) paused=!paused;
        if(pressed(GLFW_KEY_R) && !ImGui::GetIO().WantCaptureKeyboard) reset(n);
        if(pressed(GLFW_KEY_1) && !ImGui::GetIO().WantCaptureKeyboard) { requested=10000; reset(requested); }
        if(pressed(GLFW_KEY_2) && !ImGui::GetIO().WantCaptureKeyboard) { requested=25000; reset(requested); }
        if(pressed(GLFW_KEY_3) && !ImGui::GetIO().WantCaptureKeyboard) { requested=50000; reset(requested); }
        if(pressed(GLFW_KEY_4) && !ImGui::GetIO().WantCaptureKeyboard) { requested=100000; reset(requested); }
        if(pressed(GLFW_KEY_UP)) substeps=std::min(16,substeps+1);
        if(pressed(GLFW_KEY_DOWN)) substeps=std::max(1,substeps-1);
        int width,height; glfwGetFramebufferSize(w,&width,&height);
        if(width<=0 || height<=0){ glfwWaitEventsTimeout(0.1); continue; }
        ImGui_ImplOpenGL3_NewFrame(); ImGui_ImplGlfw_NewFrame(); ImGui::NewFrame();
        ImGui::SetNextWindowSize(ImVec2(350,650),ImGuiCond_FirstUseEver);
        ImGui::Begin("Galaxy Lab v0.3");
        if(ImGui::Button(paused?"Resume":"Pause")) paused=!paused;
        ImGui::SameLine(); bool single=ImGui::Button("Single step"); if(single) paused=true;
        ImGui::SameLine(); if(ImGui::Button("Reset")) reset(n);
        ImGui::Text("Initial conditions (apply to restart)");
        ImGui::SliderInt("Particles",&requested,1000,100000);
        ImGui::SliderFloat("Approach speed",&velocity,.05f,1.f);
        ImGui::SliderFloat("Mass B / A",&ratio,.2f,2.f);
        ImGui::SliderFloat("Radius",&radius,.3f,1.2f);
        ImGui::SliderFloat("Inclination B",&inclination,0.f,1.57f);
        ImGui::SliderFloat("Impact offset",&offset,0.f,2.f);
        if(ImGui::Button("Head-on")) {offset=0;ratio=1;velocity=.35f;}
        ImGui::SameLine(); if(ImGui::Button("Grazing")) {offset=1.5f;ratio=1;velocity=.35f;}
        ImGui::SameLine(); if(ImGui::Button("Unequal")) {offset=.4f;ratio=.35f;velocity=.35f;}
        if(ImGui::Button("Apply and restart")) reset(requested);
        ImGui::Separator(); ImGui::Checkbox("Shared-memory tiled",&tiled);
        const int sizes[]={64,128,256,512,1024};
        if(ImGui::BeginCombo("Threads/block",std::to_string(threads).c_str())) {
            for(int b:sizes) if(ImGui::Selectable(std::to_string(b).c_str(),threads==b)) threads=b;
            ImGui::EndCombo();
        }
        ImGui::SliderInt("Steps/frame",&substeps,1,16);
        ImGui::Text("Effective steps/frame: %d",n>=50000?std::min(substeps,2):substeps);
        ImGui::SliderFloat("Star size",&starSize,1.f,8.f);
        ImGui::SliderFloat("Brightness",&brightness,.1f,2.f);
        ImGui::SliderFloat("Camera distance",&camera.distance,.8f,60.f);
        ImGui::Separator(); ImGui::Text("Particles: %d | Step: %lld",n,step);
        ImGui::Text("FPS: %.1f | Physics: %.3f ms",fps,avgMs);
        ImGui::Text("Interactions/s: %.2f billion",avgMs>0?double(n)*(n-1)/avgMs/1e6:0.0);
        ImGui::PlotLines("Physics ms",history,120,historyIndex,nullptr,0.f,FLT_MAX,ImVec2(0,65));
        ImGui::End();
        int blocks=(n+threads-1)/threads;
        if(!paused || single){
            // Limit expensive workloads to one step per frame by default.
            int actual=single?1:(n>=50000?std::min(substeps,2):substeps);
            CUDA_CHECK(cudaEventRecord(start));
            for(int k=0;k<actual;k++){
                if(tiled) computeForcesGPU<<<blocks,threads,threads*sizeof(float4)>>>(particles,accelerations,n);
                else naiveForces<<<blocks,threads>>>(particles,accelerations,n);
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
        glUniform1f(glGetUniformLocation(program,"starSize"),starSize);
        glUniform1f(glGetUniformLocation(program,"brightness"),brightness);
        glBindVertexArray(vao); glDrawArrays(GL_POINTS,0,n);
        ImGui::Render(); ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData()); glfwSwapBuffers(w);
        frames++; double now=glfwGetTime();
        if(now-last>=0.5){ fps=frames/(now-last); avgMs=physicsSamples?sumMs/physicsSamples:0; if(physicsSamples){history[historyIndex]=avgMs;historyIndex=(historyIndex+1)%120;} char title[256]; snprintf(title,sizeof(title),"CUDA Galaxy | %d particles | %.1f FPS | %.3f ms/step | step %lld | %s",n,frames/(now-last),physicsSamples?sumMs/physicsSamples:0.0,step,paused?"PAUSED":"LIVE"); glfwSetWindowTitle(w,title); frames=0; sumMs=0; physicsSamples=0; last=now; }
    }
    CUDA_CHECK(cudaGraphicsUnregisterResource(resource)); CUDA_CHECK(cudaFree(particles)); CUDA_CHECK(cudaFree(accelerations));
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    ImGui_ImplOpenGL3_Shutdown(); ImGui_ImplGlfw_Shutdown(); ImGui::DestroyContext();
    glDeleteBuffers(1,&vbo); glDeleteVertexArrays(1,&vao); glDeleteProgram(program); glfwDestroyWindow(w); glfwTerminate(); return 0;
}
