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
#include <filesystem>
#include <ctime>
#include <thread>
#include "validation_panel.h"

constexpr float G = 1.0f;
constexpr float SOFTENING = 0.01f;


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
            #pragma unroll 4
            for (int k = 0; k < tileSize; k++)
            {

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
// Kick-drift-kick leapfrog; acceleration is cached at the current position.
__global__ void kickDrift(Particle* p, const Acceleration* a, int n, float dt) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    p[i].vx+=0.5f*dt*a[i].ax; p[i].vy+=0.5f*dt*a[i].ay; p[i].vz+=0.5f*dt*a[i].az;
    p[i].x+=dt*p[i].vx; p[i].y+=dt*p[i].vy; p[i].z+=dt*p[i].vz;
}
__global__ void finishKick(Particle* p, const Acceleration* a, int n, float dt) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    p[i].vx+=0.5f*dt*a[i].ax; p[i].vy+=0.5f*dt*a[i].ay; p[i].vz+=0.5f*dt*a[i].az;
}
__global__ void eulerStep(Particle* p,const Acceleration* a,int n,float dt){
 int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return;
 p[i].vx+=dt*a[i].ax; p[i].vy+=dt*a[i].ay; p[i].vz+=dt*a[i].az;
 p[i].x+=dt*p[i].vx; p[i].y+=dt*p[i].vy; p[i].z+=dt*p[i].vz;
}
struct Diagnostic { double kinetic, potential, px, py, pz, lx, ly, lz; };
// Each thread evaluates one particle's contribution. Count each pair once.
__global__ void measureDiagnostics(const Particle* p, Diagnostic* out, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    double x=p[i].x,y=p[i].y,z=p[i].z,m=p[i].mass;
    double vx=p[i].vx,vy=p[i].vy,vz=p[i].vz;
    Diagnostic d{};
    d.kinetic=0.5*m*(vx*vx+vy*vy+vz*vz);
    d.px=m*vx; d.py=m*vy; d.pz=m*vz;
    d.lx=m*(y*vz-z*vy); d.ly=m*(z*vx-x*vz); d.lz=m*(x*vy-y*vx);
    // Float pair arithmetic for throughput; double accumulation for diagnostics.
    for(int j=0;j<n;j++) {
        if(j==i) continue;
        float dx=p[j].x-p[i].x,dy=p[j].y-p[i].y,dz=p[j].z-p[i].z;
        d.potential-=0.5*double(G)*m*p[j].mass*rsqrtf(dx*dx+dy*dy+dz*dz+SOFTENING*SOFTENING);
    }
    out[i]=d;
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
uniform float glow;
out vec3 tint;
void main(){
    gl_Position=mvp*vec4(particle.xyz,1.0);
    bool core=gl_VertexID==0 || gl_VertexID==count/2;
    tint=particle.w<0.5 ? vec3(0.32,0.62,1.0) : vec3(1.0,0.48,0.16);
    if(core) tint=mix(tint,vec3(1.0),0.65);
    float variation=0.75+0.5*fract(sin(float(gl_VertexID)*12.9898)*43758.5453);
    gl_PointSize=core ? starSize*5.0 : starSize*variation*(1.0+glow);
}
)GLSL";
static const char* fragmentSource = R"GLSL(#version 330 core
in vec3 tint;
out vec4 color;
uniform float brightness;
uniform float glow;
void main(){
    float r=length(gl_PointCoord-vec2(0.5))*2.0;
    if(r>1.0) discard;
    float a=exp(-4.0*r*r)*(1.0-smoothstep(0.65,1.0,r));
    float halo=exp(-2.0*r*r)*(1.0-smoothstep(0.5,1.0,r));
    float center=exp(-18.0*r*r);
    color=vec4(mix(tint,vec3(1.0),center*0.55),brightness*(a+glow*halo*0.3)/(1.0+glow));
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
    float dt=.0005f, pendingDt=.0005f; bool leapfrog=true, pendingLeapfrog=true;
    std::string sciencePath, scienceStatus;
    std::ofstream science;
    bool accelerationReady=false, diagnosticsAuto=false, diagnosticsRequested=false;
    long long diagnosticStep=-1;
    Diagnostic current{}, baseline{};
    double separation=0, energyError=0, momentumError=0, angularError=0;
    std::vector<float> energyHistory, momentumHistory, separationHistory;
    Diagnostic* deviceDiagnostics=nullptr;
    auto sampleDiagnostics=[&](){
        measureDiagnostics<<<(n+255)/256,256>>>(particles,deviceDiagnostics,n);
        CUDA_CHECK(cudaGetLastError());
        std::vector<Diagnostic> host(n);
        CUDA_CHECK(cudaMemcpy(host.data(),deviceDiagnostics,n*sizeof(Diagnostic),cudaMemcpyDeviceToHost));
        current={};
        for(const auto& d:host){current.kinetic+=d.kinetic;current.potential+=d.potential;current.px+=d.px;current.py+=d.py;current.pz+=d.pz;current.lx+=d.lx;current.ly+=d.ly;current.lz+=d.lz;}
        Particle cores[2];
        CUDA_CHECK(cudaMemcpy(&cores[0],particles,sizeof(Particle),cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&cores[1],particles+n/2,sizeof(Particle),cudaMemcpyDeviceToHost));
        separation=std::hypot(std::hypot(double(cores[0].x)-cores[1].x,double(cores[0].y)-cores[1].y),double(cores[0].z)-cores[1].z);
        if(step==0) baseline=current;
        double e0=baseline.kinetic+baseline.potential;
        energyError=(current.kinetic+current.potential-e0)/std::max(std::abs(e0),1e-12);
        momentumError=std::hypot(std::hypot(current.px-baseline.px,current.py-baseline.py),current.pz-baseline.pz);
        angularError=std::hypot(std::hypot(current.lx-baseline.lx,current.ly-baseline.ly),current.lz-baseline.lz);
        diagnosticStep=step;
        if(science){science<<std::setprecision(17)<<step<<','<<step*double(dt)<<','<<n<<','<<(leapfrog?"KDK":"Euler")<<','<<dt<<','<<current.kinetic<<','<<current.potential<<','<<current.kinetic+current.potential<<','<<100*energyError<<','<<momentumError<<','<<angularError<<','<<separation<<'\n'; science.flush(); if(!science) scienceStatus="CSV write failed";}
        auto append=[](std::vector<float>& h,float v){if(h.size()>=240)h.erase(h.begin());h.push_back(v);};
        append(energyHistory,float(100*energyError));append(momentumHistory,float(momentumError));append(separationHistory,float(separation));
    };
    float velocity=.35f, ratio=1.f, radius=.9f, inclination=.6f, offset=.4f;
    float starSize=3.f, brightness=1.1f, glow=.5f;
    bool showPanel=true, fullscreen=false, capture=false, vsync=true;
    int oldX=0,oldY=0,oldW=1280,oldH=800;
    std::string captureStatus;
    int requested=n, threads=512; bool tiled=true;
    float history[120]={}; int historyIndex=0;
    float fps=0, avgMs=0;
    ValidationPanel validation(argv[0]);
    auto reset=[&](int size){
        if(validation.busy)return;
        if(resource){ CUDA_CHECK(cudaGraphicsUnregisterResource(resource)); resource=nullptr; }
        if(particles) CUDA_CHECK(cudaFree(particles));
        if(accelerations) CUDA_CHECK(cudaFree(accelerations));
        n=size; step=0; accelerationReady=false;
        dt=pendingDt; leapfrog=pendingLeapfrog;
        science.close(); science.clear();
        try { std::filesystem::create_directories("results");
          static unsigned run=0;
          do { sciencePath="results/science_"+std::to_string(std::time(nullptr))+"_"+std::to_string(++run)+".csv"; } while(std::filesystem::exists(sciencePath));
          science.open(sciencePath);
          if(science) science<<"step,time,particles,integrator,dt,kinetic,potential,total,energy_drift_percent,momentum_drift,angular_drift,core_separation\n";
          scienceStatus=science?sciencePath:"Cannot open science CSV";
        } catch(const std::exception& e){scienceStatus=e.what();}
        if(deviceDiagnostics) CUDA_CHECK(cudaFree(deviceDiagnostics));
        CUDA_CHECK(cudaMalloc(&deviceDiagnostics,n*sizeof(Diagnostic)));
        energyHistory.clear(); momentumHistory.clear(); separationHistory.clear();
        std::vector<Particle> initial(n); generateGalaxy(initial,0,n/2,-1.5f,-offset/2,0,velocity*2*ratio/(1+ratio),0,0,radius,1.f,.2f,1.f,42);
        generateGalaxy(initial,n/2,n-n/2,1.5f,offset/2,0,-velocity*2/(1+ratio),0,0,radius,ratio,inclination,-1.f,84);
        CUDA_CHECK(cudaMalloc(&particles,n*sizeof(Particle)));
        CUDA_CHECK(cudaMalloc(&accelerations,n*sizeof(Acceleration)));
        CUDA_CHECK(cudaMemcpy(particles,initial.data(),n*sizeof(Particle),cudaMemcpyHostToDevice));
        sampleDiagnostics();
        glBindBuffer(GL_ARRAY_BUFFER,vbo); glBufferData(GL_ARRAY_BUFFER,n*sizeof(float4),nullptr,GL_DYNAMIC_DRAW);
        CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&resource,vbo,cudaGraphicsRegisterFlagsWriteDiscard));
    };
    reset(n);
    glEnable(GL_PROGRAM_POINT_SIZE); glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA,GL_ONE);
    glfwSetScrollCallback(w,scroll); glfwSetCursorPosCallback(w,cursor); glfwSwapInterval(1);
    IMGUI_CHECKVERSION(); ImGui::CreateContext(); ImGui::StyleColorsDark();
    ImGui::GetIO().IniFilename=nullptr;
    ImGui::GetIO().Fonts->AddFontDefault();
    ImGuiStyle& style=ImGui::GetStyle();
    style.WindowRounding=12; style.FrameRounding=6; style.GrabRounding=6;
    style.WindowPadding=ImVec2(14,14); style.FramePadding=ImVec2(8,6);
    style.ItemSpacing=ImVec2(8,9); style.WindowBorderSize=1;
    style.Colors[ImGuiCol_WindowBg]=ImVec4(.055f,.075f,.12f,.97f);
    style.Colors[ImGuiCol_TitleBgActive]=ImVec4(.12f,.22f,.36f,1);
    style.Colors[ImGuiCol_Button]=ImVec4(.13f,.26f,.43f,1);
    style.Colors[ImGuiCol_FrameBg]=ImVec4(.10f,.15f,.23f,1);
    style.Colors[ImGuiCol_Header]=ImVec4(.13f,.24f,.38f,1);
    auto toggleFullscreen=[&](){
        if(!fullscreen){ glfwGetWindowPos(w,&oldX,&oldY); glfwGetWindowSize(w,&oldW,&oldH);
            GLFWmonitor* m=glfwGetPrimaryMonitor(); if(!m) return;
            const GLFWvidmode* mode=glfwGetVideoMode(m); if(!mode) return;
            glfwSetWindowMonitor(w,m,0,0,mode->width,mode->height,mode->refreshRate); fullscreen=true;
        } else { glfwSetWindowMonitor(w,nullptr,oldX,oldY,oldW,oldH,GLFW_DONT_CARE); fullscreen=false; }
        glfwSwapInterval(vsync?1:0);
    };
    ImGui_ImplGlfw_InitForOpenGL(w,true); ImGui_ImplOpenGL3_Init("#version 330 core");
    cudaEvent_t start,stop; CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
    bool paused=true; int substeps=1; bool previous[GLFW_KEY_LAST+1]={};
    auto pressed=[&](int key){ bool now=glfwGetKey(w,key)==GLFW_PRESS; bool edge=now&&!previous[key]; previous[key]=now; return edge; };
    double last=glfwGetTime(); int frames=0,physicsSamples=0; double sumMs=0;
    printf("Controls: Space pause | R reset | 1-4 particle count | Up/Down speed | Drag rotate | Scroll zoom | Esc exit\n");
    while(!glfwWindowShouldClose(w)){
        glfwPollEvents();
        validation.poll();
        if(pressed(GLFW_KEY_F11)) toggleFullscreen();
        if(pressed(GLFW_KEY_H) && !ImGui::GetIO().WantCaptureKeyboard) showPanel=!showPanel;
        if(pressed(GLFW_KEY_F12)) capture=true;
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
        bool single=false;
        if(showPanel){
        ImGui::SetNextWindowPos(ImVec2(18,18),ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(580, std::min(760.f,ImGui::GetIO().DisplaySize.y-36.f)),ImGuiCond_FirstUseEver);
        ImGui::Begin("GALAXY LAB  /  1.0", &showPanel);
        ImGui::SetWindowFontScale(1.35f);
        ImGui::TextColored(ImVec4(.42f,.78f,1,1),"CUDA  /  LIVE SIMULATION");
        ImGui::Text("%s   |   %d particles",paused?"PAUSED":"RUNNING",n);
        ImGui::Text("%.1f FPS    %.3f ms / step",fps,avgMs);
        ImGui::Text("Step %lld   |   Time %.3f",step,step*double(dt));
        if(ImGui::Button(paused?"Play":"Pause",ImVec2(100,0))) paused=!paused;
        ImGui::SameLine(); single=ImGui::Button("Step"); if(single) paused=true;
        ImGui::SameLine(); if(ImGui::Button("Restart")){reset(n);paused=true;}
        ImGui::Separator();
        if(ImGui::BeginTabBar("sections")){
        if(ImGui::BeginTabItem("Validation")){validation.draw(paused); ImGui::EndTabItem();}
        if(ImGui::BeginTabItem("Scenario")){
        ImGui::TextWrapped("Edit initial conditions, then apply to restart.");
        ImGui::SliderInt("Particles",&requested,1000,100000);
        ImGui::SliderFloat("Approach speed",&velocity,.05f,1.f);
        ImGui::SliderFloat("Mass B / A",&ratio,.2f,2.f);
        ImGui::SliderFloat("Radius",&radius,.3f,1.2f);
        ImGui::SliderFloat("Inclination B",&inclination,0.f,1.57f);
        ImGui::SliderFloat("Impact offset",&offset,0.f,2.f);
        if(ImGui::Button("Head-on")){offset=0;ratio=1;velocity=.35f;}
        ImGui::SameLine(); if(ImGui::Button("Grazing")){offset=1.5f;ratio=1;velocity=.35f;}
        ImGui::SameLine(); if(ImGui::Button("Unequal")){offset=.4f;ratio=.35f;velocity=.35f;}
        if(ImGui::Button("Apply and restart",ImVec2(-1,0))){reset(requested);paused=true;}
        ImGui::EndTabItem(); }
        if(ImGui::BeginTabItem("Rendering")){
        ImGui::SliderFloat("Star size",&starSize,1.f,8.f);
        ImGui::SliderFloat("Exposure",&brightness,.1f,3.f);
        ImGui::SliderFloat("Glow",&glow,0.f,2.f);
        ImGui::SliderFloat("Camera distance",&camera.distance,.8f,60.f);
        if(ImGui::Button("Reset camera")) camera=Camera{};
        if(ImGui::Checkbox("VSync",&vsync)) glfwSwapInterval(vsync?1:0);
        if(ImGui::Button(fullscreen?"Windowed":"Fullscreen")) toggleFullscreen();
        if(ImGui::Button("Capture screenshot")) capture=true;
        ImGui::TextWrapped("%s",captureStatus.c_str());
        ImGui::EndTabItem(); }
        if(ImGui::BeginTabItem("GPU")){
        ImGui::Checkbox("Shared-memory tiled",&tiled);
        const int sizes[]={64,128,256,512,1024};
        if(ImGui::BeginCombo("Threads/block",std::to_string(threads).c_str())){
            for(int b:sizes) if(ImGui::Selectable(std::to_string(b).c_str(),threads==b)) threads=b;
            ImGui::EndCombo(); }
        ImGui::SliderInt("Steps/frame",&substeps,1,16);
        ImGui::Text("Effective steps/frame: %d",n>=50000?std::min(substeps,2):substeps);
        ImGui::Text("Blocks: %d",(n+threads-1)/threads);
        ImGui::Text("Interactions/s: %.2f billion",avgMs>0?double(n)*(n-1)/avgMs/1e6:0.0);
        ImGui::PlotLines("##physics",history,120,historyIndex,"Physics ms / step",0.f,FLT_MAX,ImVec2(-1,130));
        ImGui::EndTabItem(); }
        if(ImGui::BeginTabItem("Science")){
        ImGui::Text("%s | dt = %.5f",leapfrog?"Leapfrog KDK":"Semi-implicit Euler",dt);
        ImGui::Checkbox("Use leapfrog (next run)",&pendingLeapfrog);
        ImGui::SliderFloat("dt (next run)",&pendingDt,.00025f,.004f,"%.5f");
        if(ImGui::Button("Apply integrator and restart")){reset(n);paused=true;}
        ImGui::TextWrapped("CSV: %s",scienceStatus.c_str());
        ImGui::Text("Sample step: %lld",diagnosticStep);
        ImGui::Text("Kinetic: %.8g",current.kinetic);
        ImGui::Text("Potential: %.8g",current.potential);
        ImGui::Text("Total: %.8g",current.kinetic+current.potential);
        ImGui::Text("Energy drift: %+.5g %%",100*energyError);
        ImGui::Text("Momentum drift: %.5g",momentumError);
        ImGui::Text("Angular momentum drift: %.5g",angularError);
        ImGui::Text("Core separation: %.5g",separation);
        if(ImGui::Button("Sample now")) diagnosticsRequested=true;
        ImGui::Checkbox("Auto sample every 250 steps",&diagnosticsAuto);
        ImGui::TextWrapped("Diagnostics are O(N^2), excluded from physics timing. Momentum drift is absolute; plots use sample index.");
        if(!energyHistory.empty()) ImGui::PlotLines("Energy drift %",energyHistory.data(),int(energyHistory.size()),0,nullptr,FLT_MAX,FLT_MAX,ImVec2(-1,75));
        if(!momentumHistory.empty()) ImGui::PlotLines("Momentum drift",momentumHistory.data(),int(momentumHistory.size()),0,nullptr,FLT_MAX,FLT_MAX,ImVec2(-1,75));
        if(!separationHistory.empty()) ImGui::PlotLines("Core separation",separationHistory.data(),int(separationHistory.size()),0,nullptr,FLT_MAX,FLT_MAX,ImVec2(-1,75));
        ImGui::EndTabItem(); }
        ImGui::EndTabBar(); }
        ImGui::Separator(); ImGui::TextWrapped("Drag: orbit | Scroll: zoom | H: panel | F11: fullscreen | F12: capture");
        ImGui::End(); }
        int blocks=(n+threads-1)/threads;
        if(validation.busy){paused=true;single=false;}
        if(!validation.busy && (!paused || single)){
            // Limit expensive workloads to one step per frame by default.
            int actual=single?1:(n>=50000?std::min(substeps,2):substeps);
            CUDA_CHECK(cudaEventRecord(start));
            auto forces=[&](){
                if(tiled) computeForcesGPU<<<blocks,threads,threads*sizeof(float4)>>>(particles,accelerations,n);
                else naiveForces<<<blocks,threads>>>(particles,accelerations,n);
                CUDA_CHECK(cudaGetLastError());
            };
            if(leapfrog && !accelerationReady){forces();accelerationReady=true;}
            for(int k=0;k<actual;k++){
                if(leapfrog){
                    kickDrift<<<blocks,threads>>>(particles,accelerations,n,dt); CUDA_CHECK(cudaGetLastError());
                    forces();
                    finishKick<<<blocks,threads>>>(particles,accelerations,n,dt); CUDA_CHECK(cudaGetLastError());
                } else { forces(); eulerStep<<<blocks,threads>>>(particles,accelerations,n,dt); CUDA_CHECK(cudaGetLastError()); }
            }
            CUDA_CHECK(cudaEventRecord(stop)); CUDA_CHECK(cudaEventSynchronize(stop));
            float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop)); sumMs+=ms; physicsSamples+=actual; step+=actual;
        }
        if(!validation.busy && (diagnosticsRequested || (diagnosticsAuto && step-diagnosticStep>=250))){sampleDiagnostics();diagnosticsRequested=false;}
        if(!validation.busy){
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
        glUniform1f(glGetUniformLocation(program,"glow"),glow);
        glBindVertexArray(vao); glDrawArrays(GL_POINTS,0,n);
        } else { glClearColor(.008f,.012f,.025f,1.f);glClear(GL_COLOR_BUFFER_BIT); }
        ImGui::Render(); ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        if(capture && !validation.busy){
            capture=false;
            try {
                std::filesystem::create_directories("screenshots");
                std::string path="screenshots/galaxy_"+std::to_string(std::time(nullptr))+"_"+std::to_string(step)+".ppm";
                std::vector<unsigned char> pixels(size_t(width)*height*3);
                glPixelStorei(GL_PACK_ALIGNMENT,1); glReadBuffer(GL_BACK);
                glReadPixels(0,0,width,height,GL_RGB,GL_UNSIGNED_BYTE,pixels.data());
                glPixelStorei(GL_PACK_ALIGNMENT,4);
                std::ofstream out(path,std::ios::binary); out<<"P6\n"<<width<<" "<<height<<"\n255\n";
                for(int y=height-1;y>=0;--y) out.write(reinterpret_cast<const char*>(pixels.data()+size_t(y)*width*3),size_t(width)*3);
                out.close(); captureStatus=out?"Saved: "+path:"Screenshot write failed";
            } catch(const std::exception& e){captureStatus=e.what();}
            printf("%s\n",captureStatus.c_str());
        }
        glfwSwapBuffers(w);
        if(validation.busy) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        frames++; double now=glfwGetTime();
        if(now-last>=0.5){ fps=frames/(now-last); avgMs=physicsSamples?sumMs/physicsSamples:0; if(physicsSamples){history[historyIndex]=avgMs;historyIndex=(historyIndex+1)%120;} char title[256]; snprintf(title,sizeof(title),"CUDA Galaxy | %d particles | %.1f FPS | %.3f ms/step | step %lld | %s",n,frames/(now-last),physicsSamples?sumMs/physicsSamples:0.0,step,paused?"PAUSED":"LIVE"); glfwSetWindowTitle(w,title); frames=0; sumMs=0; physicsSamples=0; last=now; }
    }
    if(validation.busy) validation.job.wait();
    CUDA_CHECK(cudaFree(deviceDiagnostics));
    CUDA_CHECK(cudaGraphicsUnregisterResource(resource)); CUDA_CHECK(cudaFree(particles)); CUDA_CHECK(cudaFree(accelerations));
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    ImGui_ImplOpenGL3_Shutdown(); ImGui_ImplGlfw_Shutdown(); ImGui::DestroyContext();
    glDeleteBuffers(1,&vbo); glDeleteVertexArrays(1,&vao); glDeleteProgram(program); glfwDestroyWindow(w); glfwTerminate(); return 0;
}
