#define NOMINMAX
#include <cuda_runtime.h>
#include <omp.h>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include "../include/galaxy.h"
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

using State=std::vector<Particle>;
using Clock=std::chrono::steady_clock;
struct GPU {
 int n,b; bool tiled; Particle* p=nullptr; Acceleration* a=nullptr; Diagnostic* d=nullptr;
 GPU(const State& s,int block,bool t):n(int(s.size())),b(block),tiled(t){
 CUDA_CHECK(cudaMalloc(&p,n*sizeof(Particle))); CUDA_CHECK(cudaMalloc(&a,n*sizeof(Acceleration))); CUDA_CHECK(cudaMalloc(&d,n*sizeof(Diagnostic))); reset(s); }
 ~GPU(){cudaFree(p);cudaFree(a);cudaFree(d);}
 GPU(const GPU&)=delete;
 void reset(const State& s){CUDA_CHECK(cudaMemcpy(p,s.data(),n*sizeof(Particle),cudaMemcpyHostToDevice));}
 int blocks() const{return (n+b-1)/b;}
 void force(){if(tiled)computeForcesGPU<<<blocks(),b,b*sizeof(float4)>>>(p,a,n);else naiveForces<<<blocks(),b>>>(p,a,n); CUDA_CHECK(cudaGetLastError());}
 void step(float dt,bool k){if(k){kickDrift<<<blocks(),b>>>(p,a,n,dt);force();finishKick<<<blocks(),b>>>(p,a,n,dt);}else{force();eulerStep<<<blocks(),b>>>(p,a,n,dt);} CUDA_CHECK(cudaGetLastError());}
 State read(){State s(n);CUDA_CHECK(cudaMemcpy(s.data(),p,n*sizeof(Particle),cudaMemcpyDeviceToHost));return s;}
 Diagnostic sample(){measureDiagnostics<<<blocks(),b>>>(p,d,n);CUDA_CHECK(cudaGetLastError());std::vector<Diagnostic> v(n);CUDA_CHECK(cudaMemcpy(v.data(),d,n*sizeof(Diagnostic),cudaMemcpyDeviceToHost));Diagnostic r{};for(auto x:v){r.kinetic+=x.kinetic;r.potential+=x.potential;r.px+=x.px;r.py+=x.py;r.pz+=x.pz;r.lx+=x.lx;r.ly+=x.ly;r.lz+=x.lz;}return r;}
};
void cpuForce(const State& s,std::vector<Acceleration>& a){int n=int(s.size());
#pragma omp parallel for schedule(static)
 for(int i=0;i<n;++i){float ax=0,ay=0,az=0;for(int j=0;j<n;++j){if(i==j)continue;float dx=s[j].x-s[i].x,dy=s[j].y-s[i].y,dz=s[j].z-s[i].z;float inv=1.f/std::sqrt(dx*dx+dy*dy+dz*dz+SOFTENING*SOFTENING);float f=G*s[j].mass*inv*inv*inv;ax+=dx*f;ay+=dy*f;az+=dz*f;}a[i]={ax,ay,az};}}
void cpuStep(State& s,std::vector<Acceleration>& a,float dt){cpuForce(s,a);int n=int(s.size());
#pragma omp parallel for schedule(static)
 for(int i=0;i<n;++i){auto& p=s[i];p.vx+=dt*a[i].ax;p.vy+=dt*a[i].ay;p.vz+=dt*a[i].az;p.x+=dt*p.vx;p.y+=dt*p.vy;p.z+=dt*p.vz;}}
double norm(double x,double y,double z){return std::sqrt(x*x+y*y+z*z);}
double separation(const State& s){auto a=s.front(),b=s[s.size()/2];return norm(a.x-b.x,a.y-b.y,a.z-b.z);}
std::ofstream output(const std::filesystem::path& dir,const char* name){std::ofstream f(dir/name);if(!f)throw std::runtime_error("Cannot open output");f<<std::setprecision(12);return f;}
void science(const State& s,const std::filesystem::path& dir){auto f=output(dir,"science.csv");f<<"integrator,dt,step,time,kinetic,potential,total,energy_drift_percent,momentum_drift,angular_drift,core_separation\n";
 for(double dt:{.0005,.001,.002})for(bool k:{false,true}){GPU g(s,256,true);if(k)g.force();auto initial=g.sample();double e0=initial.kinetic+initial.potential;int end=int(std::llround(5/dt)),stride=int(std::llround(.125/dt)); // use common 0.5 interval, exactly divisible by all dt
 stride=int(std::llround(.5/dt));double peak=0;
 for(int i=0;i<=end;++i){if(i)g.step(float(dt),k);if(i%stride==0||i==end){auto d=g.sample();double e=d.kinetic+d.potential,err=100*(e-e0)/std::abs(e0);if(!std::isfinite(err))throw std::runtime_error("Nonfinite energy");peak=std::max(peak,std::abs(err));f<<(k?"leapfrog":"euler")<<','<<dt<<','<<i<<','<<i*dt<<','<<d.kinetic<<','<<d.potential<<','<<e<<','<<err<<','<<norm(d.px-initial.px,d.py-initial.py,d.pz-initial.pz)<<','<<norm(d.lx-initial.lx,d.ly-initial.ly,d.lz-initial.lz)<<','<<separation(g.read())<<'\n';f.flush();if(i==end)printf("%s dt %.5f endpoint %.6f%% sampled peak %.6f%%\n",k?"Leapfrog":"Euler",dt,err,peak);}}}}
void benchmark(const State& s,const std::filesystem::path& dir){auto f=output(dir,"benchmark.csv");f<<"particles,backend,threads_or_block,repeat,steps,wall_ms_per_step,interactions_per_second,max_position_error,max_velocity_error\n";int steps=20;float dt=.001f;State ref=s;std::vector<Acceleration> a(s.size());omp_set_num_threads(1);for(int i=0;i<steps;++i)cpuStep(ref,a,dt);
 auto record=[&](const char* name,int b,int r,double ms,const State& x){double pe=0,ve=0;for(size_t i=0;i<x.size();++i){auto p=x[i],q=ref[i];pe=std::max(pe,norm(p.x-q.x,p.y-q.y,p.z-q.z));ve=std::max(ve,norm(p.vx-q.vx,p.vy-q.vy,p.vz-q.vz));}f<<s.size()<<','<<name<<','<<b<<','<<r<<','<<steps<<','<<ms<<','<<double(s.size())*(s.size()-1)*1000/ms<<','<<pe<<','<<ve<<'\n';f.flush();printf("%s %d repeat %d: %.4f ms/step\n",name,b,r,ms);};
 omp_set_dynamic(0);for(int t:{1,2,4,8,16,24}){omp_set_num_threads(t);State x=s;cpuStep(x,a,dt);for(int r=1;r<=3;++r){x=s;auto start=Clock::now();for(int i=0;i<steps;++i)cpuStep(x,a,dt);double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count()/steps;record("openmp",t,r,ms,x);}}
 for(bool tiled:{false,true})for(int b:{64,128,256,512,1024}){GPU g(s,b,tiled);g.step(dt,false);CUDA_CHECK(cudaDeviceSynchronize());for(int r=1;r<=3;++r){g.reset(s);CUDA_CHECK(cudaDeviceSynchronize());auto start=Clock::now();for(int i=0;i<steps;++i)g.step(dt,false);CUDA_CHECK(cudaDeviceSynchronize());double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count()/steps;record(tiled?"tiled":"naive",b,r,ms,g.read());}}}
void orbit(const std::filesystem::path& dir){auto f=output(dir,"orbit.csv");f<<"integrator,dt,steps,time,position_error,velocity_error,energy_drift_percent\n";double w=std::sqrt(2.0/std::pow(1.0+double(SOFTENING)*SOFTENING,1.5));State s={{-.5f,0,0,0,float(-w*.5),0,1},{.5f,0,0,0,float(w*.5),0,1}};for(double dt:{.002,.001,.0005})for(bool k:{false,true}){GPU g(s,64,true);if(k)g.force();auto d0=g.sample();int n=int(std::llround(5/dt));for(int i=0;i<n;++i)g.step(float(dt),k);auto x=g.read();auto d=g.sample();double t=n*dt,pe=0,ve=0;for(int i=0;i<2;++i){double sign=i?1:-1;pe=std::max(pe,norm(x[i].x-sign*.5*std::cos(w*t),x[i].y-sign*.5*std::sin(w*t),x[i].z));ve=std::max(ve,norm(x[i].vx+sign*.5*w*std::sin(w*t),x[i].vy-sign*.5*w*std::cos(w*t),x[i].vz));}double e0=d0.kinetic+d0.potential;f<<(k?"leapfrog":"euler")<<','<<dt<<','<<n<<','<<t<<','<<pe<<','<<ve<<','<<100*(d.kinetic+d.potential-e0)/std::abs(e0)<<'\n';printf("Orbit %s dt %.5f position error %.8g\n",k?"Leapfrog":"Euler",dt,pe);}}
int main(int argc,char** argv){try{std::string mode=argc>1?argv[1]:"all";int n=argc>2?std::stoi(argv[2]):10000;if(n<4||n>100000|| (mode!="all"&&mode!="science"&&mode!="benchmark"&&mode!="orbit"))throw std::runtime_error("Usage: galaxy_validate [all|science|benchmark|orbit] [4..100000] [output_dir]");std::filesystem::path dir=argc>3?argv[3]:"results/validation_v07";std::filesystem::create_directories(dir);cudaDeviceProp prop{};CUDA_CHECK(cudaGetDeviceProperties(&prop,0));printf("GPU: %s; particles: %d; output: %s\n",prop.name,n,dir.string().c_str());State s(n);initializeGalaxies(s);if(mode=="all"||mode=="orbit")orbit(dir);if(mode=="all"||mode=="benchmark")benchmark(s,dir);if(mode=="all"||mode=="science")science(s,dir);puts("Validation finished. Inspect CSV files; completion is not an accuracy pass.");return 0;}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}}
