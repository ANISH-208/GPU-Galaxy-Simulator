#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <chrono>
#include <omp.h>
#include "../include/galaxy.h"
void force(const std::vector<Particle>& p,std::vector<Acceleration>& a){
 int n=int(p.size());
 #pragma omp parallel for schedule(static)
 for(int i=0;i<n;i++){
 float ax=0,ay=0,az=0;
 for(int j=0;j<n;j++){
 if(i==j)continue;
 float x=p[j].x-p[i].x,y=p[j].y-p[i].y,z=p[j].z-p[i].z;
 float inv=1.f/std::sqrt(x*x+y*y+z*z+.0001f),f=p[j].mass*inv*inv*inv;
 ax+=x*f;ay+=y*f;az+=z*f;
 } a[i]={ax,ay,az};
 }
}
void advance(std::vector<Particle>& p,std::vector<Acceleration>& a){
 force(p,a); int n=int(p.size());
 #pragma omp parallel for schedule(static)
 for(int i=0;i<n;i++){
 auto& q=p[i];q.vx+=.001f*a[i].ax;q.vy+=.001f*a[i].ay;q.vz+=.001f*a[i].az;
 q.x+=.001f*q.vx;q.y+=.001f*q.vy;q.z+=.001f*q.vz;
 }
}
int main(int argc,char** argv){
 int n=argc>1?atoi(argv[1]):10000, steps=argc>2?atoi(argv[2]):20, threads=argc>3?atoi(argv[3]):omp_get_max_threads();
 if(n<4||n>100000||steps<1||threads<1||threads>256)return 1;
 omp_set_dynamic(0);omp_set_num_threads(threads);
 int actual=0;
 #pragma omp parallel
 { 
 #pragma omp single
 actual=omp_get_num_threads();
 }
 std::vector<Particle> p(n);initializeGalaxies(p);auto initial=p;std::vector<Acceleration>a(n);
 advance(p,a);p=initial;
 auto start=std::chrono::steady_clock::now();for(int i=0;i<steps;i++)advance(p,a);
 double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/steps;
 for(auto q:p)if(!std::isfinite(q.x)||!std::isfinite(q.y)||!std::isfinite(q.z)||!std::isfinite(q.vx)||!std::isfinite(q.vy)||!std::isfinite(q.vz))return 2;
 printf("particles,steps,threads,ms_per_step,interactions_per_second\n%d,%d,%d,%.9f,%.9g\n",n,steps,actual,ms,double(n)*(n-1)*1000/ms);
}
