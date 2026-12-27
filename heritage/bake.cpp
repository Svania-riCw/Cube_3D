// UV-space photogrammetry texture fusion. The photo depth buffer includes all
// triangles so a surface cannot sample pixels hidden behind an intervening wall.
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
using namespace std;
struct V{float x,y,z;
 V operator*(float s) const {return {x*s,y*s,z*s};}
 V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 float dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
 V norm()const{return *this*(1.f/sqrtf(dot(*this)+1e-18f));}
};
struct Face{int a,b,c;};
template<typename F> inline void raster(V a,V b,V c,int w,int h,F f){
 int l=max(0,int(ceil(min({a.x,b.x,c.x})))),r=min(w-1,int(floor(max({a.x,b.x,c.x}))));
 int t=max(0,int(ceil(min({a.y,b.y,c.y})))),d=min(h-1,int(floor(max({a.y,b.y,c.y}))));
 if(l>r||t>d)return;
 V u=b-a,v=c-a;
 float det=u.x*v.y-u.y*v.x;
 if(abs(det)<1e-8f)return;
 float m=1.f/det;
 for(int y=t;y<=d;y++)for(int x=l;x<=r;x++){
   float b1=((x-a.x)*v.y-(y-a.y)*v.x)*m,b2=((y-a.y)*u.x-(x-a.x)*u.y)*m;
   if(b1>=-1e-5f&&b2>=-1e-5f&&b1+b2<=1.00001f)f(y*w+x,1-b1-b2,b1,b2);
 }
}
struct Sample{V p,n,rgb;float weight;};
extern "C" void init(int W,int k,V* p,V* uv,Face* fs,Sample* m){
 for(int j=0;j<k;j++){
  auto [a,b,c]=fs[j];V n=(p[b]-p[a]).cross(p[c]-p[a]).norm();
  raster(uv[a],uv[b],uv[c],W,W,[&](int i,float u,float v,float w){m[i].p=p[a]*u+p[b]*v+p[c]*w;m[i].n=n;});
 }
}
extern "C" void blend(int W,int v,int k,V* p,Face* fs,Sample* sm,float* P,V* center,int w,int h,unsigned char* img){
 auto project=[&](V a){return V{P[0]*a.x+P[1]*a.y+P[2]*a.z+P[3],P[4]*a.x+P[5]*a.y+P[6]*a.z+P[7],P[8]*a.x+P[9]*a.y+P[10]*a.z+P[11]};};
 vector<V> proj(v);
 for(int j=0;j<v;j++){V a=project(p[j]);proj[j]={a.x/a.z-.5f,a.y/a.z-.5f,1.f/a.z};}
 vector<float> buf(w*h,0.f);
 for(int j=0;j<k;j++){
  auto t=fs[j];auto a=proj[t.a],b=proj[t.b],c=proj[t.c];
  if(min({a.z,b.z,c.z})<=0||max({a.z,b.z,c.z})>100.f)continue;
  raster(a,b,c,w,h,[&](int i,float x,float y,float z){buf[i]=max(buf[i],x*a.z+y*b.z+z*c.z);});
 }
 #pragma omp parallel for num_threads(6) schedule(static)
 for(int i=0;i<W*W;i++){
  auto &s=sm[i]; V d=*center-s.p;float co=s.n.dot(d);
  if(co<=0)continue;
  V a=project(s.p);if(a.z<.04f)continue;
  float x=a.x/a.z-.5f,y=a.y/a.z-.5f;
  if(x<3||x>w-5||y<3||y>h-5)continue;
  int u=int(x),v=int(y);
  float z=buf[int(y+.5f)*w+int(x+.5f)];
  if(z<=0||a.z>1.f/z+.0065f+.002f*a.z)continue;
  float d2=d.dot(d);co=co*co/d2;
  if(co<.023f)continue;
  float quality=min(1.f,min({x,y,w-x,h-y})*.014f)*co;
  float wt=quality*quality*quality/(.05f+d2);
  if(wt<s.weight*.007f)continue;
  auto src=img+3*(v*w+u);
  x-=u;y-=v;
  auto col=[&](int j){return (1-y)*((1-x)*src[j]+x*src[j+3])+y*((1-x)*src[j+w*3]+x*src[j+w*3+3]);};
  V color{col(2),col(1),col(0)};
  if(color.x+color.y+color.z<9)continue;
  s.rgb=s.rgb+color*wt;s.weight+=wt;
 }
}
extern "C" void preview(int W,int H,int k,V* p,V* uv,Face* fs,int A,unsigned char* tex,unsigned char* rgb){
 vector<float> z(W*H,-100.f);
 for(int j=0;j<k;j++){
  auto [a,b,c]=fs[j];V n=(p[b]-p[a]).cross(p[c]-p[a]).norm();
  raster(p[a],p[b],p[c],W,H,[&](int i,float x,float y,float h){
   float d=p[a].z*x+p[b].z*y+p[c].z*h;
   if(d<z[i])return;
   z[i]=d;V st=uv[a]*x+uv[b]*y+uv[c]*h;
   int s=clamp(int(st.x*A),0,A-1),t=clamp(int(st.y*A),0,A-1);
   for(int l=0;l<3;l++)rgb[3*i+l]=tex[3*(t*A+s)+l];
  });
 }
}
