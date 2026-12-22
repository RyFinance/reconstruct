// Orthographic depth and component-ID buffer. Coordinates use pixel centres.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
template<bool maskOnly>
static void draw(int w, int h, int n, int nf, const float* xyz,
                        const int32_t* faces, const uint8_t* colors, const int32_t* ids,
                        uint8_t* out, int32_t* pick, const float* uv,
                        const uint8_t* texture, int tw, int th) {
    std::vector<float> z(maskOnly ? 0 : size_t(w)*h,-INFINITY);
    for(int k=0;k<nf;k++){
        int i=faces[k*3],j=faces[k*3+1],l=faces[k*3+2];
        if(std::min({i,j,l})<0 || std::max({i,j,l})>=n)continue;
        auto a=xyz+i*3, b=xyz+j*3,c=xyz+l*3;
        float ux=b[0]-a[0],uy=b[1]-a[1],vx=c[0]-a[0],vy=c[1]-a[1];
        float det=ux*vy-uy*vx;
        if(!std::isfinite(det) || std::abs(det)<1e-7)continue;
        int x0=int(std::clamp(std::floor(std::min({a[0],b[0],c[0]})),0.f,float(w)));
        int x1=int(std::clamp(std::ceil(std::max({a[0],b[0],c[0]})),0.f,float(w)));
        int y0=int(std::clamp(std::floor(std::min({a[1],b[1],c[1]})),0.f,float(h)));
        int y1=int(std::clamp(std::ceil(std::max({a[1],b[1],c[1]})),0.f,float(h)));
        for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){
            int p=y*w+x;
            if constexpr(maskOnly) {
                if(out[p])continue;
            }
            float dx=x+.5f-a[0],dy=y+.5f-a[1];
            float u=(dx*vy-dy*vx)/det, v=(dy*ux-dx*uy)/det;
            if(u<-.00001f || v<-.00001f || u+v>1.00001f)continue;
            if constexpr(maskOnly) {
                out[p]=1;
                continue;
            }
            float depth=a[2]+u*(b[2]-a[2])+v*(c[2]-a[2]);
            if(depth<z[p])continue;
            z[p]=depth;
            pick[p]=ids[k];
            if(uv && texture && uv[k*6]>=0){
                auto q=uv+k*6;
                float tu=q[0]+u*(q[2]-q[0])+v*(q[4]-q[0]);
                float tv=q[1]+u*(q[3]-q[1])+v*(q[5]-q[1]);
                int sx=int(std::clamp(tu*tw,0.f,float(tw-1)));
                int sy=int(std::clamp((1-tv)*th,0.f,float(th-1)));
                auto tex=texture+3*(sy*tw+sx);
                for(int m=0;m<3;m++)out[p*3+m]=int(tex[m])*colors[k*3+m]/255;
            }else{
                for(int m=0;m<3;m++)out[p*3+m]=colors[k*3+m];
            }
        }
    }
}

extern "C" void render(int w, int h, int n, int nf, const float* xyz,
                       const int32_t* faces, const uint8_t* colors, const int32_t* ids,
                       uint8_t* out, int32_t* pick, const float* uv,
                       const uint8_t* texture, int tw, int th) {
    draw<false>(w,h,n,nf,xyz,faces,colors,ids,out,pick,uv,texture,tw,th);
}

// The fitter needs only the union of projected triangles, not colour or depth.
extern "C" void coverage(int w, int h, int n, int nf, const float* xyz,
                         const int32_t* faces, uint8_t* mask) {
    draw<true>(w,h,n,nf,xyz,faces,nullptr,nullptr,mask,nullptr,nullptr,nullptr,0,0);
}
