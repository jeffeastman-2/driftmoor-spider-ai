// dJEPA-4A.2. Mirrored from retina.py. Compile without contraction or fast-math.
#include <array>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>

namespace {
constexpr double eps = 1e-9;
using Vec = std::array<double,3>;
struct Edge { double u,v,a,b; };
struct Polygon {
    int first,last,kind;
    double floor,roof;
    bool contains(double x,double y,const std::vector<Edge>& edges) const {
        bool inside=false;
        for (int i=first;i<last;++i) {
            double u=edges[i].u,v=edges[i].v;
            // Python tests from current vertex back to previous.
            auto& cur=edges[i+1==last?first:i+1];
            double cx=cur.u,cy=cur.v;
            if ((cy>y)!=(v>y) && x<(u-cx)*(y-cy)/(v-cy)+cx) inside=!inside;
        }
        return inside;
    }
};
struct Scene {
    std::vector<Edge> edges;
    std::vector<Polygon> polys;
    // [kind, floor, roof, vertex count, x0, y0, ...] per polygon.
    Scene(const double* p,int count) {
        for(int i=0;i<count;++i) {
            int n=int(p[3]),start=edges.size();
            for(int j=0;j<n;++j) {
                const double *prev=p+4+2*((j+n-1)%n), *cur=p+4+2*j;
                edges.push_back({prev[0],prev[1],cur[0]-prev[0],cur[1]-prev[1]});
            }
            polys.push_back({start,start+n,int(p[0]),p[1],p[2]});
            p+=4+2*n;
        }
    }
    double terrain(Vec eye,Vec d,double limit,std::vector<double>& cuts,int& hitId) const {
        hitId=-1; // wall
        auto [x,y,z]=eye;
        auto [dx,dy,dz]=d;
        cuts.clear();
        cuts.push_back(0);
        cuts.push_back(limit);
        for(auto [u,v,a,b]:edges) {
            double det=dx*b-dy*a;
            if(std::abs(det)<=eps) continue;
            double t=((u-x)*b-(v-y)*a)/det;
            if(t<=0 || t>=limit) continue;
            double s=((u-x)*dy-(v-y)*dx)/det;
            if(s>=-eps && s<=1+eps) cuts.push_back(t);
        }
        std::sort(cuts.begin(),cuts.end());
        for(size_t i=1;i<cuts.size();++i) {
            double start=cuts[i-1],end=cuts[i];
            if(end-start<eps) continue;
            double mid=(start+end)/2,px=x+mid*dx,py=y+mid*dy;
            const Polygon* zone=nullptr;
            for(auto& p:polys) {
                if(p.kind==0 && !zone && p.contains(px,py,edges)) zone=&p;
                if(p.kind==1 && p.contains(px,py,edges)) return start;
            }
            if(!zone || z+start*dz<zone->floor-eps || z+start*dz>zone->roof+eps) return start;
            if(std::abs(dz)>eps) {
                double hit=((dz>0?zone->roof:zone->floor)-z)/dz;
                if(start-eps<=hit && hit<=end) {
                    hitId=dz>0?-2:-3;
                    return std::max(start,hit);
                }
            }
        }
        hitId=-4; // no hit
        return limit;
    }
};

Vec read3(const double* p) { return {p[0],p[1],p[2]}; }
Vec rotate(const double* r,Vec v) {
    auto [x,y,z]=v;
    double a=r[0]*y-r[1]*z,b=r[1]*y+r[0]*z;
    double c=r[2]*x+r[3]*b;
    return {r[4]*c-r[5]*a,r[5]*c+r[4]*a,-r[3]*x+r[2]*b};
}
// Match CPython's compensated float sum from 3.12, including product order.
double dot(const double* axis,Vec d,bool compensated) {
    double high=0,low=0;
    for(int i=0;i<3;++i) {
        double v=axis[i]*d[i],next=high+v;
        if(compensated) low+=std::abs(high)>=std::abs(v)?(high-next)+v:(v-next)+high;
        high=next;
    }
    return high+low;
}
Vec inverse(const double* axes,Vec d,bool compensated) {
    return {dot(axes,d,compensated),dot(axes+3,d,compensated),dot(axes+6,d,compensated)};
}
double slab(Vec origin,Vec d,Vec lo,Vec hi,double limit) {
    double near=0,far=limit;
    for(int i=0;i<3;++i) {
        if(std::abs(d[i])<eps) {
            if(origin[i]<lo[i] || origin[i]>hi[i]) return limit;
            continue;
        }
        double u=(lo[i]-origin[i])/d[i],v=(hi[i]-origin[i])/d[i];
        near=std::max(near,std::min(u,v));
        far=std::min(far,std::max(u,v));
        if(far<near) return limit;
    }
    return near;
}
struct Box { Vec origin,lo,hi; const double* axes; int id; };
constexpr int stride=22; // anchor, depth/width/height, range, three cos/sin pairs, axes
constexpr int rays=4500;
}

// Buffer ownership stays with Python. Each worker writes disjoint complete views.
extern "C" int trace(const double* polys,int np,const double* bodies,int nb,
                     const double* webs,int nw,const double* dirs,const int* ids,
                     int count,int workers,int compensated,double* depths,unsigned char* silk,int* labels) {
    try {
        Scene scene(polys,np);
        std::atomic<int> next{0};
        std::atomic<bool> failed{false};
        auto worker=[&]() {
          try {
            std::vector<double> cuts;
            std::vector<Box> boxes;
            for(;;) {
                int k=next.fetch_add(1);
                if(k>=count) break;
                const double* me=bodies+stride*ids[k];
                Vec eye=rotate(me+7,{0,0,me[5]/2});
                for(int j=0;j<3;++j) eye[j]+=me[j];
                boxes.clear();
                bool enclosed=false;
                for(int i=0;i<nb;++i) {
                    auto p=bodies+i*stride;
                    if(p==me) continue;
                    Vec diff{eye[0]-p[0],eye[1]-p[1],eye[2]-p[2]};
                    double radius=me[6]+p[4]+p[3]+p[5];
                    if(dot(diff.data(),diff,false)>radius*radius) continue;
                    Vec o=inverse(p+13,diff,compensated);
                    if(!labels && std::abs(o[0])<=p[3]/2 && std::abs(o[1])<=p[4]/2 && o[2]>=0 && o[2]<=p[5]) {
                        enclosed=true;
                        break;
                    }
                    boxes.push_back({o,{-p[3]/2,-p[4]/2,0},{p[3]/2,p[4]/2,p[5]},p+13,i});
                }
                // Outputs start at zero. An eye within a solid has no positive-depth ray.
                if(enclosed) continue;
                for(int j=0;j<rays;++j) {
                    Vec d=rotate(me+7,read3(dirs+3*j));
                    int hitId;
                    double depth=scene.terrain(eye,d,me[6],cuts,hitId);
                    for(auto& box:boxes) {
                        double candidate=slab(box.origin,inverse(box.axes,d,compensated),box.lo,box.hi,depth);
                        if(candidate<depth) {
                            depth=candidate;
                            hitId=box.id;
                        }
                    }
                    if(labels) labels[k*rays+j]=hitId;
                    depths[k*rays+j]=depth;
                    for(int w=0;w<nw;++w) {
                        auto p=webs+6*w;
                        if(slab(eye,d,read3(p),read3(p+3),depth)<depth) {
                            silk[k*rays+j]=1;
                            break;
                        }
                    }
                }
            }
          } catch(...) { failed=true; }
        };
        std::vector<std::thread> threads;
        threads.reserve(workers-1);
        for(int i=1;i<workers;++i) {
            try { threads.emplace_back(worker); } catch(...) { break; }
        }
        worker();
        for(auto& t:threads) t.join();
        return failed?-1:0;
    } catch(...) { return -1; }
}
