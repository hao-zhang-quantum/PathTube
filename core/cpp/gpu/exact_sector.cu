// Exact reference (binary `sectored`): statevector time evolution of the 2D Hubbard model in one (N_up, N_dn) sector, without
// truncation. The gates and the exact windows of the light-cone feature (lc/) use it. The basis is fixed, so the memory is known in
// advance: 4x4 with a central hole has C(16,7)*C(16,8) = 1.47e8 amplitudes, 2.4 GB per vector, three vectors.
//
// Structure: orbital order = up block (0..Ls-1) then down block (Ls..2Ls-1), so the Jordan-Wigner signs factorize:
//   up-hop parity depends only on alpha; down-hop parity picks up popcount(alpha) TWICE (before q-removal
//   and before p-insertion, alpha unchanged), which cancels, so it depends only on beta.   psi[ia*Nb+ib].
// Conventions of pathtube_gpu.cu (make_hubbard):
//   Neel (x+y even -> up), HOLES=center removes the occupied spin at idx(Lx/2,Ly/2);
//   hopping -t (t = 1), Peierls phi on x-bonds e^{i phi y} (Landau gauge); H_U = U sum_i n_iu n_id;
//   M_s = (1/Ls) sum_i eps_i (n_iu - n_id),  n_d = (1/Ls) sum_i <n_iu n_id>.
// Propagator: per-step Taylor exp(-iH dt), adaptive order (stops at ||term|| < TTOL ||psi||, at most 60 terms). The state is not
// renormalized; the printed norm drift |1-norm| checks the Taylor tolerance.
//
// Build: nvcc -O3 -std=c++17 -arch=$ARCH -o sectored exact_sector.cu
// Run:  [HOLES=center|"i,j,..."] [PHI=f] [VERB=1] [TTOL=1e-12] ./sectored Lx Ly U T nstep
//       VERB=1 prints M_s and n_d after every step, step k (from 0) being t = (k+1) T/nstep.
//   INIT=vbs DIMERS="a-b,c-d,...": product of singlets (c+_a,up c+_b,dn - c+_a,dn c+_b,up)/sqrt2, uncovered sites are holes; signs from
//   sorting the creation operators to ascending mode order. Unpaired spins (VBS_UP, VBS_DN of ptgpu) are not supported here.
//   WILSON="3,4,5" -> per step, per M: V = <f>/<g>, Vlin = <F_lin>/<G_lin>, Ppair = <g> (definitions in wilson_proj.cuh).
// Check: ./sectored 2 2 8 2 50 gives ms=0.378794 (gate G0); 2x4 U=8 T=1.2 gives ms=0.500773.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <complex>
#include <vector>
#include <string>
#include <sstream>
#include <chrono>
#include <algorithm>
#include <utility>
#include <cuda_runtime.h>

#define CUCHK(x) do{ cudaError_t e=(x); if(e!=cudaSuccess){ fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)
using chost = std::complex<double>;
struct dcplx { double x, y; };

// ---------------- device kernels ----------------
__global__ void k_zero(dcplx *v, long n){ long t=blockIdx.x*(long)blockDim.x+threadIdx.x; if(t<n){v[t].x=0;v[t].y=0;} }
__global__ void k_axpy(dcplx a, const dcplx *x, dcplx *y, long n){ // y += a*x
    long t=blockIdx.x*(long)blockDim.x+threadIdx.x; if(t>=n)return;
    dcplx v=x[t]; y[t].x += a.x*v.x - a.y*v.y; y[t].y += a.x*v.y + a.y*v.x; }
__global__ void k_scale_from(dcplx a, const dcplx *x, dcplx *y, long n){ // y = a*x
    long t=blockIdx.x*(long)blockDim.x+threadIdx.x; if(t>=n)return;
    dcplx v=x[t]; y[t].x = a.x*v.x - a.y*v.y; y[t].y = a.x*v.y + a.y*v.x; }
// up-hops: rows. entry e: out[dst[e], b] += amp[e] * in[src[e], b]  (thread = e*Nb + b, coalesced in b)
__global__ void k_hop_rows(const int *src, const int *dst, const dcplx *amp, long ne, long Nb,
                           const dcplx *in, dcplx *out){
    long t=blockIdx.x*(long)blockDim.x+threadIdx.x; if(t>=ne*Nb)return;
    long e=t/Nb, b=t-e*Nb; dcplx a=amp[e]; dcplx v=in[(long)src[e]*Nb+b];
    atomicAdd(&out[(long)dst[e]*Nb+b].x, a.x*v.x - a.y*v.y);
    atomicAdd(&out[(long)dst[e]*Nb+b].y, a.x*v.y + a.y*v.x);
}
// down-hops: cols. entry e: out[ia, dst[e]] += amp[e] * in[ia, src[e]]  (thread = ia*ne + e)
__global__ void k_hop_cols(const int *src, const int *dst, const dcplx *amp, long ne, long Na, long Nb,
                           const dcplx *in, dcplx *out){
    long t=blockIdx.x*(long)blockDim.x+threadIdx.x; if(t>=Na*ne)return;
    long ia=t/ne, e=t-ia*ne; dcplx a=amp[e]; dcplx v=in[ia*Nb+src[e]];
    atomicAdd(&out[ia*Nb+dst[e]].x, a.x*v.x - a.y*v.y);
    atomicAdd(&out[ia*Nb+dst[e]].y, a.x*v.y + a.y*v.x);
}
// U-diagonal: out[ia,ib] += U*popc(occa&occb)*in[ia,ib]
__global__ void k_udiag(const unsigned *occa, const unsigned *occb, double U, long Na, long Nb,
                        const dcplx *in, dcplx *out){
    long t=blockIdx.x*(long)blockDim.x+threadIdx.x; if(t>=Na*Nb)return;
    long ia=t/Nb, ib=t-ia*Nb; double c=U*(double)__popc(occa[ia]&occb[ib]);
    out[t].x += c*in[t].x; out[t].y += c*in[t].y;
}
// reductions: block-sum -> atomicAdd into out[0..2]: {norm2, ms_w, nd_w}
__global__ void k_measure(const dcplx *psi, const unsigned *occa, const unsigned *occb,
                          const float *upe, const float *dne, long Na, long Nb, double *out){
    __shared__ double sn[256], sm[256], sd[256];
    long t=blockIdx.x*(long)blockDim.x+threadIdx.x; int tid=threadIdx.x;
    double n=0,m=0,d=0;
    if(t<Na*Nb){ long ia=t/Nb, ib=t-ia*Nb; dcplx v=psi[t]; double p=v.x*v.x+v.y*v.y;
        n=p; m=p*((double)upe[ia]-(double)dne[ib]); d=p*(double)__popc(occa[ia]&occb[ib]); }
    sn[tid]=n; sm[tid]=m; sd[tid]=d; __syncthreads();
    for(int s=128;s>0;s>>=1){ if(tid<s){ sn[tid]+=sn[tid+s]; sm[tid]+=sm[tid+s]; sd[tid]+=sd[tid+s]; } __syncthreads(); }
    if(tid==0){ atomicAdd(&out[0],sn[0]); atomicAdd(&out[1],sm[0]); atomicAdd(&out[2],sd[0]); }
}

// Wilson line (arXiv 2510.26845 v3, Eq. B20). Per configuration: pairs (i hole, j doublon) at Manhattan distance M;
// each pair carries the path-averaged sum of nearest-neighbour Sz Sz along shortest i->j paths (edge list + weights).
// out[0..3] += p*f, p*g, p*F_lin, p*G_lin   with f = F_lin/G_lin (0 if no pair), g = 1[G_lin>0].
__global__ void k_wilson(const dcplx *psi, const unsigned *occa, const unsigned *occb, long Na, long Nb, unsigned full,
                         int npair, const int *pi, const int *pj, const int *poff, const int *pcnt,
                         const int *ea, const int *eb, const double *ew, double *out){
    __shared__ double s0[256], s1[256], s2[256], s3[256];
    long t=blockIdx.x*(long)blockDim.x+threadIdx.x; int tid=threadIdx.x;
    double f0=0,f1=0,f2=0,f3=0;
    if(t<Na*Nb){ long ia=t/Nb, ib=t-ia*Nb; dcplx v=psi[t]; double p=v.x*v.x+v.y*v.y;
        unsigned a=occa[ia], b=occb[ib], hol=(~(a|b))&full, dou=a&b; double num=0, np=0;
        for(int k=0;k<npair;++k){ if(!((hol>>pi[k])&1) || !((dou>>pj[k])&1)) continue;
            np+=1; double sum=0;
            for(int e=poff[k]; e<poff[k]+pcnt[k]; ++e){ int m=ea[e], n=eb[e];
                double zm=0.5*((double)((a>>m)&1)-(double)((b>>m)&1)), zn=0.5*((double)((a>>n)&1)-(double)((b>>n)&1));
                sum+=ew[e]*zm*zn; }
            num+=sum; }
        if(np>0){ f0=p*num/np; f1=p; } f2=p*num; f3=p*np; }
    s0[tid]=f0; s1[tid]=f1; s2[tid]=f2; s3[tid]=f3; __syncthreads();
    for(int s=128;s>0;s>>=1){ if(tid<s){ s0[tid]+=s0[tid+s]; s1[tid]+=s1[tid+s]; s2[tid]+=s2[tid+s]; s3[tid]+=s3[tid+s]; } __syncthreads(); }
    if(tid==0){ atomicAdd(&out[0],s0[0]); atomicAdd(&out[1],s1[0]); atomicAdd(&out[2],s2[0]); atomicAdd(&out[3],s3[0]); }
}

// ---------------- host helpers ----------------
static inline int pcbelow(unsigned m, int q){ return __builtin_popcount(m & ((1u<<q)-1)); }
struct HopTab { std::vector<int> src, dst; std::vector<dcplx> amp; };
// build directed-hop table for one spin: entries over strings with q occ, p empty; amp_e = h(p,q)*sign
static HopTab build_hops(const std::vector<unsigned> &strs, const std::vector<int> &inv,
                         const std::vector<std::vector<chost>> &h, int Ls){
    HopTab T;
    for(size_t i=0;i<strs.size();++i){ unsigned m=strs[i];
        for(int q=0;q<Ls;++q){ if(!((m>>q)&1)) continue;
            for(int p=0;p<Ls;++p){ if(p==q||((m>>p)&1)) continue; chost hp=h[p][q]; if(std::abs(hp)<1e-15) continue;
                int sg=(pcbelow(m,q)&1)?-1:1; unsigned m1=m^(1u<<q); sg*=(pcbelow(m1,p)&1)?-1:1;
                unsigned m2=m1|(1u<<p); chost a=(double)sg*hp;
                T.src.push_back((int)i); T.dst.push_back(inv[m2]); T.amp.push_back({a.real(),a.imag()}); } } }
    return T;
}
int main(int argc, char **argv){
    int Lx=argc>1?atoi(argv[1]):2, Ly=argc>2?atoi(argv[2]):2;
    double U=argc>3?atof(argv[3]):8.0, T=argc>4?atof(argv[4]):1.0;
    int nstep=argc>5?atoi(argv[5]):50;
    double phi=getenv("PHI")?atof(getenv("PHI")):0.0;
    double ttol=getenv("TTOL")?atof(getenv("TTOL")):1e-12;
    int verb=getenv("VERB")?1:0;
    int Ls=Lx*Ly; double t=1.0, dt=T/nstep;
    if(Ls>28){ fprintf(stderr,"Ls=%d too big\n",Ls); return 2; }
    auto idx=[&](int x,int y){ return y*Lx+x; };
    // Neel init masks + eps + holes (conventions of make_hubbard)
    unsigned a0=0, b0=0; std::vector<int> eps(Ls);
    for(int y=0;y<Ly;++y)for(int x=0;x<Lx;++x){ int i=idx(x,y); eps[i]=((x+y)&1)==0?1:-1;
        if(((x+y)&1)==0) a0|=1u<<i; else b0|=1u<<i; }
    if(const char* hs=getenv("HOLES")){ std::string s(hs); std::vector<int> sites;
        if(s=="center") sites.push_back(idx(Lx/2,Ly/2));
        else { std::stringstream ss(s); std::string tok; while(std::getline(ss,tok,',')) if(!tok.empty()) sites.push_back(atoi(tok.c_str())); }
        for(int hsite:sites){ int hx=hsite%Lx,hy=hsite/Lx; if(((hx+hy)&1)==0) a0&=~(1u<<hsite); else b0&=~(1u<<hsite); } }
    std::vector<std::pair<int,int>> dimers; bool vbs = getenv("INIT") && std::string(getenv("INIT"))=="vbs";
    if(vbs){ std::stringstream ss(getenv("DIMERS")?getenv("DIMERS"):""); std::string tok;
        while(std::getline(ss,tok,',')){ size_t d=tok.find('-'); if(d==std::string::npos) continue;
            dimers.push_back({atoi(tok.substr(0,d).c_str()), atoi(tok.substr(d+1).c_str())}); }
        if(dimers.empty()){ fprintf(stderr,"INIT=vbs needs DIMERS\n"); return 2; } }
    int Nup=vbs?(int)dimers.size():__builtin_popcount(a0), Ndn=vbs?(int)dimers.size():__builtin_popcount(b0);
    // enumerate sector strings (ascending) + inverse table
    std::vector<unsigned> A,B; std::vector<int> invA(1u<<Ls,-1), invB(1u<<Ls,-1);
    for(unsigned m=0;m<(1u<<Ls);++m){ int pc=__builtin_popcount(m);
        if(pc==Nup){ invA[m]=(int)A.size(); A.push_back(m); } if(pc==Ndn){ invB[m]=(int)B.size(); B.push_back(m); } }
    long Na=(long)A.size(), Nb=(long)B.size(), NN=Na*Nb;
    printf("SectorED %dx%d U=%g phi=%g T=%g nstep=%d Nup=%d Ndn=%d Na=%ld Nb=%ld dim=%ld (%.2f GB/vec)\n",
           Lx,Ly,U,phi,T,nstep,Nup,Ndn,Na,Nb,NN,NN*16.0/1e9);
    // site hopping matrix h (Ls x Ls): x-bonds phase e^{i phi y}, y-bonds -t (same for both spins)
    std::vector<std::vector<chost>> h(Ls, std::vector<chost>(Ls, chost(0,0)));
    for(int y=0;y<Ly;++y)for(int x=0;x<Lx;++x){ int i=idx(x,y);
        if(x+1<Lx){ int j=idx(x+1,y); chost ph=std::exp(chost(0,phi*y)); h[i][j]+=-t*ph; h[j][i]+=-t*std::conj(ph); }
        if(y+1<Ly){ int j=idx(x,y+1); h[i][j]+=-t; h[j][i]+=-t; } }
    HopTab TA=build_hops(A,invA,h,Ls), TB=build_hops(B,invB,h,Ls);
    printf("hop entries: alpha=%zu beta=%zu\n", TA.src.size(), TB.src.size());
    // device arrays
    dcplx *psi,*term,*Ht; CUCHK(cudaMalloc(&psi,NN*sizeof(dcplx))); CUCHK(cudaMalloc(&term,NN*sizeof(dcplx))); CUCHK(cudaMalloc(&Ht,NN*sizeof(dcplx)));
    int *dAs,*dAd,*dBs,*dBd; dcplx *dAa,*dBa; unsigned *dOa,*dOb; float *dUe,*dDe; double *dOut;
    long neA=(long)TA.src.size(), neB=(long)TB.src.size();
    CUCHK(cudaMalloc(&dAs,neA*4)); CUCHK(cudaMalloc(&dAd,neA*4)); CUCHK(cudaMalloc(&dAa,neA*sizeof(dcplx)));
    CUCHK(cudaMalloc(&dBs,neB*4)); CUCHK(cudaMalloc(&dBd,neB*4)); CUCHK(cudaMalloc(&dBa,neB*sizeof(dcplx)));
    CUCHK(cudaMemcpy(dAs,TA.src.data(),neA*4,cudaMemcpyHostToDevice)); CUCHK(cudaMemcpy(dAd,TA.dst.data(),neA*4,cudaMemcpyHostToDevice));
    CUCHK(cudaMemcpy(dAa,TA.amp.data(),neA*sizeof(dcplx),cudaMemcpyHostToDevice));
    CUCHK(cudaMemcpy(dBs,TB.src.data(),neB*4,cudaMemcpyHostToDevice)); CUCHK(cudaMemcpy(dBd,TB.dst.data(),neB*4,cudaMemcpyHostToDevice));
    CUCHK(cudaMemcpy(dBa,TB.amp.data(),neB*sizeof(dcplx),cudaMemcpyHostToDevice));
    CUCHK(cudaMalloc(&dOa,Na*4)); CUCHK(cudaMalloc(&dOb,Nb*4));
    CUCHK(cudaMemcpy(dOa,A.data(),Na*4,cudaMemcpyHostToDevice)); CUCHK(cudaMemcpy(dOb,B.data(),Nb*4,cudaMemcpyHostToDevice));
    std::vector<float> upe(Na), dne(Nb);
    for(long i=0;i<Na;++i){ float w=0; for(int q=0;q<Ls;++q) if((A[i]>>q)&1) w+=eps[q]; upe[i]=w; }
    for(long i=0;i<Nb;++i){ float w=0; for(int q=0;q<Ls;++q) if((B[i]>>q)&1) w+=eps[q]; dne[i]=w; }
    CUCHK(cudaMalloc(&dUe,Na*4)); CUCHK(cudaMalloc(&dDe,Nb*4));
    CUCHK(cudaMemcpy(dUe,upe.data(),Na*4,cudaMemcpyHostToDevice)); CUCHK(cudaMemcpy(dDe,dne.data(),Nb*4,cudaMemcpyHostToDevice));
    CUCHK(cudaMalloc(&dOut,3*sizeof(double)));
    const int TPB=256; auto blocks=[&](long n){ return (n+TPB-1)/TPB; };
    // init |psi> = |a0,b0>
    k_zero<<<blocks(NN),TPB>>>(psi,NN);
    if(!vbs){ long i0=(long)invA[a0]*Nb+invB[b0]; dcplx one={1,0}; CUCHK(cudaMemcpy(psi+i0,&one,sizeof(dcplx),cudaMemcpyHostToDevice)); }
    else { int nd=(int)dimers.size(); double amp0=std::pow(2.0,-0.5*nd);
        for(long c=0;c<(1L<<nd);++c){ std::vector<int> ops; double sg=1;
            for(int k=0;k<nd;++k){ int i=dimers[k].first, j=dimers[k].second;
                if(((c>>k)&1)==0){ ops.push_back(i); ops.push_back(Ls+j); } else { ops.push_back(Ls+i); ops.push_back(j); sg=-sg; } }
            int inv=0; for(size_t x=0;x<ops.size();++x) for(size_t y=x+1;y<ops.size();++y) if(ops[x]>ops[y]) ++inv;   // parity to ascending order
            if(inv&1) sg=-sg; unsigned ma=0, mb=0; for(int o:ops){ if(o<Ls) ma|=1u<<o; else mb|=1u<<(o-Ls); }
            long id=(long)invA[ma]*Nb+invB[mb]; dcplx val={sg*amp0,0}; CUCHK(cudaMemcpy(psi+id,&val,sizeof(dcplx),cudaMemcpyHostToDevice)); }
        printf("INIT vbs: %d singlets, %ld configurations\n", nd, 1L<<nd); }
    auto applyH=[&](const dcplx *in, dcplx *out){
        k_zero<<<blocks(NN),TPB>>>(out,NN);
        k_hop_rows<<<blocks(neA*Nb),TPB>>>(dAs,dAd,dAa,neA,Nb,in,out);
        k_hop_cols<<<blocks(Na*neB),TPB>>>(dBs,dBd,dBa,neB,Na,Nb,in,out);
        if(U!=0.0) k_udiag<<<blocks(NN),TPB>>>(dOa,dOb,U,Na,Nb,in,out);
        CUCHK(cudaGetLastError());
    };
    auto norm2=[&](const dcplx *v)->double{ double z[3]={0,0,0}; CUCHK(cudaMemcpy(dOut,z,24,cudaMemcpyHostToDevice));
        k_measure<<<blocks(NN),TPB>>>(v,dOa,dOb,dUe,dDe,Na,Nb,dOut);
        double r[3]; CUCHK(cudaMemcpy(r,dOut,24,cudaMemcpyDeviceToHost)); return r[0]; };
    // Wilson tables per M: ordered pairs (i,j) at Manhattan distance M, path-averaged edge weights
    std::vector<int> Ms; if(getenv("WILSON")){ std::stringstream ss(getenv("WILSON")); std::string tok; while(std::getline(ss,tok,',')) if(!tok.empty()) Ms.push_back(atoi(tok.c_str())); }
    struct WT { int np; int *pi,*pj,*po,*pc,*ea,*eb; double *ew; };
    std::vector<WT> wt;
    for(int M:Ms){ std::vector<int> PI,PJ,PO,PC,EA,EB; std::vector<double> EW;
        for(int i=0;i<Ls;++i) for(int j=0;j<Ls;++j){ int xi=i%Lx,yi=i/Lx,xj=j%Lx,yj=j/Lx; int nx=std::abs(xj-xi), ny=std::abs(yj-yi);
            if(nx+ny!=M) continue; int sx=(xj>xi)-(xj<xi), sy=(yj>yi)-(yj<yi);
            std::vector<std::pair<int,int>> ekey; std::vector<double> ewt; long npath=0;
            for(unsigned mask=0; mask<(1u<<(nx+ny)); ++mask){ if(__builtin_popcount(mask)!=nx) continue; ++npath; }
            for(unsigned mask=0; mask<(1u<<(nx+ny)); ++mask){ if(__builtin_popcount(mask)!=nx) continue;
                int x=xi,y=yi;
                for(int st=0; st<nx+ny; ++st){ int u=idx(x,y); if((mask>>st)&1) x+=sx; else y+=sy; int w=idx(x,y);
                    std::pair<int,int> key={std::min(u,w),std::max(u,w)}; size_t q=0; for(;q<ekey.size();++q) if(ekey[q]==key) break;
                    if(q==ekey.size()){ ekey.push_back(key); ewt.push_back(0); } ewt[q]+=1.0/npath; } }
            PI.push_back(i); PJ.push_back(j); PO.push_back((int)EA.size()); PC.push_back((int)ekey.size());
            for(size_t q=0;q<ekey.size();++q){ EA.push_back(ekey[q].first); EB.push_back(ekey[q].second); EW.push_back(ewt[q]); } }
        WT w; w.np=(int)PI.size();
        auto up=[&](auto &v, auto **d){ CUCHK(cudaMalloc((void**)d, std::max<size_t>(1,v.size())*sizeof(v[0]))); if(v.size()) CUCHK(cudaMemcpy(*d,v.data(),v.size()*sizeof(v[0]),cudaMemcpyHostToDevice)); };
        up(PI,&w.pi); up(PJ,&w.pj); up(PO,&w.po); up(PC,&w.pc); up(EA,&w.ea); up(EB,&w.eb); up(EW,&w.ew);
        wt.push_back(w); printf("WILSON M=%d: %d ordered pairs, %zu path edges\n", M, w.np, EA.size()); }
    double *dW; CUCHK(cudaMalloc(&dW,4*sizeof(double)));
    unsigned fullmask = (Ls>=32)?0xffffffffu:((1u<<Ls)-1);
    auto wilson=[&](int k, double r[4]){ double z[4]={0,0,0,0}; CUCHK(cudaMemcpy(dW,z,32,cudaMemcpyHostToDevice));
        k_wilson<<<blocks(NN),TPB>>>(psi,dOa,dOb,Na,Nb,fullmask,wt[k].np,wt[k].pi,wt[k].pj,wt[k].po,wt[k].pc,wt[k].ea,wt[k].eb,wt[k].ew,dW);
        CUCHK(cudaGetLastError()); CUCHK(cudaMemcpy(r,dW,32,cudaMemcpyDeviceToHost)); };
    auto t0=std::chrono::steady_clock::now();
    double ms=0, nd=0, nrm=1;
    for(int step=0; step<nstep; ++step){
        // acc(psi) += sum_k term_k ; term_0 = psi
        CUCHK(cudaMemcpy(term,psi,NN*sizeof(dcplx),cudaMemcpyDeviceToDevice));
        double ref2=norm2(psi);
        for(int k=1;k<=60;++k){
            applyH(term,Ht);
            dcplx coef={0,-dt/k}; // term = coef*Ht
            k_scale_from<<<blocks(NN),TPB>>>(coef,Ht,term,NN);
            dcplx one={1,0}; k_axpy<<<blocks(NN),TPB>>>(one,term,psi,NN);
            if(norm2(term) < ttol*ttol*ref2) break;
        }
        // measure
        double z[3]={0,0,0}; CUCHK(cudaMemcpy(dOut,z,24,cudaMemcpyHostToDevice));
        k_measure<<<blocks(NN),TPB>>>(psi,dOa,dOb,dUe,dDe,Na,Nb,dOut);
        double r[3]; CUCHK(cudaMemcpy(r,dOut,24,cudaMemcpyDeviceToHost));
        nrm=r[0]; ms=r[1]/r[0]/Ls; nd=r[2]/r[0]/Ls;
        if(verb){ printf("  step %2d ms=%.6f nd=%.6f |1-norm|=%.2e\n",step,ms,nd,std::abs(1.0-nrm)); fflush(stdout); }
        for(size_t k=0;k<wt.size();++k){ double r[4]; wilson((int)k,r);
            printf("  wilson step %2d M=%d V=%.8f Vlin=%.8f Ppair=%.6f\n", step, Ms[k], r[1]>0?r[0]/r[1]:0.0, r[3]>0?r[2]/r[3]:0.0, r[1]/nrm); fflush(stdout); }
    }
    auto t1=std::chrono::steady_clock::now();
    printf("SectorED %dx%d U=%g phi=%g T=%g nstep=%d holes=%s : ms=%.6f nd=%.6f |1-norm|=%.2e wall=%.1fs\n",
           Lx,Ly,U,phi,T,nstep,getenv("HOLES")?getenv("HOLES"):"none", ms, nd, std::abs(1.0-nrm),
           std::chrono::duration<double>(t1-t0).count());
    return 0;
}
