// Device-side primitives shared by finite-horizon graph plugins.
#define FN __device__ __forceinline__
FN float clip(float x,float low=0,float high=1){return fminf(high,fmaxf(x,low));}
FN unsigned mix32(unsigned x){
    x ^= x>>16; x *= 0x7feb352du; x ^= x>>15; x *= 0x846ca68bu; return x^(x>>16);
}
struct Draw {
    unsigned seed;
    FN float operator()(unsigned slot) const {
        return (mix32(seed+slot*0x9e3779b9u)>>8)*0x1p-24f;
    }
};
struct Message {int source,meta,value;}; // missing=4 for this four-letter specialization
FN int attribution(int source,int alternative,float M_src_attr,float u){
    return u<M_src_attr ? alternative : source;
}
FN float believe(float previous,float evidence,float prior_stickiness,float rise,float asym){
    float gain=rise*(evidence<previous?asym:1.f);
    return clip(previous+clip(gain)*(1.f-prior_stickiness)*(evidence-previous));
}
FN float visibility(float p,float vis_asymmetry,int direction){
    return clip(p+direction*vis_asymmetry);
}
FN float copula(float p,float q,float rho,bool first,float u){
    float joint=rho<0?fmaxf(0,p+q-1):(rho>0?fminf(p,q):p*q);
    float cond=first?joint/fmaxf(1.e-12f,p):(q-joint)/fmaxf(1.e-12f,1-p);
    return u<cond;
}
FN Message channel(const float *cdf,int edge,int source,int other,int input,bool hit,
                   float q,float meta_fp,float M_src_attr,float skew_dir,Draw d,int k){
    if(!hit) return {-1,int(d(k)<meta_fp),4};
    int label=attribution(source,other,M_src_attr,d(k+1));
    int y=input;
    #pragma unroll
    for(int l=0;l<3;l++){
        const float *r=cdf+((edge*3+l)*4+y)*4;
        float u=d(k+3+l);
        y=(u>=r[0])+(u>=r[1])+(u>=r[2]);
    }
    if(d(k+6)<fabsf(skew_dir)) y=skew_dir<0?max(0,y-1):min(3,y+1);
    // Factorized decoder row [q * P(y|u), 1-q]. Preserve CRN slots.
    const int bot=4;
    int symbol=d(k+2)>=q ? bot : y;
    return {label,symbol==bot?1:2,symbol};
}
FN float mediated(bool pure_channel_mediation,Message m,float direct,float prior){
    return pure_channel_mediation?(m.meta==2?m.value/3.f:prior):direct;
}
FN float horizon(float last,float sum,float weight,float flow){
    return (1-flow)*last+flow*sum/fmaxf(weight,1.e-9f);
}
FN bool exited(bool before,bool absorbing_exit,float trust,int t){
    return before || (absorbing_exit && t>=2 && trust<.42f);
}
FN int stage(int timing,int rank,int peer){
    return timing==0?0:(timing==1?rank:peer%2);
}
FN float entropy(float p){return p>0?-p*logf(p):0;}
FN int key(int group,int t,int obs,int meta,float trust,bool scarce,bool compressed){
    int symbol=(obs==4? (meta==1?4:5):obs);
    if(compressed) symbol=obs==4?5:(obs>=2?3:0);
    return ((group*PERIODS+t)*6+symbol)*4+2*int(!compressed && trust>.55f)+scarce;
}
struct Decision{int a;float entropy;int blocked;};
FN Decision decide(const float *pi,int index,float u,int forced,int heuristic,int mask,bool pulse){
    const float *w=pi+index*5;
    float z=0;
    #pragma unroll
    for(int a=0;a<5;a++) if(mask&(1<<a)) z+=pulse?1:w[a];
    bool uniform=z<=0 || pulse;
    if(uniform) z=__popc(mask);
    float h=0,c=0;
    int pick=0;
    #pragma unroll
    for(int a=0;a<5;a++) if(mask&(1<<a)){
        float p=(uniform?1.f:w[a])/z;
        if(c<=u && p>0) pick=a;
        c+=p; h+=entropy(p);
    }
    if(heuristic>=0){pick=(mask&(1<<heuristic))?heuristic:0;h=0;}
    if(forced>=0 && (mask&(1<<forced)) && heuristic<0 && !pulse)pick=forced;
    return {pick,h,mask!=31};
}
struct Stats {
    float v[METRICS];
    FN void add(int i,float x){v[i]+=x;}
};
