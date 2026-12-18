// Pure settlement uses only labelled decoded observations and the declared prior.
FN int edge(int i,int j){return i*(PLAYERS-1)+j-(j>i);}
FN int candidate(int k){return k==0?0:k+1;}
FN int position(int i){return i==0?0:i-1;}
FN float play(const Params &p,const float *cdf,const float *pi,Draw random,
              int actor,int when,int force,int &visited,Stats &stats,bool train){
    float cash[8],energy[8],belief[8];
    int seen[8],meta[8],act[8];
    float credit[3]={p.prior_bias_A*3,1,1};
    bool dead[8]={};
    float stability=0,attempts=0,flow=0,norm=0,discount=1;
    float effort[8]={};
    for(int i=0;i<8;i++){
        cash[i]=energy[i]=p.budget*(1+(i==0?p.asym_budget_A:0));
        belief[i]=.65f;seen[i]=4;meta[i]=0;
    }
    float share=0,interactions=0,priorScore=0,extra=0;
    int mode=int(p.timing);
    for(int t=0;t<8;t++){
        Draw d{mix32(random.seed+1013u*(1+t))};
        int waves=mode==0?1:2;
        float crowd=0;
        for(int wave=0;wave<waves;wave++){
            for(int i=0;i<8;i++){
                int group=i==1?1:(i>=4?2:0);
                int phase=stage(mode,i==1?1:0,i==0?0:i-1);
                if(phase!=wave) continue;
                int index=key(group,t,seen[i],meta[i],belief[i],energy[i]<5,false);
                if(actor==i && when==t) visited=index;
                int mask=1;
                if(group==0){
                    if(cash[i]>=1 && energy[i]>=2)mask|=2;
                    if(cash[i]>=2 && energy[i]>=2)mask|=4;
                    if(cash[i]>=2 && energy[i]>=.5f)mask|=8;
                    if(cash[i]>=2.4f && energy[i]>=3)mask|=16;
                }else mask=group==1?7:3;
                if(dead[i])mask=1;
                int rule=-1;
                if((i==2||i==3)&&p.R_kernel<.5f)rule=seen[i]<2?3:1;
                if(i==1&&p.M_kernel<.5f)rule=seen[i]<2?0:1;
                Decision b=decide(pi,index,d(10+i),actor==i&&when==t?force:-1,rule,mask,false);
                int a=act[i]=b.a;
                if(!train)stats.add(7,b.entropy/64);
                if(t>=2)stats.add(9,b.blocked/48.f);
                if(group==0){
                    if(i==0){
                        
                        if(t>0)stats.add(10,(seen[i]==4 || seen[i]==0)/7.f);
                    }
                    if(!dead[i]){
                        cash[i]=clip(cash[i]-(a==4?2.4f:(a>=2?2.f:1.f)),0,20);
                        energy[i]=clip(energy[i]-(a==4?3.f:(a==3?-.1f:(a==0?.6f:2.f))),0,20);
                        crowd+=(a==2)/3.f;
                        effort[i]+=(a==3||a==4);
                        if(i==0)extra+=(a==2)*.25f;
                    }
                }
            }
            // The next wave receives a signal, never a raw action.
            if(wave+1<waves){
                int j=mode==1?1:2;
                Message z=channel(cdf,edge(0,j),0,3,act[0]==3?0:act[0]==0?1:2,
                    !dead[0]&&d(24)<.8f,p.content_vis,p.meta_fp,p.M_src_attr,p.skew_dir,d,25);
                seen[j]=z.value;meta[j]=z.meta;
            }
        }
        int strong=0,contacts=0;
        float strength=0;
        for(int k=0;k<3;k++){
            int i=candidate(k),a=act[i];
            float v=visibility(.83f*(1-p.crowd_coef*crowd)+(i==0?p.asym_vis_A:0),
                               p.vis_asymmetry,1);
            Message z=channel(cdf,edge(i,1),k,k==0?1+int(2*d(43+k)):0,
                a==3?0:(a==0?1:2),!dead[i]&&d(40+k)<v,p.content_vis,p.meta_fp,
                p.M_src_attr,p.skew_dir,d,50+10*k);
            if(z.meta>0 && z.source>=0){
                float old=credit[z.source];
                float score=mediated(p.pure_channel_mediation,z,p.pure_channel_mediation?0.f:float(a==1),.22f);
                credit[z.source]=old+score*(1-p.prior_stickiness)+.15f*p.prior_stickiness*old;
                contacts++;
                if(z.meta==2){
                    strength+=score;
                    strong+=z.value>=2;
                    stats.add(14,(z.source!=k)/24.f);
                }
            }
            stats.add(12,(z.meta==1)/24.f);
            stats.add(13,(z.meta==2)/24.f);
            if(k==0){seen[1]=z.value;meta[1]=z.meta;}
        }
        int high=0;
        for(int i=0;i<8;i++)if(i!=1){
            int j=i>=4?0:1;
            int src=j;
            if(i<4 && d(100+i)<.32f)src=4+(t+i)%4;
            int sent=src>=4?2*act[src]:(src==1?act[src]:min(3,act[src]));
            Message z=channel(cdf,edge(src,i),src,3,sent,
                d(110+i)<visibility(.78f,p.vis_asymmetry,-1),p.content_vis,p.meta_fp,0,p.skew_dir,d,120+10*i);
            meta[i]=z.meta;seen[i]=z.value;
            float evidence=z.meta==2?z.value/3.f:(z.meta==1?.4f:.2f);
            belief[i]=believe(belief[i],evidence,p.prior_stickiness,p.hysteresis,p.asym_hyst_ratio);
            dead[i]=exited(dead[i],p.absorbing_exit,belief[i],t);
            high+=i<4 && !dead[i] && (act[i]==2||act[i]==4);
        }
        // Only own participation and received symbols. No hidden sender action enters the receiver payoff.
        float engagement=.72f*(act[1]!=0)+8*.08f*.35f*(seen[1]==0);
        stability=clip(stability+engagement/8);
        interactions+=contacts/24.f;
        if(actor>=4)attempts+=act[actor]/8.f;
        float denom=0;
        for(int k=0;k<3;k++)denom+=credit[k]*credit[k];
        share=credit[0]*credit[0]/denom;
        float own=actor==1?strength/3:(actor>=4?effort[0]/(t+1):credit[position(actor)]*credit[position(actor)]/denom);
        flow+=discount*own;norm+=discount;discount*=p.gamma;
        priorScore=own;
        stats.add(5,(high>=2 && (mode==0 || (mode==1) || (act[0]==2&&act[3]==2)))/8.f);
        stats.add(6,((strong>0)!=(act[1]>0))/8.f);
        stats.add(11,dead[0]/8.f);
        stats.add(15,(strong>0)/8.f);
    }
    float u0=horizon(priorScore,flow,norm,p.flow);
    float res=(cash[0]+energy[0])/(2*p.budget*(1+p.asym_budget_A));
    float penalty=p.fuse_penalty*powf(fmaxf(0,p.fuse_threshold-stability),2);
    stats.v[0]=share;stats.v[1]=res;stats.v[2]=stability;stats.v[3]=clip((1.25f*effort[0]+extra)/8);
    stats.v[4]=interactions;stats.v[8]=stability<p.fuse_threshold;
    stats.v[16]=flow/norm;
    if(actor==1)return u0+.30f*stability-penalty;
    if(actor>=4)return u0+.1f*attempts-penalty;
    float balance=(cash[actor]+energy[actor])/(2*p.budget*(1+(actor==0?p.asym_budget_A:0)));
    float div=effort[actor]/8;
    int pref=int(p.preference);
    if(pref==3)pref=actor==0?2:1;
    float utility=pref==1?1.5f*u0+.1f*balance+.1f*stability:
         pref==2?.6f*u0+.4f*balance+.6f*stability-.2f*div:
         u0+.3f*balance+.2f*stability-.1f*div;
    return utility-penalty+p.response_bonus*(1-expf(-effort[actor]));
}

