// Each division has two posts, two managers, one executive and three auditors.
// Scaling replicates independent divisions with shared strategy tables.
FN int edge(int i,int j){return i*(PLAYERS-1)+j-(j>i);}
FN int group(int i){return i<2?0:i<4?1:i==4?2:3;}
FN float time_cost(int a){return a==0?.6f:a<=2?1.f:a==3?1.8f:3.f;}
FN float energy_cost(int a){return a==0?.65f:a==1?1.25f:a==2?1.f:a==3?1.5f:3.f;}
FN float play(const Params &p,const float *cdf,const float *pi,Draw random,
              int actor,int when,int force,int &visited,Stats &stats,bool train){
    const int teams=PLAYERS/8;
    const float cap=3.f*PERIODS*p.budget_scale;
    float score=0;
    for(int team=0;team<teams;team++){
        int base=team*8,who=actor-base;
        if(train && (who<0||who>=8))continue;
        float cash[8],energy[8],trust[8],merit[2]={p.prior_bias,1-p.prior_bias};
        int prev[8]={},seen[8],meta[8]={},act[8],report[2]={4,4},evidence[2]={4,4};
        bool dead[8]={};
        float sanction[2]={},raise[2]={},hide[2]={},truth[2]={},damage[2]={};
        float trouble=0,returns=0,weight=0,discount=1,control=0,work=0;
        float denominator=1.f/(teams*PERIODS);
        bool shock=false;
        int mode=int(p.timing);
        for(int i=0;i<8;i++){
            cash[i]=energy[i]=cap; trust[i]=.70f; seen[i]=4;
        }
        for(int t=0;t<PERIODS;t++){
            Draw d{mix32(random.seed+1009u*(1+t+team*PERIODS))};
            shock=d(0)<p.shock_amp_persist*(shock?1.7f:.45f);
            bool hazard[2]={d(1)<p.p_hazard,d(2)<p.p_hazard};
            int waves=mode==1?3:mode==2?2:1;
            int current[2]={4,4},delivered[2]={4,4},tag[2]={0,1};
            bool touched[2]={},audit[2]={},caught[2]={};
            bool lock[2]={};
            // Shared uniforms couple main and lateral discoveries, preserving marginals.
            float pm=visibility(p.p_am-.1f*shock,p.vis_asymmetry,1);
            for(int j=0;j<2;j++){
                touched[j]=d(4+j)<pm;
                audit[j]=!p.drop_audit && copula(pm,p.audit_vis,p.rho_vis,touched[j],d(6+j));
                if(p.audit_coupling>.5f && j==1 && !p.drop_audit)audit[j]=d(6)<p.audit_vis;
            }
            for(int wave=0;wave<waves;wave++){
                for(int i=0;i<8;i++){
                    int g=group(i);
                    if(stage(mode,g==0?0:g==2?2:1,i)!=wave)continue;
                    if((g==3&&p.drop_audit)||(g==1&&p.collapse_middle)){act[i]=0;continue;}
                    bool forget=d(12+i)<p.delta_forget;
                    bool recent=(g==1&&p.phi_m<.5f)||(g==2&&p.phi_e<.5f);
                    float prior=recent?(seen[i]==3?.7f:.4f):trust[i];
                    int obs=g==0&&hazard[i]?3:seen[i];
                    int id=key(g,t,forget?4:obs,forget?0:meta[i],forget?.5f:prior,
                               energy[i]<cap*.4f,p.compress_Z>.5f);
                    if(actor==base+i && t==when)visited=id;
                    int mask=1;
                    float fatigue=!forget&&prev[i]>=2?p.fatigue:0;
                    for(int a=1;a<5;a++){
                        float c=time_cost(a),e=energy_cost(a);
                        if(p.res_dim<.5f)c=e=(c+e)*.5f;
                        float mul=a==4?1+p.premium:1;
                        if(c*mul+fatigue<=cash[i]&&e*mul+fatigue<=energy[i])mask|=1<<a;
                    }
                    if(p.a4_on<.5f)mask&=15;
                    if(g==0){
                        // Bypass requires either local evidence or a lateral witness.
                        if(!hazard[i]&&!audit[i])mask&=~8;
                        if(sanction[i]>.45f)mask&=~16;
                        lock[i]=sanction[i]>0||seen[i]==4;
                    }
                    if(dead[i])mask=1;
                    int rule=(g==1&&p.mid_kernel<.5f)?(obs==3?1:2):-1;
                    Decision b=decide(pi,id,d(25+i),actor==base+i && t==when?force:-1,
                                      rule,mask,g==3&&p.audit_motive<.5f);
                    int a=act[i]=b.a;
                    if(!train)stats.add(7,b.entropy*denominator/8);
                    if(g==0)stats.add(9,b.blocked*denominator/2);
                    if(!dead[i]){
                        float cost=time_cost(a),e=energy_cost(a);
                        if(p.res_dim<.5f)cost=e=(cost+e)*.5f;
                        float mul=a==4?1+p.premium:1;
                        cash[i]=clip(cash[i]-cost*mul-fatigue,0,cap);
                        energy[i]=clip(energy[i]-e*mul-fatigue+(a<=1?.65f:0),0,cap);
                    }
                }
                // Only decoded content can enter the second transmission.
                for(int j=0;j<2;j++)if(stage(mode,0,j)==wave){
                    int a=act[j], mid=j+2;
                    bool direct=a==3,dual=a==4;
                    int input=a==0?1:(a==2?0:(hazard[j]?3:0));
                    bool receipt=direct?d(40+j)<.95f:(touched[j]||(dual&&audit[j]));
                    int via=direct?5+j:mid;
                    Message z=channel(cdf,edge(base+j,base+via),j,1-j,input,
                       !dead[j] && a!=0 && receipt,p.content_vis,p.meta_fp,0,p.skew_dir,d,50+10*j);
                    current[j]=z.value;
                    bool contact=direct?d(72+j)<p.bypass_meta_vis:d(74+j)<p.meta_fp;
                    caught[j]=contact;
                    if(contact)stats.add(12,(direct&&z.meta==2?0:1)*denominator/2);
                    seen[mid]=direct&&!contact?4:z.value;
                    meta[mid]=contact?((direct&&z.meta==2)?2:1):(direct?0:z.meta);
                    if(p.obs_confirm>.5f && seen[mid]==4){
                        meta[mid]=1;seen[mid]=p.silence_bias>.5f?3:0;
                    }
                    int auditor=5+(j+t)%3;
                    if(!p.drop_audit && audit[j]){
                        Message check=channel(cdf,edge(base+j,base+auditor),j,1-j,input,
                            a!=0,p.content_vis,0,0,p.skew_dir,d,80+10*j);
                        seen[auditor]=check.value;meta[auditor]=check.meta;
                    }
                }
                for(int j=0;j<2;j++)if(stage(mode,1,j+2)==wave){
                    int mid=j+2;
                    int y=mode==1||p.collapse_middle?current[j]:report[j];
                    int relay=act[mid];
                    bool via=mode==1?act[j]==3:prev[j]==3;
                    if(via)relay=1;
                    if(p.collapse_middle)relay=1;
                    if(y==4 && p.obs_confirm>.5f)y=p.silence_bias>.5f?3:0;
                    if(relay==2 && y!=4)y=0;
                    float chance=visibility(.96f,p.vis_asymmetry,-1);
                    int sender=via?5+j:mid;
                    Message z=channel(cdf,edge(base+sender,base+4),j,1-j,min(3,y),
                         y<4 && relay!=0 && d(102+j)<chance,p.content_vis,0,
                         p.M_src_attr,p.skew_dir,d,110+j*10);
                    delivered[j]=z.value;
                    tag[j]=z.source<0?j:z.source;
                    if(z.meta==2){
                        seen[4]=z.value;meta[4]=2;
                        stats.add(13,denominator/2);
                        stats.add(14,(tag[j]!=j)*denominator/2);
                    }else if(p.obs_confirm>.5f){
                        seen[4]=p.silence_bias>.5f?3:0;meta[4]=1;
                    }else{seen[4]=4;meta[4]=z.meta;}
                }
            }
            bool collision=act[0]>=3 && act[1]>=3 && mode!=2;
            stats.add(5,collision*denominator);
            float quality=0;
            for(int j=0;j<2;j++){
                int k=tag[j],a=act[j],y=delivered[j],mid=2+j;
                // A signed, correctly formatted report has code 0 or 3.
                float valid=(y==0||y==3);
                if(y==4)valid=p.silence_bias>.5f?0:.5f;
                float value=.5f+(valid-.5f)*(act[4]==0?.5f:1.f);
                merit[k]+=value;
                quality+=value/2;
                float old=sanction[j];
                sanction[j]=caught[j]&&act[mid]>=2?p.mid_retaliation:0.f;
                float risk=old*(1-p.bypass_exemption);
                raise[j]+=a==3;
                hide[j]+=a==2;
                truth[j]+=a==1||a==4;
                damage[j]+=risk+(collision?p.peer_crowd_coef:0);
                bool audited=audit[j]&&act[5+(j+t)%3]!=0;
                if(a==2 && hazard[j]&&audited)damage[j]+=.8f;
                if(a==3 && hazard[j])damage[j]-=p.bypass_exemption;
                if(a==0 && hazard[j])damage[j]+=.45f;
                if(a==4 && audited)damage[j]-=.15f;
                stats.add(10,lock[j]*denominator/2);
                stats.add(6,((y==3)!=(act[4]>=3))*denominator/2);
                stats.add(11,dead[j]*denominator/2);
                Message feedback=channel(cdf,edge(base+mid,base+j),mid,3-j,min(3,act[mid]),
                    d(142+j)<.70f,p.content_vis,p.meta_fp,0,p.skew_dir,d,150+j*10);
                seen[j]=feedback.value;meta[j]=feedback.meta;
                float target=clip(.55f+.35f*valid-risk-(a==2&&audited?.25f:0));
                trust[j]=believe(trust[j],target,p.prior_stickiness,.30f,1+4*p.hysteresis_asym);
                trust[mid]=believe(trust[mid],value,p.prior_stickiness,.30f,1+4*p.hysteresis_asym);
                dead[j]=exited(dead[j],p.absorbing_exit,trust[j],t);
                report[j]=current[j];
            }
            trust[4]=believe(trust[4],quality,p.prior_stickiness,.30f,1+4*p.hysteresis_asym);
            control+=quality;
            returns+=discount*quality;weight+=discount;discount*=p.gamma;
            if(who>=0 && who<8)work+=(act[who]!=0);
            for(int i=0;i<8;i++)prev[i]=act[i];
        }
        float outcome=horizon(control/PERIODS,returns,weight,p.flow);
        float penalty=0;
        for(int j=0;j<2;j++){
            float promo=clip(merit[j]/(PERIODS+1));
            float res=(cash[j]+energy[j])/(2*cap);
            float cut=fmaxf(0,p.fuse_threshold-trust[j]);
            float loss=p.fuse_penalty*cut*cut;
            penalty+=loss/2;
            if(!train){
                float f=.5f/teams;
                if(j==0) stats.add(0,promo/teams);stats.add(1,res*f);stats.add(2,trust[j]*f);
                stats.add(3,raise[j]*denominator/2);stats.add(4,hide[j]*denominator/2);
                stats.add(8,(cut>0)*f);stats.add(15,truth[j]*denominator/2);
            }
            if(who==j)score=horizon(promo,returns,weight,p.flow)+.3f*res+.2f*trust[j]-loss+
                (p.fake_boost*hide[j]+.12f*truth[j]-damage[j])/PERIODS;
        }
        stats.add(16,returns/weight/teams);
        if(who>=2 && who<8){
            float resource=(cash[who]+energy[who])/(2*cap);
            float w=p.preference==1?3.f:1.f;
            // The executive cannot read latent sanctions, front actions or private trust.
            float gap=fmaxf(0,p.fuse_threshold-trust[4]);
            float accountability=p.pure_channel_mediation?p.fuse_penalty*gap*gap:penalty;
            if(who==4) score=outcome*w-accountability*w+(p.preference==2?.35f:.05f)*work/PERIODS;
            else if(who<4) score=(p.preference==3?.2f:1.f)*outcome+
                (p.preference==3?.8f:.15f)*resource-.15f*raise[who-2]/PERIODS-penalty;
            else score=p.audit_motive>.5f?outcome+.15f*resource+.12f*work/PERIODS:0;
        }
    }
    return score;
}

