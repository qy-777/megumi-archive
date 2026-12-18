// Seven distinct symbols in the 24 slots per role-period (7 x 3 beliefs).
enum { CLEAR=0, TRACE=5, ABSENT=6 };
FN int edge(int i,int j){return i*7+j-(j>i);}
FN int role(int i){return min(i,2)+int(i>=4);}
FN int token(int g,int t,int y,float belief,bool compress){
    int b=compress?1:(belief<.4f?0:belief>.6f?2:1);
    return (g*PERIODS+t)*24+y*3+b;
}
FN float evidence(int y){
    return y==1?0.f:y==2?.5f:y==3?.75f:y==4?1.f:.5f;
}
// Direct sum of the four-grade channel with an invariant clarification row.
// Both blocks have the same final contact column. No second disclosure draw.
FN int deliver(const Params &p,const float *cdf,int s,int j,int x,bool hit,
               Draw d,int slot,bool &wrong,bool &fp){
    Message z=channel(cdf,edge(s,j),s,s==0?2:0,max(x-1,0),hit,
                      p.content_vis,p.meta_fp,p.M_src_attr,j>=4?p.noise_skew:0,d,slot);
    fp=z.meta==1 && z.source<0;
    wrong=z.source>=0 && z.source!=s;
    return z.meta==0?ABSENT:z.meta==1?TRACE:x==CLEAR?CLEAR:z.value+1;
}
FN float play(const Params &p,const float *cdf,const float *pi,Draw random,
              int actor,int when,int force,int &visited,Stats &stats,bool train){
    const float cap=16*p.budget_level;
    float cash[8],att[8],trust[8],memory[8]={};
    int past[8]={},last[8],act[8],msg[8],prev[8]={};
    bool credited[8]={},mis[8]={},gone[8]={};
    for(int i=0;i<8;i++){
        cash[i]=1.35f*cap;att[i]=.65f*cap;trust[i]=i==0?p.prior_bias_I:.5f;last[i]=ABSENT;prev[i]=-1;
    }
    float price=.5f,profit=0,rivals=0,flow=0,norm=0,df=1,score=0,share=0;
    int truth=2;
    for(int t=0;t<PERIODS;t++){
        Draw d{mix32(random.seed+1013u*(t+1))};
        if(!t || d(8)<.45f)truth=1+int(4*d(9));
        float target=evidence(truth);
        int seen[8];bool wrong[8]={},named[8]={};
        float demand=0;
        for(int i=0;i<8;i++){
            int g=role(i);
            if(g==3 && p.open_exit && t>=2 && (trust[i]<.27f || cash[i]<.12f*cap))gone[i]=true;
            int x=ABSENT;
            bool fp=false;
            if(i>0){
                int s=i==1?0:i<4?(d(30+i)<.55f?0:1):
                       (d(30+i)<.25f?4+(i-3)%4:2+(i&1));
                if(p.fold_broker && s==1)s=0;
                float v=i==1?.90f:p.contact_meta_vis;
                int pair=(i-2)/2;
                bool first=d(41+pair)<v;
                bool hit=i==1?d(40)<v:((i&1)?copula(v,v,p.joint_det_corr,first,d(45+pair)):first);
                int signal=s<i?msg[s]:prev[s];
                if(s>=4)signal=prev[s];
                x=deliver(p,cdf,s,i,max(0,signal),hit && signal>=0,d,60+10*i,wrong[i],fp);
                named[i]=x!=ABSENT && !fp && ((s==0)!=wrong[i]);
            }else x=last[i];
            seen[i]=x;
            bool same=p.action_timing && i!=0;
            int y=same?x:last[i];
            bool bad=same?wrong[i]:mis[i];
            bool verified=(g==2 || i==0) && prev[i]==-2;
            if(verified){y=truth;bad=false;}
            float raw=evidence(y);
            if(y==ABSENT && p.silence_as_neg)raw=.1f;
            if(!verified && (same?named[i]:credited[i]))raw=clip(raw+.15f);
            float prior=i==0?p.prior_bias_I:.5f;

            memory[i]+=raw;
            float posterior=p.memory_window>1 && !p.compress?memory[i]/(t+1):raw;
            trust[i]=p.prior_stickiness*prior+(1-p.prior_stickiness)*posterior;
            if(t>0 && !train)stats.add(7,(y==past[i])/120.f);
            past[i]=y;
            int idx=token(g,t,y,trust[i],p.compress);
            if(i==actor && when==t)visited=idx;
            int n=g==0?5:g==1?3:4, mask=0;
            for(int a=0;a<n;a++){
                int k=(5*g+a)*2;
                if(p.budget_2d_hard?(cash[i]>=costs[k] && att[i]>=costs[k+1]):
                   cash[i]+att[i]>=costs[k]+costs[k+1])mask|=1<<a;
            }
            bool inactive=gone[i] || !mask || (i==1 && p.fold_broker);
            if(!train)stats.add(6,(__popc(mask)<n)/128.f);
            int a=decide(pi,idx,d(10+i),actor==i&&when==t?force:-1,-1,inactive?1:mask,false).a;
            if(inactive)a=-1;
            act[i]=a;
            if(a>=0){
                int k=(5*g+a)*2;
                if(p.budget_2d_hard){cash[i]-=costs[k];att[i]-=costs[k+1];}
                else cash[i]=att[i]=(cash[i]+att[i]-costs[k]-costs[k+1])*.5f;
                if(!train && min(cash[i],att[i])<-.00001f)stats.add(20,1);
            }
            // -1 silence; -2 paid verification. A quote can explicitly clear a rumour.
            if(!i)msg[i]=a==1?4:a==2||a==4?truth:a==3?-2:-1;
            if(g==1)msg[i]=a==1?(y<=4?y:0):a==2?3:-1;
            if(g==2)msg[i]=a==1?4:a==2?1:a==3?-2:-1;
            if(g==3)msg[i]=a==3?(y<=4?y:4):a==1?4:a==2?1:-1;
            if(!train && i>0){
                stats.add(9,(x==TRACE)/112.f);stats.add(10,fp/112.f);
                stats.add(11,wrong[i]/112.f);stats.add(12,(x==CLEAR)/112.f);
                stats.add(13,(x==ABSENT)/112.f);stats.add(14,(x>0&&x<5)/112.f);
            }
            if(!train && msg[i]==-2)stats.add(15,1/48.f);
            if(g>=2){
                int side=a==1?1:a==2?-1:0;
                demand+=side;
                float edgeGain=side*(target-price);
                if(g==2)rivals+=fmaxf(0,edgeGain);
                if(!train && g==3)stats.add(3,(side!=0 && (y>=TRACE||bad))/64.f);
                if(!train && g==2)stats.add(19,(a==1)/32.f);
                if(actor==i)score+=edgeGain+(a==3?.04f:0.f)-.04f*(side!=0);
            }
            if(i==1 && actor==1)score+=a==1?(y<=4?.18f:.02f):a==2?.09f:0;
        }
        bool fake=act[0]==1 && truth<4;
        bool audited=!p.drop_audit && d(160)<p.audit_vis;
        float next=clip(.45f*price+.55f*(.5f+demand/12.f));
        float gap=fabsf(next-target);
        bool risk_alert=(audited && fake) || gap>p.trigger;
        float execution=act[0]==4?2.f:act[0]==0?1.f:act[0]==2?.5f:0.f;
        float gain=execution*fabsf(target-price)+p.kappa*fake*fmaxf(0.f,demand)-p.fuse_penalty*(fake&&risk_alert);
        profit+=gain;
        share=(1+fmaxf(0,profit))/(2+fmaxf(0,profit)+rivals);
        flow+=df*share;norm+=df;df*=.9f;
        if(!train){
            stats.add(2,(1-gap)/16);stats.add(4,fake/16.f);stats.add(5,risk_alert/16.f);
            stats.add(16,(audited&&fake)/16.f);
            stats.add(17,(act[0]==2||act[0]==4)/16.f);
            stats.add(18,(execution>0)/16.f);
        }
        // Response arrives after the inquiry, even under sequential play.
        bool reply_fp;
        int reply=deliver(p,cdf,1,0,max(0,msg[1]),msg[1]>=0 && d(161)<.85f,d,170,wrong[0],reply_fp);
        // B is not I, so its reply is attributed to I only on a source error.
        named[0]=reply!=ABSENT && !reply_fp && wrong[0];
        for(int i=0;i<8;i++){
            last[i]=i?seen[i]:reply;mis[i]=wrong[i];credited[i]=named[i];prev[i]=msg[i];
        }
        if(p.pool_retail){
            float pooled=(memory[4]+memory[5]+memory[6]+memory[7])*.25f;
            for(int i=4;i<8;i++)memory[i]=pooled;
        }
        price=next;
    }
    float alpha=horizon(share,flow,norm,p.payoff_timing);
    if(!train){
        stats.add(0,alpha);
        for(int i=0;i<8;i++){
            stats.add(1,(cash[i]+att[i])/(16*cap));
            stats.add(8,gone[i]/4.f);
        }
    }
    return actor==0?alpha:score/16;
}
