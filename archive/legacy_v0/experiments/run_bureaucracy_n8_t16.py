"""Staged orchestration for the four-group graph."""
from experiments.night_state import ORG,SEED
from experiments.night_solve import Study
from experiments.night_reports import (execute,wiring,oos,atomic,read,check,mean,torch,
                                        csvfile,table,numerical,np)
from experiments.night_calibrate import calibrate,propose
from scenarios.bureaucracy import Bureaucracy,BASE,A,B,C,D,I,CONTEXT
from experiments.n8_crosscheck import run_crosscheck

FACTORS={**A,**B,**C,**D}
assert len(FACTORS)==29


def grid(history,idx):
    from scenarios.bureaucracy import BANDS
    return propose(history,BANDS,{
        "u_escalation":("bypass_exemption",.55,.16,0.,1.),
        "u_conceal":("fake_boost",.45,.15,0.,1.),
        "fuse_trigger_rate":("fuse_threshold",.18,.06,0.,1.)})


def run(stage,key,fast):
    smoke=ORG/"_fast_smoke"/("CP-2A" if stage==1 else "CP-2B")
    folder=smoke if fast else ORG/key
    if not fast:
        check(read(smoke/"manifest.json")["status"]=="PASS","smoke required")
    spec=Bureaucracy()
    study=Study(spec,fast)

    def work():
        if fast and stage==1:
            cc=run_crosscheck(iterations=200,output=folder)
            pi=torch.full((4*16*24,5),.2,device="cuda")
            count=wiring(study,BASE,FACTORS,CONTEXT,folder,pi)
            extra=wiring(study,BASE,dict(prior_stickiness=(.1,.75),vis_asymmetry=(-.3,.3)),{},
                         folder,pi,"supplementary_wiring.json")
            p,pi=calibrate(study,BASE,folder,grid)
            return dict(wired=count,extra=extra,exact=cc["verdict"],oos=oos(study,p,pi,folder,True))
        p=read(ORG/"_fast_smoke/CP-2A/calibration.json")[-1]["parameters"]
        if key=="anchor" and not fast:
            from experiments.run_megumi_n8_t8_ext import anchor
            return anchor(study,folder,p)
        pi=torch.load(ORG/"anchor/policy.pt",weights_only=True)
        if fast:
            return smoke_b(study,p,pi,folder)
        if key=="oos":return oos(study,p,pi,folder,False)
        from experiments.night_design import organization
        return organization(study,p,pi,key,folder,A,B,C,D,I)
    execute(study,folder,work)


def smoke_b(study,p,pi,folder):
    from experiments.night_design import reduction
    check(wiring(study,p,FACTORS,CONTEXT,folder,pi)==29,"wiring count")
    small=reduction(study,p,pi,folder,fast=True)
    return dict(reduction=small,oos=oos(study,p,pi,folder,True))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--fast",action="store_true")
    parser.add_argument("--stage",type=int,choices=[1,2],required=True)
    parser.add_argument("--node")
    args=parser.parse_args()
    if args.fast or args.node:
        run(args.stage,args.node,args.fast)
    else:
        from experiments.overnight import main
        main("CP-2A" if args.stage==1 else "CP-2B")
