from scenarios.competition_ext import SPEC,BASE,G,H
from experiments.night_solve import Study
from experiments.night_calibrate import calibrate,propose
from experiments.night_state import EXT


def grid(history,idx):
    from scenarios.competition_ext import BANDS
    return propose(history,BANDS,{
        "mask_rate":("budget",-6.,1.5,8.,15.),
        "u_distract":("response_bonus",.4,.08,0,.6),
        "fuse_trigger_rate":("fuse_threshold",.12,.04,.60,.74),
        "u_win":("prior_bias_A",.45,.09,.20,.50),
        "lock_rate":("content_vis",-.5,.12,.60,1.)})


from experiments.night_reports import (execute,wiring,oos,atomic,read,check,mean,torch,
                                        csvfile,table,numerical)
from experiments.night_state import SEED


def anchor(study,folder,p):
    records,pi=study.solve([p],True)
    output=mean(records)
    csvfile(folder/"anchor.csv",records)
    atomic(folder/"anchor.md",table([output]))
    atomic(folder/"anchor.json",dict(parameters=p,metrics=output,failed=study.spec.health(output)))
    numerical(study,records,folder)
    check(not study.spec.health(output), study.spec.health(output))
    torch.save(pi.mean(0),folder/"policy.pt")
    return output


def run(key,fast):
    folder=EXT/("_fast_smoke" if fast else key)
    if not fast:
        check(read(EXT/"_fast_smoke/manifest.json")["status"]=="PASS","smoke required")
    study=Study(SPEC,fast)
    def work():
        smoke=EXT/"_fast_smoke"
        if fast:
            p,pi=calibrate(study,{**BASE,"fuse_threshold":.74},folder,grid)
            result=anchor(study,folder,p)
            policy=torch.load(folder/"policy.pt",weights_only=True)
            count=wiring(study,p,{**G,**H},{"M_src_attr":{"content_vis":.9},
                "R_kernel":{"content_vis":.9},"M_kernel":{"content_vis":.9}},folder,policy)
            return dict(anchor=result,wired=count,oos=oos(study,p,policy,folder,True))
        p=read(smoke/"anchor.json")["parameters"]
        if key=="anchor":return anchor(study,folder,p)
        if key=="oos":
            policy=torch.load(EXT/"anchor/policy.pt",weights_only=True)
            return oos(study,p,policy,folder,False)
        from experiments.night_design import extension
        return extension(study,p,key,folder,G,H)
    execute(study,folder,work)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--fast",action="store_true")
    parser.add_argument("--node")
    args=parser.parse_args()
    if args.node or args.fast:
        run(args.node,args.fast)
    else:
        from experiments.overnight import main
        main("CP-1")
