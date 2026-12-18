"""Run the fixed Market design on the shared CUDA graph and paired CFR backend."""
import argparse
import csv
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]

import numpy as np
import torch
from scenarios.market import SPEC, BASE, BANDS, FACTORS, params
from experiments.night_solve import Study, GraphCFR, check, matrices, mean, fidelity
from experiments.night_state import SEED, atomic, read, sha, files, verify
from experiments.night_reports import csvfile, table
from experiments.night_oos import retrain, sem
from experiments._suite_common import dirichlet_shift_ensemble
from experiments.templates.audit_stats import analyze, design, cvar, distances, markdown
from experiments.templates.safeguards import sensitivity_gate

OUT = ROOT/"reruns"/"market_n8_t16_p1"
DIMS = SPEC.metrics[:6]
TAIL = ["cvar_"+k for k in DIMS]
BASELINE = params(BASE)


def matrix(p):
    return matrices(p["Q"], p["alpha"])


class MarketStudy(Study):
    """Use all six tails and retain the shared fit, training and evaluation budgets."""
    paths_per_config = 3276

    def __init__(self, spec, fast=False):
        super().__init__(spec, fast)
        self.steps = self.anchor_steps = 360

    def evaluate(self, rows, mats, policies, seed=SEED+999, n=None):
        n = n or self.eval
        records = []
        for i in range(0, len(rows), 8):
            part = rows[i:i+8]
            c = len(part)
            graph = GraphCFR(self.spec, part, mats[i:i+c], seed)
            raw, _ = graph.simulate(policies[i:i+c].contiguous(), n*c, seed)
            for y in raw.view(len(self.metrics), n, c).permute(2,1,0).cpu().numpy():
                check(not y[:,-1].any(), "budget violation")
                check(np.allclose(y[:,[9,12,13,14]].sum(1), 1., atol=2e-6), "partition")
                z = y.astype(float)
                records.append(dict(zip([*self.metrics,*TAIL],
                               [*z.mean(0), *cvar(z[:,:6])]),
                               mc_se=z[:,:6].std(0, ddof=1).max()/np.sqrt(n)))
        return records


def graph_for(p, m):
    return GraphCFR(SPEC, [p], [m], SEED)


def sample(graph, policy, seed, train=False):
    raw, keys = graph.simulate(policy, 65536, seed, train)
    if not train:
        check(not raw[-1].any(), "negative resources")
    return raw, keys


def wiring(policy, folder):
    report = {}
    for name, levels in FACTORS.items():
        pair = []
        for value in levels:
            p = params(dict(BASE, **{name:value}))
            g = graph_for(p, matrix(p))
            y, _ = sample(g, policy, SEED+555)
            pay, keys = sample(g, policy, SEED+555, True)
            pair.append((g.params,g.cdf,y,pay,keys))
        diff = [float((a-b).abs().max()) for a,b in zip(*pair)]
        report[name] = dict(levels=levels, parameter=diff[0], kernel=diff[1],
                            outcome=diff[2], replay=diff[3], key=diff[4],
                            wired=max(diff[:2])>0 and max(diff[2:])>0)
    atomic(folder/"factor_wiring_check.json", report)
    check(sum(r["wired"] for r in report.values()) == 16, report)


def contrasts():
    x = design(17)[0][:,:16]
    interactions = np.stack([x[:,i]*x[:,j] for i,j in combinations(range(16),2)],1)
    check(np.array_equal(x.T@x, 64*np.eye(16)) and not (x.T@interactions).any(), "alias")
    return x, x.T@interactions


def plans():
    names = list(FACTORS)
    for label, idx in [("main",range(16)),("information",[0,1,2,3]),
                       ("resources",[8,11,14,15]),("frechet",[6,11,1,0])]:
        factors = [names[i] for i in idx]
        x = contrasts()[0] if label=="main" else design(4)[0]
        rows = [params(dict(BASE, **{k:FACTORS[k][int(s>0)] for k,s in zip(factors,line)}))
                for line in x]
        if label=="main":
            for j in range(4):
                center = {k:sum(v)/2 for k,v in FACTORS.items()}
                for k,bit in zip(("budget_2d_hard","silence_as_neg","memory_window",
                                  "action_timing","open_exit"),(0,1,2,0,1)):
                    level = (j&1, j>>1, (j&1)^(j>>1))[bit]
                    center[k] = FACTORS[k][level]
                rows.append(params(dict(BASE, **center)))
        yield label, factors, x, rows
    x = np.array(list(product((-1,1), repeat=2)))
    yield "prior_flow", ["prior_bias_I","payoff_timing"], x, [
        params(dict(BASE,prior_bias_I=.2 if a<0 else .5,payoff_timing=int(b>0))) for a,b in x]
    yield "regulation", [], None, [params(dict(BASE,audit_vis=v,fuse_penalty=w))
        for v,w in product(np.linspace(.2,.8,5),np.linspace(.15,1.2,5))]


def frechet():
    rows = []
    for q in (Fraction(1,5),Fraction(17,20)):
        for joint in (max(0,2*q-1), q):
            law = [1-2*q+joint,q-joint,q-joint,joint]
            check(min(law)>=0 and sum(law)==1 and law[1]+law[3]==law[2]+law[3]==q,"marginals")
            rows.append(dict(p=float(q), law=list(map(float,law))))
    return dict(order=["00","01","10","11"], rows=rows, max_marginal_error=0.0,
                scope="analytic detection opportunities conditional on both senders active")


def run_rows(study, folder, label, rows, offset):
    data = []
    for i in range(0,len(rows),8):
        chunk = rows[i:i+8]
        block, _ = study.solve(chunk, offset=offset+i)
        study.numerical(block)
        for j, rec in enumerate(block):
            index = i+j//study.reps
            data.append(dict(design=index,rep=j%study.reps,**rows[index],**rec))
        print(label,i+len(chunk),len(rows),flush=True)
    csvfile(folder/(label+".csv"),data)
    return data


def surface(data):
    grid = []
    for i in range(25):
        cell = [r for r in data if r["design"]==i]
        row = {k:float(np.mean([r[k] for r in cell])) for k in
               ("audit_vis","fuse_penalty","honest_rate",*DIMS)}
        row["difference"] = row["u_manip"]-row["honest_rate"]
        grid.append(row)
    roots = []
    for i,a in enumerate(grid):
        for step,axis in [(1,"fuse_penalty"),(5,"audit_vis")]:
            if i+step>=25 or (step==1 and i%5==4):
                continue
            b = grid[i+step]
            x,y = a["difference"],b["difference"]
            if x*y<=0 and x!=y:
                roots.append(dict(axis=axis, cells=[i,i+step],
                                  root=a[axis]+(b[axis]-a[axis])*x/(x-y)))
    return dict(grid=grid, interpolated_crossings=roots)


def analyses(study, folder, fast):
    x,alias = contrasts()
    atomic(folder/"design.json",dict(factors=FACTORS, codes=x, main_by_pairs=alias, frechet=frechet()))
    summary = ["# Market • high minus low", "Tier-1 requires all three tests. Other rows are retained."]
    for j,(label,names,x,rows) in enumerate(plans()):
        data = run_rows(study, folder,label,rows[:2] if fast else rows,1000*(j+1))
        if fast:
            continue
        if x is None:
            grid = surface(data)
            atomic(folder/"regulation.json",grid)
            summary.extend(["## Audit × sanction",table(grid["grid"]),
                            "Interpolated crossings: "+str(grid["interpolated_crossings"])])
            continue
        columns = list(names)
        if label!="main":
            for size in range(2,len(names)+1):
                columns.extend(" × ".join(s) for s in combinations(names,size))
            x = np.stack([np.prod(x[:,s],axis=1) for size in range(1,len(names)+1)
                          for s in combinations(range(len(names)),size)],1)
        for family,metrics in (("mean",DIMS),("CVaR10",TAIL)):
            y = np.array([[r[k] for k in metrics] for r in data]).reshape(len(rows),study.reps,-1)
            report = analyze(columns,metrics,y[:len(x)],y[len(x):] if len(rows)>len(x) else None,matrix=x)
            for r in report["effects"]:
                if r["status"]=="Tier-1" and abs(r["effect"])<=1e-4:
                    r["status"]="NEGLIGIBLE"
            atomic(folder/(label+"_"+family+".json"),report)
            summary.extend(["## "+label+" · "+family,markdown(report)])
    atomic(folder/"market_anova_summary.md","\n\n".join(summary)+"\n")

def reduction(folder, policy):
    rows = []
    for variant in ("full","pool_retail","drop_audit","fold_broker","compress"):
        p = BASELINE if variant=="full" else dict(BASELINE,**{variant:1})
        g = graph_for(p,matrix(p))
        pi = policy.clone()
        if variant=="compress":
            # Equal-weight projection over the three history bins of each symbol.
            cells = pi.view(4,16,24,5)[:,:,:21].reshape(4,16,7,3,5)
            pi.view(4,16,24,5)[:,:,:21] = cells.mean(3,keepdim=True).expand_as(cells).reshape(4,16,21,5)
        y,_ = sample(g,pi,SEED+999)
        times = []
        for _ in range(9):
            torch.cuda.synchronize()
            start = perf_counter()
            g.simulate(pi,65536,SEED+999)
            torch.cuda.synchronize()
            times.append(perf_counter()-start)
        elapsed = float(np.median(times))
        values = y[:6].double().cpu().numpy().T
        hist = np.histogramdd(values,bins=4,range=[(0,1)]*6)[0].ravel()
        check(hist.sum()==65536, "joint histogram")
        if variant=="full":
            reference, base_time, base_hist = values,elapsed,hist
        groups = 3 if variant=="fold_broker" else 4
        bins = 1 if variant=="compress" else 3
        rows.append(dict(variant=variant,logical_keys=groups*16*7*bins,
                         allocated_keys=g.keys,seconds=elapsed,speedup=base_time/elapsed,
                         means=dict(zip(DIMS,values.mean(0))),
                         delta=dict(zip(DIMS,(values-reference).mean(0))),
                         **distances(base_hist,hist)))
    atomic(folder/"reduction_audit.json",dict(samples=65536,seed=SEED+999,
           joint_bins=[4]*6, pseudocount=.5, direction="full || variant",rows=rows))


def outcomes(p,m,policy,seed):
    y = sample(graph_for(p,m),policy,seed)[0][:6].double()
    check(sem(y).max().item()<.002,"SE")
    return y


def oos(study, folder, policy, fast):
    p = BASELINE
    base = matrix(p)
    ref = outcomes(p,base,policy,SEED+999)
    oracle = retrain(study,p,base)
    y = outcomes(p,base,oracle,SEED+999)
    check(torch.equal(ref,y) and torch.equal(policy,oracle),"zero-shift oracle")
    result = dict(zero=dict(max_abs_error=0.,policy_error=0.,anchor=ref.mean(1).tolist(),
                            oracle=y.mean(1).tolist(),seed=SEED),metrics=DIMS)
    all_rows = []
    for tier,band,conc,off in [("local",(.005,.02),45,700001),("stress",(.03,.08),12,800001)]:
        ms,qs,skews = dirichlet_shift_ensemble(base,fidelity,band,4 if fast else 50,
                                             SEED+off,conc,tier=="local")
        np.save(folder/(tier+".npy"),ms)
        for i,m in enumerate(ms):
            check(band[0]<=abs(qs[i])<=band[1],"shift")
            if tier=="local":
                check(abs(skews[i])<=.02,"local skew")
            seed = SEED+off+i*100003
            a = outcomes(p,base,policy,seed)
            b = outcomes(p,m,policy,seed)
            c = outcomes(p,m,retrain(study,p,m),seed)
            row = dict(tier=tier,rep=i,seed=seed,dQ=qs[i],secondary=skews[i])
            for name,vec in (("base",a.mean(1)),("fixed",b.mean(1)),("oracle",c.mean(1)),
                             ("delta",(b-a).mean(1)),("paired_se",sem(b-a))):
                row.update({name+"_"+k:v for k,v in zip(DIMS,vec.tolist())})
            for k in DIMS:
                for name,den in (("retention","base"),("vs_oracle","oracle")):
                    v = row[den+"_"+k]
                    row[name+"_"+k] = row["fixed_"+k]/v if v else None
            all_rows.append(row)
            if i%10==0:
                print(tier,i,flush=True)
        csvfile(folder/"oos.csv",all_rows)
    result["global"] = {k:sensitivity_gate(all_rows,k) for k in DIMS}
    result["environments"] = len(all_rows)
    paths = [(0,1),(0,2),(0,3)]
    inverse = [(e.sender,e.receiver) for e in SPEC.edges]
    idx = [inverse.index(e) for e in paths]
    records = []
    for i,shift in enumerate(np.random.default_rng(SEED+900001).uniform(-.08,-.03,4 if fast else 10)):
        m = base.copy()
        m[idx] = matrices(p["Q"]+shift,p["alpha"])[idx]
        rest = np.delete(np.arange(len(base)),idx)
        check(np.array_equal(m[rest],base[rest]),"unilateral spill")
        dq = fidelity(m[idx])[0]-fidelity(base[idx])[0]
        check(-.08<=dq<=-.03,"unilateral shift")
        seed = SEED+900001+i*100003
        a = outcomes(p,base,policy,seed)
        b = outcomes(p,m,policy,seed)
        delta = (b-a).mean(1).tolist()
        records.append(dict(rep=i,dQ_A=dq,edges=paths,metric=DIMS[0],base=a[0].mean().item(),
                            fixed=b[0].mean().item(),delta=delta[0],paired_se=sem(b-a)[0].item(),
                            elasticity=abs(delta[0]/dq),signed_by_metric=dict(zip(DIMS,delta))))
    result["unilateral"] = records
    csvfile(folder/"oos_unilateral.csv",records)
    comparison = []
    for label,name in [("Comp","megumi_n8_t8_ext"),("Org","bureaucracy_n8_t16"),("Market",None)]:
        if name:
            path = ROOT/"results"/name/"oos/oos_unilateral.csv"
            check(read(path.parent.parent/"audit_manifest.json")["sha256"]["oos/oos_unilateral.csv"]==sha(path),name)
            with path.open() as f:
                points = list(csv.DictReader(f))
        else:
            points = records
        d = np.array([float(r["delta"]) for r in points])
        comparison.append(dict(topology=label,metric=points[0]["metric"],edges=str(points[0]["edges"]),
                          n=len(d),positive=int((d>0).sum()),negative=int((d<0).sum()),
                          mean_change=d.mean(),mean_absolute_elasticity=np.mean([float(r["elasticity"]) for r in points])))
    result["comparison"] = comparison
    atomic(folder/"oos_probes.json",result)
    atomic(folder/"cross_topology_comparison.md","# Unilateral degradation · fixed policies\n\n"+
           table(comparison)+"\nDifferent outcomes and paths. Comp and Org use archived probes.\n")


def five_initializations(study, folder):
    # Hierarchy multiplicity protocol extended to all six market outputs.
    samples = []
    for seed in range(SEED+1, SEED+6):
        rows, _ = study.solve([BASELINE], anchor=True, initial=seed)
        study.numerical(rows)
        samples.append(dict(initial=seed, **mean(rows)))
    sd = {k:float(np.std([r[k] for r in samples], ddof=1)) for k in DIMS}
    csvfile(folder/"multiplicity.csv", samples)
    return dict(samples=samples, sd=sd, possible_branch=max(sd.values())>.02,
                interpretation="SD > 0.02 is a descriptive alarm, not a uniqueness certificate")


def run(fast):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    folder = OUT/"_fast_smoke" if fast else OUT
    folder.mkdir(exist_ok=True,parents=True)
    study = MarketStudy(SPEC,fast)
    sources = {f.relative_to(ROOT).as_posix():sha(f) for d in ("core","experiments","solvers","scenarios")
               for f in (ROOT/d).rglob("*") if f.suffix in (".py",".cuh")}
    sources["scripts/run_market_suite.py"] = sha(Path(__file__))
    if not fast:
        smoke = OUT/"_fast_smoke"
        manifest = read(smoke/"audit_manifest.json")
        check(manifest["status"]=="PASS" and manifest["source_sha256"]==sources and
              verify(smoke,manifest["sha256"]),"run --fast with current code first")
    start = perf_counter()
    records, pi = study.solve([BASELINE],anchor=True)
    study.numerical(records)
    anchor = mean(records)
    print("anchor",anchor,flush=True)
    check(not SPEC.health(anchor),SPEC.health(anchor))
    stability = five_initializations(study,folder)
    atomic(folder/"anchor.json",dict(parameters=BASELINE,bands=BANDS,metrics=anchor,
                                   records=records,multi_init=stability))
    policy = pi.mean(0)
    torch.save(policy,folder/"policy.pt")
    wiring(policy,folder)
    print("wiring PASS",flush=True)
    analyses(study,folder,fast)
    reduction(folder,policy)
    oos(study,folder,policy,fast)
    atomic(folder/"training.json",study.traces)
    atomic(folder/"audit_manifest.json",dict(status="PASS",fast=fast,seed=SEED,anchor=anchor,
        paths_per_config=study.paths_per_config,multi_init=stability["sd"],
        steps=study.steps,anchor_steps=study.anchor_steps,replicates=study.reps,
        evaluation=study.eval,wired=16,device=torch.cuda.get_device_name(),torch=torch.__version__,
        seconds=perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated(),
        source_sha256=sources,sha256=files(folder)))
    print("STATUS: PASS",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast",action="store_true")
    run(parser.parse_args().fast)
