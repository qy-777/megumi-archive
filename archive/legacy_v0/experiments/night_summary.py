"""Summarize only measured, sealed artifacts; display all qualifying contrasts."""
from experiments.night_state import EXT,ORG,PLAN,read
import csv
import statistics


def fmt(value):
    if value is None:return "—"
    return f"{value:.6g}" if value else "0"


def report(state):
    lines=[]
    findings=[]
    for phase in PLAN:
        st=state[phase]
        for k,item in [("smoke",st["smoke"]),*st["nodes"].items()]:
            if item["status"]=="FAILED":
                lines.append(f'- {phase} / {k} 失败，见检查点诊断。')
    for root,title,smoke in [(EXT,"竞争基准",EXT/"_fast_smoke"),(ORG,"科层组织",ORG/"_fast_smoke/CP-2A")]:
        lines.extend(["",f"## {title}",""])
        link=root.name
        if (smoke/"factor_wiring_check.json").exists():
            checks=read(smoke/"factor_wiring_check.json")
            lines.append(f'接线检查 {sum(int(x["wired"]) for x in checks.values())}/{len(checks)}。')
        if (smoke/"calibration.json").exists():
            lines+=["","|轮次|调整参数|主效用|资源|稳定或信任|分心或越级|粉饰|熔断|未通过|",
                    "|---|---|---:|---:|---:|---:|---:|---:|---|"]
            for step in read(smoke/"calibration.json"):
                m=step["observed"];p=step["parameters"]
                cols=("u_win","u_res","u_stab","u_distract","u_conceal","fuse_trigger_rate") if root==EXT else (
                    "u_merit_promo","u_res","u_trust","u_escalation","u_conceal","fuse_trigger_rate")
                params=("budget","response_bonus","fuse_threshold") if root==EXT else ("bypass_exemption","fake_boost","fuse_threshold")
                lines.append("|"+str(step["round"])+"|"+" ".join(k+"="+fmt(p[k]) for k in params)+"|"+
                             "|".join(fmt(m.get(k)) for k in cols)+"|"+(", ".join(step["failed"]) or "通过")+"|")
        if (root/"anchor/anchor.json").exists():
            m=read(root/"anchor/anchor.json")["metrics"]
            lines.extend(["","锚点下尾 CVaR-10% 为 "+"，".join(f'{k[5:]} {v:.5f}' for k,v in m.items() if k.startswith("cvar_"))+
                          f'。归一化遗憾降幅 {m["nr_drop"]:.2%}。'])
        for folder in sorted(root.iterdir()):
            if not folder.is_dir() or folder.name.startswith("_"):continue
            if not (folder/"manifest.json").exists():continue
            node=read(folder/"manifest.json")
            if node["status"]!="PASS":continue
            name=folder.name
            result=node["summary"]
            if name=="h_e":
                lines+=["","### 折叠中层相对于完整模型","","|人数|期数|KL|TVD|加速倍数|","|---|---|---:|---:|---:|"]
                for v in result:
                    if v["variant"]=="collapse_middle":
                        lines.append(f'|{v["n"]}|{v["t"]}|{v["kl"]:.6g}|{v["tvd"]:.6g}|{v["speedup"]:.3f}|')
                lines+=["",f"[所有约简及四维偏差]({link}/h_e/reduction.md)。分布差异仅对应当前策略、分箱与样本，不证明所有策略下不可约简。"]
                continue
            for r in result.get("tier1",[]):findings.append((name,r))
            if "possible_branch" in result:
                lines+=["","五初值跨组标准差为 "+"，".join(f"{k} {v:.5f}" for k,v in result["sd"].items())+
                        ("。超过分叉提示线。" if result["possible_branch"] else "。未超过分叉提示线，不证明唯一性。")]
            if "transition" in result:
                with (folder/"surface.csv").open(encoding="utf8") as f:
                    surface=list(csv.DictReader(f))
                axes=list(surface[0])[:2]
                roots=list(result["transition"])
                for second in dict.fromkeys(r[axes[1]] for r in surface):
                    strip=[r for r in surface if r[axes[1]]==second]
                    for a,b in zip(strip,strip[1:]):
                        v,w=float(a["contrast"]),float(b["contrast"])
                        if v*w<0:
                            left,right=float(a[axes[0]]),float(b[axes[0]])
                            roots.append({axes[0]:left+v*(right-left)/(v-w),axes[1]:float(second)})
                low,high=min(float(r["contrast"]) for r in surface),max(float(r["contrast"]) for r in surface)
                lines+=["",f"{name} 全网格对比范围 [{low:+.5f}, {high:+.5f}]。"]
                lines+=["",f"[{name} 相面]({link}/{name}/surface.md) 按格点线性插值。"+
                        ("；".join("，".join(f"{k}={v:.5g}" for k,v in pair.items()) for pair in roots)
                         if roots else "两个方向均未发现符号翻转。")]
                if "rate" in result:lines.append(f'因子设计的熔断触发率为 {result["rate"]:.2%}。')
            if "timing" in result:
                lines+=["","**同时性成本**，按替代时序减同时决策报告，各维保留原符号。",""]
                for condition in ("timing","crowded"):
                    if condition not in result:continue
                    for row in result[condition]:
                        lines.append("- "+condition+" / "+row["timing"]+"，"+ "，".join(
                            f"{k} {v:+.5f}" for k,v in row.items() if k.startswith("delta_") or k in
                            ("simultaneous_collision_rate","policy_entropy_mean","miscoordination_rate")))
            if "horizon" in result:
                lines+=["",f"[视界与绑定]({link}/{name}/horizon.md) · [偏好对照]({link}/{name}/preferences.md)"]
        oos=root/"oos"
        if not (oos/"oos.json").exists():oos=smoke
        if (oos/"oos.json").exists():
            r=read(oos/"oos.json")
            gate=r["gate"]
            lines+=["","### 双口径 OOS"+("（仅冒烟）" if oos==smoke else "（全量）"),"",
                "零扰动复求四维最大绝对差 "+fmt(max(r["zero"]["absolute_error"]))+
                "。两档四维平均绝对斜率为 "+fmt(r["local"]["sensitivity"])+" / "+fmt(r["stress"]["sensitivity"])+"。",
                "","|档位|指标|平均绝对斜率|相关系数|平均绝对响应|2 × 配对均值标准误|","|---|---|---:|---:|---:|---:|"]
            for k in ("local","stress"):
                for dim,v in r[k]["per_dimension"].items():
                    lines.append(f'|{k}|{dim}|{fmt(v["slope"])}|{fmt(v["r"])}|{fmt(v["response"])}|{fmt(2*v["paired_mc_se"])}|')
            path=oos.relative_to(root.parent).as_posix()
            with (oos/"oos.csv").open(encoding="utf8") as f:
                measurements=list(csv.DictReader(f))
            lines+=["","|档位|维度|环境数|Oracle 减固定策略均值|最大绝对差|保持率均值|固定 / Oracle 均值|",
                    "|---|---|---:|---:|---:|---:|---:|"]
            for tier in ("local","stress"):
                sample=[item for item in measurements if item["tier"]==tier]
                for metric in r["zero"]["metrics"]:
                    gap=[float(v["oracle_"+metric])-float(v["fixed_"+metric]) for v in sample]
                    ratio=[statistics.mean(float(v[k+metric]) for v in sample if v[k+metric])
                           for k in ("retention_","vs_oracle_")]
                    lines.append(f"|{tier}|{metric}|{len(sample)}|{statistics.mean(gap):+.6g}|{max(map(abs,gap)):.6g}|{ratio[0]:.6g}|{ratio[1]:.6g}|")
            lines+=["","保持率是固定策略在扰动与基准环境下的比率。Oracle 为同预算重新训练的采样策略，不能视作每维上界。"]
            lines+=["",f'最大响应维度 {gate["metric"]}，方向一致性 {gate["consistent"]}，闸门 {gate["status"]}。'
                f'单边退化平均弹性 {r["unilateral"]:.6f}。[逐环境、保持率与 Oracle]({path}/oos.csv) · [单边记录]({path}/oos_unilateral.csv)']
    highlights=["","## 主要发现",""]
    for suite,target in [("suite_g","u_win"),("suite_h","u_stab"),("h_a","u_conceal"),("h_i","u_merit_promo")]:
        candidates=[r for k,r in findings if k==suite and r["metric"]==target]
        if not candidates:continue
        best=max(candidates,key=lambda item:abs(item["effect"]))
        tails=[r for k,r in findings if k==suite and r["metric"]=="cvar_"+target and r["factor"]==best["factor"]]
        tail=f'，下尾 CVaR-10% 差 {tails[0]["effect"]:+.5f}' if tails else ""
        highlights.append(f'- {suite} 中，{target} 的最大绝对 Tier-1 主效应来自 {best["factor"]}，高减低 {best["effect"]:+.5f}{tail}。')
    lines=highlights+lines
    lines+=["","## 审计口径","",
            "使用相同参数、训练种子、折扣和系综平均方式复求 Oracle。局部与压力档逐环境配对，按绝对响应均值除以绝对保真度变化均值计斜率。方向采用过原点斜率符号，配对 MC-SE 只计模拟误差。单边探针仅修改主角链路，禁止将本次经验斜率外推为数学上界。",
            "相变曲面检查两轴相邻网格点，竞争以熔断率减 0.5 为对比，科层以如实率减粉饰率为对比。未观测到过零不代表全域不存在相变。时序差为配对点估计，未做显著性检验。下表 q 显示 0 表示浮点下溢。"]
    lines+=["",f"## 全部 Tier-1 结果（{len(findings)} 项）","",
            "效应为高水平减低水平，H-F 为估计偏差造成的损失差。分套、分均值与下尾表校正。CVaR 是下尾，不代表每个维度的最坏情形。",
            "","|套件|指标|因子|效应|BH q|Lenth p|","|---|---|---|---:|---:|---:|"]
    for name,r in findings:
        lines.append(f'|{name}|{r["metric"]}|{r["factor"]}|{r["effect"]:+.6g}|{fmt(r["q"])}|{fmt(r["lenth_p"])}|')
    return lines
