import csv
from itertools import combinations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
if __package__:
    from .experiments import OUT, COLS, X, LEVELS, PAIRS, N, SEEDS, design, main as screen
else:
    from experiments import OUT, COLS, X, LEVELS, PAIRS, N, SEEDS, design, main as screen
if __package__:
    from .robustness import METRIC, main as scan
else:
    from robustness import METRIC, main as scan

# Two-sided Student critical value, 7 df.
assert len(SEEDS)==8
T = 2.3646242516


def read(name):
    with (OUT/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def ci(d):
    half = T*np.std(d,ddof=1)/np.sqrt(len(d))
    return f"{np.mean(d):.4f} [{np.mean(d)-half:.4f}, {np.mean(d)+half:.4f}]"


def table(lines,head):
    lines.extend(["","|"+"|".join(head)+"|","|"+"---|"*len(head)])


def plot_grid(rows):
    p,z = [np.unique([float(r[k]) for r in rows]) for k in ("p","z")]
    d,se = [np.array([float(r[k]) for r in rows]).reshape(len(p),len(z))
            for k in ("delta","se")]
    fig,ax = plt.subplots(figsize=(8,5),layout="constrained")
    im = ax.pcolormesh(z,p,d,cmap="RdBu",vmin=-abs(d).max(),vmax=abs(d).max())
    fig.colorbar(im,label="Change in A selection probability")
    ax.contour(z,p,d,levels=[0],colors="black")
    ax.contour(z,p,d+T*se,levels=[0],colors="black",linestyles="dashed")
    y,x = np.where(abs(d)<=T*se)
    ax.scatter(z[x],p[y],s=12,c="black",label="95% CI includes zero")
    ax.set(xlabel="Fidelity z",ylabel="Discovery p",title="Adaptive minus fixed | solid: zero, dashed: upper CI = 0")
    ax.legend(loc="lower left")
    fig.savefig(OUT/"phase.png",dpi=320)
    return f"{(d+T*se<0).sum()} 格显著为负，{len(x)} 格区间含零，{(d-T*se>0).sum()} 格显著为正"


def main():
    runs = read("runs.csv")
    keys = list(dict.fromkeys(r["metric"] for r in runs))
    cells = [name for name,_ in design()]
    def data(field):
        return np.array([float(r[field]) for r in runs]).reshape(len(cells),len(SEEDS),-1)
    means = data("mean")
    avg = means.mean(1)
    sd = np.sqrt(((N-1)*(data("sd")**2).sum(1)+N*((means-avg[:,None])**2).sum(1))/(N*len(SEEDS)-1))
    lines = ["# 三天方案遴选 · 实验结果","",
             "每格 8 个独立种子 × 300 条路径。跨配置复用随机数。区间为种子均值的逐项 95% t 区间，差值使用配对种子。无多重比较校正。详见 [设计](../DESIGN.md)。",
             "", "## L16 主效应贡献率（%）","",
             "分母为 16 个配置均值的离差平方和。余项含交互与抽样误差。排名按贡献降序，零值并列。"]
    y = avg[:16]-avg[:16].mean(0)
    ss = ((2*X-1).T@y)**2/16
    shares = 100*ss/(y*y).sum(0)
    factors = [f"F{i}" for i in range(1,10)]
    table(lines,["指标",*factors,"余项","排序（因子编号）"])
    for k,v in zip(keys,shares.T):
        order = " ".join(str(i+1) for i in np.argsort(-v))
        lines.append("|"+k+"|"+"|".join(f"{x:.2f}" for x in [*v,100-v.sum()])+f"|{order}|")
    lines += ["","下列两因子交互与主列完全混杂，不能据此证明独立性或无冗余。",""]
    for i,j in combinations(range(9),2):
        v = COLS[i]^COLS[j]
        if v in COLS:
            lines.append(f"- F{i+1} × F{j+1} 与 F{COLS.index(v)+1} 混杂")
    fig,ax = plt.subplots(figsize=(9,7),layout="constrained")
    fig.colorbar(ax.imshow(shares.T,cmap="Blues",aspect="auto"),label="Share of between-cell SS (%)")
    ax.set(xticks=range(9),xticklabels=factors,yticks=range(len(keys)),yticklabels=keys,title="L16 | marginal contributions")
    for i,j in np.ndindex(shares.T.shape):
        ax.text(j,i,f"{shares[j,i]:.1f}",ha="center",va="center",color="white" if shares[j,i]>50 else "black")
    fig.savefig(OUT/"anova.png",dpi=320)
    lines += ["","## 反转诊断（原表加 16 组）","",
              "下表为 32 组中水平 1 减水平 0 的均值差，消除两因子交互对主效应的混杂，仍可能含三阶及以上作用。"]
    table(lines,["指标",*factors])
    effects = (2*X-1).T@(avg[:16]-avg[16:32])/16
    for k,v in zip(keys,effects.T):
        lines.append("|"+k+"|"+"|".join(f"{x:+.4f}" for x in v)+"|")
    for l,(a,b) in enumerate(PAIRS):
        start = 32+4*l
        lines += ["",f"## F{a} × F{b}","", "两位依次为两因子水平。各格为均值 [区间] / 轨迹标准差。交互为 11−10−01+00。"]
        table(lines,["指标","00","01","10","11","交互 [区间]"])
        for j,k in enumerate(keys):
            d = means[start:start+4,:,j]
            stats = [f"{ci(v)} / {sd[start+i,j]:.4f}" for i,v in enumerate(d)]
            lines.append("|"+k+"|"+"|".join(stats+[ci(d[3]-d[2]-d[1]+d[0])])+"|")
    lines += ["","## 历史约简与矩阵稳健性","",
              "约简误差为窗口减全历史的期望差。系综按自适应减固定的符号与基准一致计数，零差单列理解为持平。"]
    table(lines,["指标","约简误差 [区间]","基准策略差","同号率","80 组差值范围"])
    ensemble = read("ensemble.csv")
    for j,k in enumerate(keys):
        base,*samples = [float(r["delta"]) for r in ensemble if r["metric"]==k]
        same = sum(np.sign(samples)==np.sign(base))
        lines.append(f"|{k}|{ci(means[-1,:,j]-means[-2,:,j])}|{base:.4f}|{same}/80 ({same/80:.1%})|{min(samples):.4f} 至 {max(samples):.4f}|")
    summary = plot_grid([r for r in read("grid.csv") if r["metric"]==METRIC])
    confirm = [float(r["delta"]) for r in read("confirm.csv") if r["metric"]==METRIC]
    lines += ["","## 甲获选率的策略差","",f"304 格中，{summary}。黑实线为估计零线，虚线为上置信限零线。初次扫描后选取角点 p=1、z=0.95 用独立种子再跑 80000 条配对轨迹，差值为 {ci(confirm)}。单点不代表稳定的正向区域。网格等权计数不代表现实概率。",
              "","[相区图](phase.png) · [贡献率热图](anova.png) · [逐种子统计](runs.csv) · [相区数据](grid.csv) · [系综数据](ensemble.csv)"]
    lines += ["","## 解读","",
              "F4 在乙展示质量上的 L16 贡献为 {:.2f}%，但加入反转后，F4 的均值差为 {:+.4f}。原表中 F4 与 F8×F9 混杂，应同时查看反转结果。".format(shares[3,keys.index("B_quality")],effects[3,keys.index("B_quality")]),
              "", "固定策略下无人排练或准备，展示质量代理必为零。自适应策略的质量优势依赖这一定义。甲获选率的负向变化与丙发现预约后参选有关。保持率仅描述给定扰动范围，不代表外部有效性。"]
    (OUT/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    screen()
    scan()
    main()
