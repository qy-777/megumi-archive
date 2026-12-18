"""四项学术严谨性修正的落地验证 + 从原始 CSV 重新生成四套 ANOVA 报告。

所有报告数值由 C.anova_md 直接从 CSV 计算；本脚本只做熔断校验与报告重生成，
不重新求解任何博弈。用法：
    .venv/Scripts/python.exe -m experiments.verify_academic_fixes
"""
import json

import experiments._suite_common as C
from experiments import _academic_gates as G
from scenarios import megumi_n8_t8 as S8

DVS = ("u_win", "u_res", "u_stab", "u_distract")
SUITES = [
    ("suite_a_dealiased_results.csv", "suite_a_anova_dealiased.md",
     "Suite A 去混杂 ANOVA（64 行折叠设计）",
     [f"X{i}" for i in range(1, 16)], ("X1*X10", "X2*X13"), []),
    ("suite_b_results.csv", "suite_b_anova.md",
     "Suite B 认知记忆与策略核解耦 ANOVA", [f"B{i}" for i in range(1, 6)],
     ("B1*B3", "B2*B3", "B1*B2"),
     ["准则 3 校准遗忘率 Δ=0.25；B5=+1 行为 imperfect_recall 近似前向仿真（如实记录）。"]),
    ("suite_c_results.csv", "suite_c_anova.md",
     "Suite C 多维异质资源与复合行动 ANOVA", [f"C{i}" for i in range(1, 6)],
     ("C1*C3", "C2*C4"), ["2D 异质资源 (time, energy) 成本矩阵秩=2；含原生复合行动 a4。"]),
    ("suite_d_results.csv", "suite_d_anova.md",
     "Suite D 联合可见度 Copula 与沉默归因 ANOVA", [f"D{i}" for i in range(1, 5)],
     ("D2*D3", "D1*D4"),
     ["准则 2：Fréchet–Hoeffding 上下界 + 独立基准，边缘还原误差 <1e-8。"]),
]


def regenerate_suite_reports():
    summary = []
    for csv_name, md_name, title, labels, inter, notes in SUITES:
        path = C.OUT / csv_name
        md = C.anova_md(title, path, DVS, labels, interactions=inter, notes=notes)
        (C.OUT / md_name).write_text(md, encoding="utf-8")
        st = {dv: C.anova_from_csv(path, dv, labels, inter) for dv in DVS}
        degenerate = [dv for dv in DVS if st[dv]["practical_significance"] == "DEGENERATE"]
        negligible = sum(1 for dv in DVS for m in st[dv]["main"] + st[dv]["interactions"]
                         if m["flag"] != "OK")
        # 熔断校验：DEGENERATE 段落内不得出现任何数值型 F/p
        bad = []
        for dv in degenerate:
            block = md.split(f"## {dv}")[1].split("## ")[0]
            for m in st[dv]["main"] + st[dv]["interactions"]:
                if m["F"] != G.F_P_SUPPRESSED or m["p"] != G.F_P_SUPPRESSED:
                    bad.append(f"{dv}:{m.get('factor', m.get('term'))}")
            assert "DEGENERATE" in block and "1660" not in block, \
                f"熔断未生效: {md_name}/{dv}"
        summary.append({"suite": md_name, "source_csv": csv_name,
                        "degenerate_dvs": degenerate, "negligible_terms": negligible,
                        "suppressed_F_p": sum(1 for dv in DVS
                                              for m in st[dv]["main"] + st[dv]["interactions"]
                                              if m["flag"] != "OK"),
                        "fuse_leaks": bad, "status": "PASS" if not bad else "FAILED"})
    return summary


def verify_generalization():
    p = C.OUT / "generalization_report.json"
    if not p.exists():
        return {"status": "PENDING", "hint": "等待 Step 4 重跑"}
    r = json.loads(p.read_text(encoding="utf-8"))
    arms = [{"name": a["name"], "tier": a["tier"], "band": a["band"],
             "realized_abs_dev_Q": a["dev_Q_abs_range"],
             "gate": a["band_gate"]["STATUS"]} for a in r["arms"]]
    return {"status": "PASS" if all(a["gate"] == "PASS" for a in arms) else "FAILED",
            "tiers": r.get("tiers"), "arms": arms,
            "decay_curves_present": all("decay_curves" in a for a in r["arms"]),
            "seed_step2_range": r.get("seed_step2_range")}


def main():
    check = {"academic_constraints": G.ALL_CONSTRAINTS,
             "n8_self_check": S8.self_check(),
             "suite_anova_fuse": regenerate_suite_reports(),
             "generalization_two_tier": verify_generalization()}
    check["status"] = {"STATUS": "PASS" if all(
        s["status"] == "PASS" for s in check["suite_anova_fuse"]) and
        check["generalization_two_tier"]["status"] == "PASS" else "FAILED"}
    out = C.OUT / "academic_fixes_verification.json"
    out.write_text(json.dumps(check, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": check["status"],
                      "suites": [(s["suite"], s["degenerate_dvs"], s["suppressed_F_p"])
                                 for s in check["suite_anova_fuse"]],
                      "oos": check["generalization_two_tier"]["status"],
                      "n8": {k: check["n8_self_check"][k] for k in
                             ("gate_rejects_u_win_ceiling",
                              "gate_rejects_u_distract_floor",
                              "oos_pseudo_reject", "d_response_non_dominated")}},
                     ensure_ascii=False, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
