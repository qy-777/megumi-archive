"""代码驱动的泛化报告/全局清单再生成（不手工改任何数值）。

在求解器加入 Oracle 对比与判别力诊断后，重跑锚点均衡（确定性种子）与
双档样本外压力测试，并把结果同步写回 audit_manifest.json。
"""
import json

from experiments import run_megumi_n8_t8 as R


def main(device="cuda"):
    _, pi_star, _ = R.anchor(device)
    arms = R.generalization(pi_star, device)
    p = R.OUT / "audit_manifest.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    m["generalization"] = [
        {"arm": a["name"], "STATUS": a["band_gate"]["STATUS"],
         "dev_Q_range": [float(min(abs(d) for d in a["dev_Q"])),
                         float(max(abs(d) for d in a["dev_Q"]))],
         "mc_standard_error": a["mc_standard_error"],
         "sensitivity_per_unit_dev_Q": a["sensitivity_per_unit_dev_Q"],
         "oracle_solver": a["oracle_solver"]}
        for a in arms]
    # Oracle 复跑也是本次运行的一部分，显存峰值取全程最大（代码计算，非手工填）
    m["gpu_memory_peak_bytes"] = max(
        [m["gpu_memory_peak_bytes"]] +
        [a["oracle_solver"]["peak_memory_bytes"] for a in arms])
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    print("regenerated", p, "STATUS", m["STATUS"])


if __name__ == "__main__":
    main()
