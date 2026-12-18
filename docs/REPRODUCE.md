# 复现指南 · REPRODUCE.md

对应 `paper/MEGUMI_formal_spec{,_zh,_en}.tex` 形式化规范与归档实验的全部数值与结论。命令均在仓库根目录执行；Windows 用 `.venv\Scripts\python.exe`，Linux / macOS 用 `.venv/bin/python`（下文统一写 `$PY`）。

### 观测核核验

保留场景参数 `content_vis`。`core.channel.with_contact` 将指定层的行扩为 $[qP,1-q]$，其中 $q$ 为该参数，最后一列为吸收符号 $\bot$。未发现为 `None`。向量轨用 `K+1` 表示未发现、`K` 表示仅知接触，读取后的零值索引为 `0`。CUDA 沿用 `(meta,value)` 的紧凑编码 `(0,4)`、`(1,4)`、`(2,0)`。虚警、确认与沉默判断属于过滤后的记录。快速路径用原随机数槽位分解抽样，保持配对对照。安装后运行 `$PY -m pytest -q tests/test_contact_kernel.py tests/test_pure_engine_equivalence.py`。

## 1. 环境安装

以下为 POSIX shell 命令。Windows PowerShell 用 `py -3.13 -m venv .venv` 建环境，将下文的 `$PY` 命令前缀换成 `& .\.venv\Scripts\python.exe`。如使用 CUDA 13.0，请先安装匹配驱动。

需要 Python 3.11+、CUDA 可用的 NVIDIA GPU（全量实验在 RTX 4070 Ti SUPER 16 GB 上完成，显存峰值 2.99 GB）与 `fp64` 支持的 PyTorch。

```sh
python3 -m venv .venv
PY=.venv/bin/python
$PY -m pip install --upgrade pip
$PY -m pip install -r requirements.txt
# 若 pip 装到的是 CPU 版 torch，替换为 CUDA wheel（示例）：
$PY -m pip install torch==2.9.1+cu130 --index-url https://download.pytorch.org/whl/cu130
$PY -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
$PY -m pytest -q
```

`requirements.txt` 为 `torch>=2.2`、`numpy>=1.24`、`scipy>=1.11`、`pytest>=8`。CPU 可用于代码检查与单测；全量实验请用 CUDA。

## 2. 一键小规模全树精确核验

`(N=3,T=3,K=3)` 全支撑轨迹实现与表格式 CFR+ 对拍，200 轮迭代，1,093 节点 / 91 信息集 / 729 终局；策略与四维效用最大绝对误差 0.0（容差 1e-3）。结果写入 `reruns/megumi_n8_t8/crosscheck_details.json`，不达标会直接抛闸门错误。

```sh
$PY -m experiments.n8_crosscheck
```

## 3. 快速烟雾测试与全量复现

```sh
# 冒烟：小迭代，核验锚点健康闸门与 B–F 因子接线；输出隔离在 reruns/megumi_n8_t8/_fast_smoke/
$PY -m experiments.run_megumi_n8_t8 --device cuda --fast

# 全量：前置对拍 → 锚点闸门 → Suite A 双档泛化 → Suite B/C/D → Suite E/F → 双档 OOS
$PY -m experiments.run_megumi_n8_t8 --device cuda
```

历史 A–F 全量耗时 1884.1 s（31m24s），主种子 `20261215`，每评估批 65,536 条轨迹，显存峰值 2.99 GB。新输出集中在 `reruns/megumi_n8_t8/`：`audit_manifest.json`、`baseline_diagnostics.json`、`l32_ensemble_results.csv`、`anova_report.md`、`generalization_report.md`、各 suite 的 CSV / ANOVA、`suite_e_reduction.md`、`suite_f_calibration_bias.md`、`suite_d_copula_check.json`。`factor_wiring_check.json` 由 `--fast` 写入 `_fast_smoke/`。

### 3.1 含接触符号的定向复核

在干净的 `reruns/overnight/` 下依次执行。平级检查 17 项接线，科层第一阶段检查 29 项及两项补充接线。第二阶段冒烟依赖第一阶段生成的锚点策略。最后一条命令只读核验封存文件、复跑结果和论文表 1、2。

```sh
$PY -m experiments.run_megumi_n8_t8_ext --fast
$PY -m experiments.run_bureaucracy_n8_t16 --stage 1 --fast
$PY -m experiments.run_bureaucracy_n8_t16 --stage 1 --node anchor
$PY -m experiments.run_bureaucracy_n8_t16 --stage 2 --fast
$PY -m experiments.run_megumi_n8_t8_ext --node suite_g
$PY -m experiments.run_bureaucracy_n8_t16 --stage 1 --node h_a
$PY -m experiments.run_bureaucracy_n8_t16 --stage 1 --node h_i
$PY -m experiments.verify_reproduction
```

### 3.2 扩展场景全量复现

控制器依次执行 CP-0、平级扩展、两阶段科层与 CP-3。只执行到某一阶段可用 `--through CP-1`、`--through CP-2A` 或 `--through CP-2B`。全量运行与上节抽检各用一份干净检出。控制器会复用本地检查点，分块求解也会复用已有记录。更换源码或参数后请在新检出中运行。目录 `results/` 必须包含原始封存文件，控制器核验其哈希，新检查点、报告及扩展实验均在 `reruns/overnight/` 下。

```sh
$PY -m experiments.overnight --through CP-3
```

## 4. 论文编译

需要 Tectonic（或等效 XeLaTeX 工具链）；中文版另需 Fandol 字族。三份规范各自单文件自包含，在 `paper/` 下直接编译：

```sh
cd paper
tectonic MEGUMI_formal_spec_zh.tex
tectonic MEGUMI_formal_spec_en.tex
tectonic MEGUMI_formal_spec.tex
```

三份均为单文件，无外部 `.tex` 依赖。定义编号、跨场景一致性不变量与审计路径以源码中的表格为准。

## 5. 数值与审计口径

- 主种子 `20261215`；每行 10 组独立矩阵重复；正交设计分辨率 IV/V。
- 一级证据：绝对效应超过 `1e-4`，常规 / BH-FDR 校正 / Lenth 三类 p 值均 < 0.01；总平方和 < `1e-6` 判退化，不报 F/p。
- 双档全局漂移：局部 0.005–0.02、压力 0.03–0.08；单边链路退化 `[-0.08, -0.03]`；零扰动 Oracle 对齐误差 0.0。
- SHA-256 清单见 `results/megumi_n8_t8/audit_manifest.json`（15 项源码）、`results/megumi_n8_t8_ext/audit_manifest.json`（89 项产物 + 55 项源码）、`results/bureaucracy_n8_t16/audit_manifest.json`（157 项产物 + 55 项源码）。清单记录实验当时的源码哈希；后续审计修复改动过部分脚本，历史值不覆盖。

### 5.1 历史清单与等效性

`eea9941` 收录原始 N=4、N=8 记录，`7da2b5a` 收录平级扩展与科层清单。这些是数据入库提交，不能据此断定当时提交的每份源码与实验机文件逐字节相同。清单按文件原始字节计算，换行转换也会影响源码哈希。`tests/archive_sha256.json` 另覆盖前两组共 75 个文件。扩展和科层的 `sha256` 按各自结果目录解析，`source_sha256` 按仓库根目录解析。

自 `037f328` 起，内容可见度等价编译为含 $\bot$ 状态的转移矩阵。按主种子 `20261215` 复跑，表 1、2 和对应主效应在等价表示下完全复现。科层表 1 来自 `h_i` 四因子设计，不能用 `h_a` 全局主效应替代。分组时剔除中心点。详见[复现一致性检查报告](REPRODUCTION_AUDIT.md)。
