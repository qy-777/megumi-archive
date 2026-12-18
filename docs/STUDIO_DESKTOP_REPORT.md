# MEGUMI Studio 桌面化完工报告

架构：PyWebView 原生窗口 + 后台 FastAPI + 本地 SQLite（`.megumi_data/megumi.db`）。前端只走标准本地 HTTP API，无 PyWebView 私有 Bridge；模板与前端解耦，前端零硬编码角色名/剧情。

## 1. 验收门禁（最新工作树实测）

| 门禁 | 命令 | 结果 |
| --- | --- | --- |
| 全量回归 | `.venv\Scripts\python.exe -m pytest -q` | **75 passed**, 2 subtests passed, 1 warning, 123.10s |
| 前端构建 | `cd studio/web && npm run build` | ✓ built in 2.81s（index/tune/pro 三块） |
| 前端 E2E | `cd studio/web && node check.mjs` | 4 段全 PASS（Play / Tune / Pro / Mods） |
| 桌面壳自检 | `python studio/desktop/app.py --check` | `{"ok": true, ..., "index": true, "assets": 4, "page": true, "static": true}`，自动空闲端口 6499 |
| 新增单测 | `pytest -q tests/test_studio_desktop.py` | 9 passed（旗舰模板、A_i、理论参数、SQLite 分支、归因/双求解器、体检、Mod、AI 脱敏、桌面 --check） |

`node check.mjs` 四段明细：Play（reveal / 归因 / PNG / 均衡对照 / 分支回档）、Tune（安全滑块 / 实时均值下尾 / 带入体验）、Pro（A_i 编辑 / YAML 源码 / 矩阵调节 / 体检 / 双求解器）、Mods（`.megumi` 导出 / 热导入 / manifest 校验）。

铁律核查：`git status --porcelain -- results/ reruns/ core/ solvers/` 为空；`studio/web/` 下 `.js/.jsx/.mjs/.html` 检索「加藤惠 / 安艺伦也 / 英梨梨 / 霞之丘诗羽 / 吃瓜社员 / 据绝对可靠的背影」零命中。

## 2. 桌面启动命令

```sh
python studio/desktop/app.py --check   # 只验健康与静态资源，不弹窗
start_desktop.cmd               # Windows 启动 1360×860 原生窗口（优先 .venv）
python studio/desktop/app.py           # 等价直接启动，自动挑空闲端口（优先 8000）
```

依赖见 `studio/requirements.txt`（新增 `pywebview>=5.0,<7`，实测 6.2.1）；前端需先 `cd studio/web && npm run build` 产出 `studio/web/dist`。浏览器版仍可用 `studio/web/start.cmd`。

## 3. 四阶段成果

1. **引擎表达力**：`actors.<id>.actions` 定义 $\mathcal{A}_i$（可为全局池子集或内嵌新 `Action`），`World.allowed` 掩码；`Theory` 暴露 8 项参数（三层矩阵 `M_out/M_base/M_in`、`meta_fp`、`source_attrition`、`joint_det_corr`、`silence_as_neg`、`memory_window`、`open_exit`、`time_weight`），边级 `noise` / `matrices` 单边覆写；新增后悔归因 `replay()/regret_analysis()`、`BestResponsePolicy`、`EquilibriumReference`（CFR+ 教学版）。
2. **持久化与生态**：SQLite `sessions/snapshots/endings/ai_presets`，round-level 快照、树状分支读档与冷恢复、结局图鉴 X/Y、AI Key 脱敏；`lint()` 世界体检仪；`.megumi` ZIP（`manifest.json` + 双 YAML）导入导出与 `worlds/` 热加载。
3. **桌面壳**：后台线程跑 FastAPI、`free_port()` 自动避让受限端口、`--check` 自检、`start_desktop.cmd`。
4. **三层 UI**：顶部严格 3 模式 + 右侧 Mod 库——Play（纯体验 + 全能复盘）、Tune（仅作者开放的安全滑块）、Pro（A_i/矩阵/理论参数/YAML 全能力工作台）。

## 4. `saekano_shuraba` 差异化动作清单（含加藤惠）

全局动作池 `send / check / idle`；`ui.role_actions` 只提供展示 label，前端按 API 返回的 label 渲染。

| 角色 | $\mathcal{A}_i$ | 专属动作名 |
| --- | --- | --- |
| `tomoya` 安艺伦也 | send, check, idle | 直接推进 / 核实 / 先咽回去 |
| **`megumi` 加藤惠** | **send, idle** | **简短回应 / 沉默** |
| `eriri` 英梨梨 | send, idle | 交稿 / 先搁笔 |
| `utaha` 霞之丘诗羽 | send, idle | 抢先交稿 / 收笔观望 |
| `bystander` 吃瓜社员 | send, idle | 传谣 / 吃瓜 |

人设与台词完整保留：`安艺伦也…先核实再解释`、`加藤惠…问清了也只给一句短回应`、社团 `据绝对可靠的背影透露……`、`voices.megumi.clear: 嗯，好。`；`check` 仅 `tomoya` 可用（唯一有核实的角色），其余四人无 `check`，`megumi` 的 `verify_scale: 0` 与 `presence: 0.45` 保留低存在感设定。

## 5. 实测示例（本机 HTTP API，seed=20261215）

**世界体检**：`POST /api/lint {"template":"saekano_shuraba","paths":256}` → `status=ok`，`seconds≈0.0117`（256 条共用随机数轨迹，CPU <1s）；5 项检查全 ok：配置键完整性、理论参数（8 项可配置）、死动作、退化边、无影响参数；`dead_actions / degenerate_edges / inert_params` 皆空。

**全能复盘**：以 `tomoya` 开局 8 轮动作 `send×7 + idle`，`POST /api/play/reveal` → 玩家得分 `0.25`，结局图鉴 `4/4`（本机累积解锁）。`regret_analysis.most_regretted = {round: 4, actual: send, alternative: check, gain: 0.03125}`；单因素归因首位 `披露率 disclosure`：单独关闭后得分回升 `+0.0625`，占可归因损失 `100%`（`表达层 M_out` 占 0%）。解释文本：「主要损失来自披露率 disclosure：单独关闭它后个人得分回升 +0.0625，占可归因损失的 100.0%。」复盘页可导出 PNG、对照罗生门真相、按轮次分支读档，并排对照 Best Response / Equilibrium。

**双求解器**：`POST /api/solve/best_response {"target_role":"tomoya","paths":1024}` → 81 个候选，均值 `0.0716 → 0.1122`（+0.0406），策略表如 `{∅: send, ⊥: idle, 0: send, 1: send}`；`POST /api/solve/equilibrium {"iterations":24}` → CFR+ 遗憾 `0.08616 → 0`（降幅 100%），`tomoya` 均值 `0.0754` / CVaR10 `-0.0974`，`utaha` `0.1892`、`bystander` `0.1829`、`eriri` `-0.0206`。

## 6. 说明

- 结局 `4/4` 与 `.megumi_data/megumi.db` 为本机运行累积状态，不入库（已在 `.gitignore` 忽略）；`worlds/` 仅保留 `.gitkeep`，E2E 热导入的临时 Mod 已清理。
- 新增/改动文件：`studio/schemas/`、`studio/server/`、`studio/desktop/`、`studio/web/`、`studio/templates/`、`tests/test_studio_desktop.py`、`studio/start_desktop.cmd`、`studio/requirements.txt`、`README.md`、`.gitignore`、`requirements.txt`、`docs/STUDIO_DESKTOP_REPORT.md`。本轮未做 git commit/push，工作树改动保持可审阅状态。
