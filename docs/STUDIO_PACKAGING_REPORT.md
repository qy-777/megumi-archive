# MEGUMI Studio 跨平台打包完工报告

## 1. 当前平台产物

| 项目 | 值 |
| --- | --- |
| 平台标签 | `windows-x86_64` |
| 可执行文件 | `dist/MEGUMI-Studio/MEGUMI-Studio.exe`（11,564,982 B ≈ 11.03 MiB） |
| 完整目录包 | `dist/MEGUMI-Studio/`（145 个文件，67.96 MiB） |
| 分发归档 | `dist_release/MEGUMI-Studio-windows-x86_64.zip`（30.59 MiB） |
| 验收数据 | `dist_release/build_report.json` |
| 禁用依赖残留 | `[]`（无 torch / cuda / nvidia / scipy；NumPy 自带 `libscipy_openblas64_*.dll` 不计） |

## 2. 验收门禁

| 门禁 | 结果 |
| --- | --- |
| `pytest -q` | `75 passed, 1 warning, 2 subtests passed in 134.48s` |
| `cd studio/web && npm run build` | PASS |
| `node check.mjs` | Play / Tune / Pro / Mods 四段全 PASS |
| `python studio/desktop/app.py --check` | 五端点 + 首页/静态全 true |
| 冻结二进制 `--check` | 五端点 + `index/page/assets` 全 true（隔离 `MEGUMI_HOME`，自动空闲端口） |
| 冻结红线 `git diff --name-only` | `core/`、`solvers/`、`scenarios/`、`experiments/`、`results/`、`reruns/`、`scripts/run_market_suite.py`、`tests/test_market.py` 均未修改 |
| `POST /api/worlds/save` | 落盘 `user_data_dir()/worlds/<id>/`；`/mods/<id>/assets/<file>` 静态 200；坏路径 `../evil.png` → 422 |

## 3. 关键实现

- `studio/desktop/paths.py`：冻结态 `sys._MEIPASS` 与开发态隔离；`MEGUMI_HOME` → `~/.megumi_studio` 下 `megumi.db`、`worlds/`、`studio.log`。
- `studio/desktop/app.py`：GUI 无黑框日志重定向、`uvicorn.Config(log_config=None)`、自动空闲端口、`min_size=(1024,680)`、`--check` 干净退出。
- 内核纯 NumPy CPU：`studio/schemas/world.py` 用 `einsum('cij,cjk,ckl->cil')` 复合三层矩阵，无 `torch`/`cuda`；CFR+ 默认 200 轮（50–2000）、个人最优解、单步反事实后悔归因、256 轨迹世界体检仪均可用。
- 持久化：SQLite `sessions` / `timeline_nodes` / `unlocked_endings` / `ai_presets`，树状分支读档、结局图鉴、脱敏 AI 预设；`.megumi` 导入导出与 `worlds/` 热加载。
- 前端 Play / Tune / Pro 三层 + Mod 管理器，仅通过 `/api/*` 通信；Pro 支持自定义 CFR+ 迭代轮数与「另存为我的 Mod」克隆官方只读模板。
- 旗舰模板 `studio/templates/saekano_shuraba/` 为默认首页世界，五名角色 ID 为 `tomoya`（安艺伦也）、`megumi`（加藤惠）、`eriri`（英梨梨）、`utaha`（霞之丘诗羽）、`bystander`（吃瓜社员）；人设、台词与差异化 $\mathcal{A}_i$ 一字未动。

## 4. 本地打包命令

```bash
pip install -r studio/requirements.txt     # 纯 CPU 依赖，不含 torch/cuda/scipy
python studio/packaging/build.py                # npm ci + build → PyInstaller → 二进制 --check → 归档
python studio/packaging/build.py --reuse        # 复用 dist/ 已有产物，仅重跑验收与归档
```

构建器产物：Windows `dist/MEGUMI-Studio/MEGUMI-Studio.exe`、macOS `dist/MEGUMI-Studio.app`、Linux `dist/MEGUMI-Studio/MEGUMI-Studio`；归档命名 `MEGUMI-Studio-<os>-<arch>.zip`（Linux 为 `.tar.gz`）。

桌面启动（开发态）：`python studio/desktop/app.py` 或 `studio/start_desktop.cmd`。

## 5. 推送标签自动发布三端安装包

工作流 `.github/workflows/release.yml` 在 `push tags: ["v*"]` / `workflow_dispatch` 触发，三端矩阵 `windows-latest` / `macos-latest` / `ubuntu-latest`，Ubuntu 预装 `libwebkit2gtk-4.1-dev python3-gi gir1.2-webkit2-4.1`，各端执行 `python studio/packaging/build.py` 后上传 artifact，tag 触发时用 `softprops/action-gh-release@v2` 附上 `dist_release/*`。

```bash
git add -A && git commit -m "Release MEGUMI Studio desktop bundle"
git tag v2026.12.17
git push origin main --tags
```

推送后 GitHub Actions 自动产出 `MEGUMI-Studio-windows-x86_64.zip`、`MEGUMI-Studio-macos-<arch>.zip`、`MEGUMI-Studio-linux-<arch>.tar.gz` 并挂到 Release；也可用 Actions 页面手动 `workflow_dispatch` 试跑（手动触发只上传 artifact，不发 Release）。

## 6. 备注

- 本机 `pdflatex` / `xelatex` 不在 PATH，中文形式化规范用 Tectonic 0.17.0 的 XeTeX 引擎（xdvipdfmx）编译两遍，6 页、零 Overfull、零 undefined/missing；`pdftotext -layout` 复核无缺字、无乱码、表 2 行已分隔。
- 打包器 `--clean` 在本机受批量删除保护拦截时，使用 `--reuse` 完成验收与归档；真实 CI 环境无此限制。
