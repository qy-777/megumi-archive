# 怎样复现这次实验

## 一分钟算出报告里的表格（免费，无需 API Key）

只要装有 Python 3.9 或更新版本即可。把 [reproduce.py](reproduce.py)、[cal.csv](cal.csv)、[test.csv](test.csv)、[lock.json](lock.json) 四个文件下载到同一目录，打开终端进入该目录。如果已经下载了仓库，直接进入 `docs/reports/triage`。

```sh
python reproduce.py
python reproduce.py --json > comparison.json
```

第一条命令在屏幕上打印推荐规则、两组追问的去向和各方案的得分。第二条可选，导出全部 25 种方案和追问记录号。Windows 上也可以用 `py`，macOS 或 Linux 上可以用 `python3`。

脚本只读本地文件，不调用模型。它先校验文件指纹，用 40 题重新选规则，再与测试前存档的选择核对，最后算另外 70 题的结果。你应该看到 MEGUMI 推荐方案追问 5 次，答对 15 题，答错 12 题，暂缓 43 题，共用 92,471 Token。

每题有三份独立的复核结果，分别对应只给摘要、附上整理者的判断、再附原记录。前两种方式各有允许和不允许追问两个版本，加上直接给全套材料，共五种。对“有依据”和“其余”两组题分别选五种方式之一，就有 5 × 5 = 25 种组合。允许追问时，只有模型确实提出请求才再计一次带原记录的复核。不同方案共用相同的实测回复。

## 用 MEGUMI 引擎交叉验证（免费）

在 MEGUMI 仓库根目录、可导入 Studio 引擎的 Python 环境运行以下命令。本次使用 Windows、Python 3.13、NumPy 2.5.5。统计复算不读取原始任务、模型对话或凭据，不需要 GPU。

```sh
python -B docs/reports/triage/verify.py
```

[verify.py](verify.py) 用引擎重放，确认两组题没有重叠、例题 #98 不在样本内，逐项对照独立脚本算出的 25 种方案的结果。成功时最后一行是 `All checks passed.`。汇报的 p 值使用双侧精确二项检验，只统计成对结果中不一致的条目。文件使用 LF 换行，SHA-256 按文件字节计算。

- [cal.csv](cal.csv) / [test.csv](test.csv) 每行对应一条真实轨迹，idx 为 MAST 的 Magentic_One_GPT4o 分组 trace_id。original 为历史提案匹配标志。flag 为中继判断，不能当作事实真值。hedge / note_hedge 为英文提示词的正则探针，不能独立证明语义损失。
- relay、short、tag、full 的 in / out 为实际 Token，ms 为单次端到端请求毫秒数，包含网络和并发等待。outcome 为 correct、error 或 hold。request 表示希望查看原材料，kept 为原文保留，invalid 表示结构不符合接口。暂缓不算正确。
- [simulate.py](simulate.py) 调用 Studio 的 Bindings 和 kernel.run。发件席按自身的支持度选协议，表达层将中继记录映射到字段，传播层按协议决定披露，解码层使用相应 DeepSeek 响应形成提交、暂缓或请求动作。收件席只有一次补取额度，提交动作看不到真值。选择补取时额外收取完整复核调用成本并用其结果结算，使用独立完整提示，不延续短提示对话。具体 Token、延时及正误在终局聚合。每份材料只采一次，属于经验响应表回放。
- [lock.json](lock.json) 保存全部标定值、代码指纹和推荐规则。事前提交 f73c419。约束和成本由作者设定，分支选择由枚举产生。5 种固定策略是 25 种规则的子集。不存在为本次实验训练的神经网络，也没有预设哪种通信更准确。

## 重新采集（可选，产生费用）

原始资料只作数据解析，不执行轨迹中的代码。复算包不含第三方原题、参考答案、API Key 或原始回复。需要重采时，在独立的本地工作目录放置以下文件。请先核对数据使用要求及外发权限。设置 DEEPSEEK_API_KEY 进程环境变量。重采会向 DeepSeek 发送选定的公开问题、答复及末次任务材料，不发送判分参考。不要在 Git 仓库内采集。

| 本地文件 | 固定来源 |
|---|---|
| mast.json | [MAST-Data, MAD_full_dataset.json](https://huggingface.co/datasets/mcemri/MAST-Data/blob/95118ac951421753cf1deb87ddea3b01e693c41b/MAD_full_dataset.json) |
| answers.parquet | [GAIA 公开验证副本](https://huggingface.co/datasets/jiyu9437/gaia_validation/blob/b106434b31b46063925799842e4967436707bf54/data/validation-00000-of-00001.parquet) |

本次原始数据读取用 Python 3.11、pyarrow 18.1.0、NumPy 1.24.4、httpx 0.29.0。以下 P 指向仓库中的本报告目录，工作目录为空目录加上述数据文件。重新锁定的文件只对应新一轮结果。不要用本报告的固定锁验证新数据。

```sh
python -B "$P/collect.py" cal --live
python -B "$P/simulate.py"
python -B "$P/collect.py" test --live
python -B "$P/reproduce.py" --data .
```

省略 `--live` 只读取工作目录中已存在的 `private/` 响应。每份响应绑定请求指纹，未自动重试或修复输出。最后一行用新目录的 40 题和新锁定的规则评估余下 70 题。重新请求模型需要 440 次调用，模型的随机性及版本变化会影响结果。脚本中的匹配器参照 [GAIA 评分逻辑](https://huggingface.co/spaces/gaia-benchmark/leaderboard/blob/main/scorer.py) 区分数字、列表和字符串，不等价于人工语义判定。

## 样本与敏感性

165 条公开轨迹中，151 条有最终答复。排除以 Assistant 收尾的 35 条（上一轮分析过此组）、没有外部执行者的 3 条、超长的 3 条，保留 110 条。[sample.py](sample.py) 将长度限制为题面 1,500 字符、提案 220 字符、末次材料 12,000 字符。排序与过滤在留出调用前冻结。曾浏览历史答案，不属于第三方双盲。

- 共同中继本身已读原始材料，故节省的是第二次传递的成本。完整材料只是末次工单及执行回复，不是全轨迹。没有测量检索、工具执行、人工退回处理和线上并发吞吐。
- 留出 70 题中，29 题被标为支持，其中 14 题原提案与参考不匹配。支持是与给定材料相符，不保证资料本身正确。其余 41 题也不能一概视作错题。短摘要和全证据间，7 题从暂缓变提交，2 对 5 错。不能据此推断完整证据普遍有害。
- #60 的别名会影响结论。#13、#39、#99 部分回复把“保留原答案”的提示解释文字一并输出，按原判定保留为错交。标定集有一份 full 回复缺 request，记暂缓。留出集无结构无效输出。请勿把一次事件的标签当成完整的认知错误率。
- 实际采集 440 次，输入 269,366、输出 9,878 Token。按 [DeepSeek Flash 公开价格](https://api-docs.deepseek.com/quick_start/pricing/) 中本次查询到的高峰缓存未命中单价（输入 0.30、输出 1.20 美元／百万 Token）估算约 0.093 美元，非账单。此为采集所有分支的成本，报告表格给出各部署策略各自使用的调用成本。
