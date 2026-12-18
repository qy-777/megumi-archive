# MEGUMI Archive

只读历史快照。活跃开发已拆分到 [引擎](https://github.com/qy-777/megumi)、[Benchmark](https://github.com/qy-777/megumi-benchmark)、[Lab](https://github.com/qy-777/megumi-lab) 和 [Studio](https://github.com/qy-777/megumi-studio)。

## 收录范围

- [legacy_v0](archive/legacy_v0/) 保留旧物理内核、求解器、场景、实验脚本、测试和已提交的结果文件。按拆仓前整理节点 7c03cd5837bc09937bbc033a3e8d0ec41077ee4c 的 Git 对象逐字节封存。
- [历史资料](docs/) 包含旧科研复现说明、审计记录、早期桌面交付说明和已停用的 triage 实验。文中的路径和命令对应当时的目录结构。
- [原始公开版本](https://github.com/qy-777/megumi/tree/7d12891881d71a74a7c48667e5f234934ebc7ac5) 保留拆仓前的提交历史。现役产品、评测套件和 SDK 的源码不在这里重复维护。

## 完整性校验

在归档根目录运行以下命令，核验历史文件的 SHA-256。该操作仅读取数据，不执行历史程序，也不反序列化旧模型。

~~~sh
sha256sum -c SHA256SUMS
~~~

本仓库不作为任何活跃产品的安装源或运行时依赖。
