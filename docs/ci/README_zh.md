# FlexKV 持续集成说明

[English](README_en.md)

本文介绍 GitHub Actions 工作流
[`publish.yml`](../../.github/workflows/publish.yml) 的执行环境、检查范围以及独立 GPU 和 SSD 实测报告的接入方式。

## 触发条件

`flexkv ci` 工作流在以下情况触发：

- 目标分支为 `main` 或 `dev` 的 Pull Request；
- 向 `main` 或 `dev` 分支推送代码。

构建作业只读取仓库内容，另一个作业读取 PR 变更文件和检查结果。PR 只上传测试报告。
受保护分支的 push 通过 CPU 和服务测试后，会将生成的 wheel 上传到 COS。

## Runner 和版本矩阵

| 项目 | 当前配置 |
| --- | --- |
| Runner | GitHub-hosted `ubuntu-22.04` |
| Python | `3.10` |
| PyTorch | `2.6.0` |
| CUDA toolkit | `12.4` |
| CUDA 架构 | `8.9`、`9.0+PTX` |
| 并行编译任务数 | `4` |

当前只有这一套构建配置，并不是真正的多版本矩阵。该 GitHub-hosted runner 是 CPU
runner：安装 CUDA 是为了编译 wheel，unit-test 阶段不依赖 GPU。

## CI 检查内容

`Build Wheel` job 按顺序执行：

1. Checkout Pull Request 或受保护分支的 commit。
2. 安装 Linux 编译依赖。
3. 安装 Python 3.10、CUDA 12.4 和 PyTorch 2.6.0。
4. 执行 `./build.sh --release`，其中包含 release 模式的 Cython 编译。
5. 安装 `requirements.txt`，然后强制安装刚构建出的 wheel。
6. 切换到 runner 临时目录并运行 CPU 单元测试。
7. 通过同机 IPC 测试共享服务，保留 CPU 和服务测试报告。
8. 仅在 push 到 `main` 或 `dev` 时，将 `dist/` 上传至 COS。

测试刻意在源码目录外运行，使 Python import 指向已经安装的 wheel，确保 CI 验证的是
实际构建产物，而不是 checkout 目录中的 Python 源文件。

## CPU 单元测试筛选规则

CI 会查找所有包含以下模块级 marker 的 `tests/**/test_*.py` 文件：

```python
import pytest

pytestmark = pytest.mark.unit
```

[测试入口](../../.github/workflows/scripts/dp_lifecycle.py)在没有匹配文件时失败。
每组测试限时 10 分钟，启用项目夹具，保留 `--maxfail=1` 和 `-o pythonpath=`。
在仓库根目录运行以下命令。

```bash
RUNNER_TEMP=$(mktemp -d) bash .github/workflows/scripts/run-dp-ci.sh cpu
```

要把新测试加入这个 CI 层级，需要：

1. 保证测试只依赖 CPU，不依赖 GPU、网络服务、存储设备或仓库 secrets。
2. 在模块级添加 `pytestmark = pytest.mark.unit`。
3. 确认测试可以在仓库目录外、使用已安装的 release wheel 运行通过。

## 在 Ubuntu 22.04 本地复现

在 FlexKV 仓库根目录执行以下命令。环境初始化脚本会安装系统依赖，可能需要 `sudo`
权限。

```bash
bash -x .github/workflows/scripts/env.sh
bash -x .github/workflows/scripts/cuda-install.sh 12.4 ubuntu-22.04
bash -x .github/workflows/scripts/pytorch-install.sh 3.10 2.6.0 12.4

TORCH_CUDA_ARCH_LIST="8.9 9.0+PTX" MAX_JOBS=4 ./build.sh --release
python -m pip install -r requirements.txt
python -m pip install --force-reinstall --no-deps dist/*.whl

export RUNNER_TEMP=$(mktemp -d)
bash .github/workflows/scripts/run-dp-ci.sh cpu
bash .github/workflows/scripts/run-dp-ci.sh service
```

## 参考耗时

2026 年 8 月 6 日的
[GitHub Actions run #31087143283](https://github.com/taco-project/FlexKV/actions/runs/31087143283)
执行成功，各阶段耗时取整后如下：

| 阶段 | 耗时 |
| --- | ---: |
| Linux 环境初始化 | 1 分 31 秒 |
| Python 初始化 | 30 秒 |
| 安装 CUDA | 5 分 06 秒 |
| 安装 PyTorch | 2 分 10 秒 |
| 构建 release wheel | 6 分 49 秒 |
| 安装 wheel 和测试依赖 | 5 秒 |
| CPU 单元测试步骤 | 4 秒 |
| Job 总耗时 | **17 分 05 秒** |

该次运行发现 12 个单元测试模块，结果为 `198 passed, 1 skipped in 1.01s`。总耗时只是
参考值，不是 SLA；runner 调度和依赖缓存状态都可能导致明显变化。

## DP 客户端生命周期验证

修改必测用例时，同步评审[用例及参数 ID 清单](../../.github/workflows/scripts/dp_required.json)。
清单独立于本次收集结果。必测项漏收、跳过、预期失败或意外通过都算失败，不影响其他
可选用例的正常跳过。服务测试运行真实服务循环，控制传输完成的时机。
`dp-lifecycle-*` 产物包含被测 SHA、导入路径、逐项结果、服务端时序和 JUnit XML。

修改四个 DP 生命周期测试模块、配套 CI 脚本，或同时修改 `kvtask.py` 和
`server/server.py` 的 PR 除了 **Build Wheel** 还须通过 **Verify DP hardware report**。
硬件环境待定时可以开 PR。仓库维护者须在合并前将两项检查设为必需。

1. 在项目认可的双 GPU Linux 机器上检出与 Build Wheel 一致的 **PR 合并 SHA**
   （`GITHUB_SHA`），构建并安装该版本的发行包。将 `FLEXKV_DP_SSD_ROOT` 指向物理 SSD
   上的可写目录，将 `FLEXKV_DP_SSD_DEVICE` 设为其挂载分区的设备路径。入口仅读取元数据
   核对挂载和旋转标记，执行方须确认实际介质。临时目录本身不能证明使用了物理 SSD。
2. 将 `RUNNER_TEMP` 设为全新的作业临时目录，运行
   `bash .github/workflows/scripts/run-dp-ci.sh hardware`。保留 `$RUNNER_TEMP/dp-reports/`，
   包括单 DP 和双 DP 的图重叠、SSD 命中、传输字节数和逐字节读回证据。
3. 把独立 CI 的 GitHub App ID 配置为仓库变量 `FLEXKV_DP_HARDWARE_APP_ID`。
   该应用在相同 SHA 上发布名为 `FlexKV DP hardware` 的检查。只有上一步成功并归档
   `hardware.json` 后才能报告通过。将 `details_url` 设为该报告的 HTTPS 链接，路径须以
   `/<完整 PR 合并 SHA>/hardware.json` 结尾。工作流核对最新一次匹配检查及链接，不下载
   报告。收到结果后重新运行 **Verify DP hardware report**。缺少配置、检查未通过或链接
   无效都会阻断验收。PR 工作流不直接在自托管机器上执行代码。

## 产物上传

COS 上传步骤只在 push 到 `main` 或 `dev` 时执行，需要配置以下仓库 secrets：

- `COS_SECRET_ID`；
- `COS_SECRET_KEY`；
- `COS_BUCKET`；
- `COS_ENDPOINT`。

工作流会把 `dist/` 上传到 `flexkv/<date>/<time>`。Pull Request 始终跳过日期生成和 COS 上传
步骤，因此 PR 中缺少 COS secrets 不应被判断为构建或测试失败。

## 当前未覆盖范围

GitHub 托管的 CPU 作业不验证：

- GPU 运行时正确性或 CUDA kernel 执行；
- 多 GPU、TP/DP/PP 真机传输或跨节点行为；
- SSD、GDS、RDMA、Mooncake、Redis 或 COS 数据往返；
- vLLM、SGLang、Dynamo 或 TensorRT-LLM 端到端服务；
- 性能回归或长稳测试；
- 其他 Python、PyTorch、CUDA 或 Ubuntu 版本。

这些路径在发布前仍需单独执行 GPU 和集成测试。

## 查看 Pull Request 状态

可以直接查看 GitHub Pull Request 页面，或使用 GitHub CLI：

```bash
gh pr checks <pr-number> --repo taco-project/FlexKV
```

发生失败时，应先定位第一个失败步骤并检查完整日志，尤其要区分构建/单元测试失败和依赖
secret 的产物上传失败；Pull Request 中跳过 COS 上传属于预期行为。
