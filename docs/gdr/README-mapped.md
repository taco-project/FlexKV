# Mapped GDR：编译与 SGLang 集成

本页说明兼容运行时的 mapped 后端安装与部署要求。完整的选路、owner 生命周期及错误边界见 [GDR 中文指南](README.zh-CN.md)（[English](README.md)）。

## 后端与环境要求

- `FLEXKV_GDR_BACKEND` 只接受 `auto|native|mapped`。`auto` 按显式 kernel-transfer 构建能力选择，不探测运行时包。
- mapped 要求 `FLEXKV_ENABLE_KERNEL_TRANSFER=0`；这是 host-only 编译方式，不代表运行时无需 GPU。原始传输路径采用 CE-only 策略，无需额外运行时开关，也不支持 `path: kernel`、GDS 或 nvcomp。
- native 注册 owner 的设备地址，并保留 NVIDIA SYNC_MEMOPS/RDMA flush 支持；mapped 则查询 `cudaPointerGetAttributes`，注册 owner allocation 的 **`hostPointer` peer mapping**。映射必须能被 verbs 注册，不保证任意兼容运行时或设备都支持。
- mapped 地址不是 host bounce buffer：layout 检查使用原设备地址，WQE/导出元数据使用映射地址及经检查的 storage offset。worker 不注册导入的 IPC alias，没有额外 GPU payload 拷贝。

**构建、导入 torch、验证和启动服务之前，先加载外部部署脚本**，例如 `source /path/to/runtime-env.sh`。平台环境变量、设备可见性、peer-memory 驱动和动态库路径均由部署方维护，仓库不自动设置。不要假定逻辑 GPU 编号与 NIC 编号相同。

## 编译与安装

先准备 C/C++ 编译器、CMake、项目 Python 构建依赖（包括匹配运行时的 torch）、libibverbs 和 liburing 开发头文件/库。下面的 `--no-deps --no-build-isolation` 保留部署环境，不会补齐缺失依赖。所有 Python 命令应使用启动 SGLang 的同一环境。

在仓库根目录执行：

```bash
source /path/to/runtime-env.sh
git submodule update --init --recursive
# setup.py 使用 build/include 和 build/lib。
cmake -S . -B build -DFLEXKV_ENABLE_MONITORING=OFF
cmake --build build -j
FLEXKV_ENABLE_METRICS=0 FLEXKV_ENABLE_P2P=0 \
FLEXKV_ENABLE_GDS=0 FLEXKV_ENABLE_NVCOMP=0 \
FLEXKV_ENABLE_GDR=1 FLEXKV_GDR_BACKEND=mapped \
FLEXKV_ENABLE_KERNEL_TRANSFER=0 FLEXKV_ENABLE_NVTX=0 \
python -m pip install -v --no-deps --no-build-isolation -e .

# 确认加载位置与编译能力，不是硬件正确性验收。
python -c 'from flexkv import c_ext; print(c_ext.__file__); print("GDR compiled:", c_ext.gdr_compiled())'
```

`FLEXKV_GDR_WR_API=1` 是可选的 extended verbs WR 构建路径，依赖 provider 支持，并非启用 mapped 的必要条件。切换构建配置后应确认实际加载的扩展与 Python 模块来自同一次安装；旧 Cython/扩展产物可能遮蔽已修改的源码，不要仅凭 editable install 成功判断版本。

## SGLang 配置与启动

使用已经兼容目标运行时的 SGLang 环境，保留其模型、TP、通信与设备可见性配置。FlexKV YAML 不负责设置这些项。

配置参考：[flexkv_mapped_gdr.yml](../../examples/sglang_adaption/flexkv_mapped_gdr.yml)。按机器内存调整 `cpu_cache_gb` 等容量。示例设置：

- H2D/D2H 都为 `path: gdr`、4 QP、`nic_names: []` 自动选卡、`polling` 逐层通知，诊断关闭。
- `on_init_failure: original`：初始化失败允许回退 CE。严格检查 GDR 时将两个方向改为 `error`，避免把 CE fallback 当成 GDR 成功。
- 需要自动选路时改为 `path: auto`；解析器默认是 `auto` + `avgbytes`，与示例强制 GDR 不同。
- **`use_dedicated_gdr_thread` 默认 false**，与生产 Python/C++ 默认值一致；不要假定增加线程一定更快。
- `d2h.batch_requests: 1` 默认关闭请求合并；H2D 不合并请求。

启动 Python/SGLang 之前设置：

```bash
source /path/to/runtime-env.sh
export FLEXKV_ENABLE_LAYERWISE_TRANSFER=1
export FLEXKV_LOG_LEVEL=WARNING
# 多进程 GPU serving 的 CPU 库线程池上限，可按负载调整。
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

`FLEXKV_ENABLE_LAYERWISE_TRANSFER` 控制 H2D GET 逐层搬运/通知，不能由 YAML 同名字段替代，不控制 PUT 的 D2H 所有权。默认让 `gdr.d2h.auto_layer_parallel: true` 自动处理符合条件的 shared-KV GDR 请求；显式设置 `FLEXKV_KV_SHARED_ACROSS_RANKS_MODE` 会关闭自动覆盖，让 CE/GDR 均遵循该所有权设置。`layer_parallel` 仅适用于相同 KV 副本，不影响 head-sharded KV。

在原有 SGLang 启动命令中追加以下参数（不是独立 shell 命令；配置路径相对于启动目录）：

```text
--enable-flexkv
--flexkv-config-file examples/sglang_adaption/flexkv_mapped_gdr.yml
```

运行时 NIC 配置是 YAML 的 `gdr.nic_names`，不是 `NIC_NAMES` 环境变量。自动选卡按进程内逻辑 GPU 的 PCI BDF 与 active port-1 NIC 的规范 PCI 路径计算 locality；路径缺失或最优候选并列时初始化失败，不使用同编号/首个枚举设备猜测。可在 INFO 日志中查看 `[GDR-NIC]`，必要时按逻辑 GPU 顺序显式填写列表。worker 使用 owner 握手选定的 endpoint。

## IPC、可见性与生命周期

host-only 默认兼容策略使用 PyTorch `reduce_tensor` 加 UUID/base/offset 重建，保留 allocator storage offset、映射复用与引用计数。导出/重建失败或逻辑设备不匹配时应报错，不能悄悄复制到另一 allocation。owner MR 元数据与 IPC 映射机制独立。不要未经验证覆盖 `FLEXKV_DISABLE_VMM_PROBE`、`FLEXKV_FORCE_DIRECT_IPC`、`FLEXKV_STRICT_IPC_MODE` 来强制走运行时可能不支持的 IPC 路径。

owner 注册期间必须持有 tensor。worker 先排空 RDMA 并销毁 sender，再释放 lease、IPC 映射和 host 注册；暂停/恢复要经过 worker barrier、owner MR 关闭和新 endpoint 重建。H2D 目标 block 提交前必须无 reader；D2H 的写入 kernel 必须已提交，源 block 保持到传输完成。D2H producer fence 在原始 allocation owner 进程执行，worker 自己的同步不能替代它。

mapped H2D 在通知前保留两步：

1. 对本 epoch 每个执行过 WRITE 的 QP 发小 RDMA READ read-back，并等待 CQ 完成。
2. 调用兼容运行时的 `cudaDeviceSynchronize`，保留额外可见性边界。

WRITE CQE 不等于 owner 的 consumer kernel 已能看到写入，worker context 同步也不能单独证明跨进程可见性。**不得在服务中设置 `FLEXKV_GDR_SKIP_FLUSH`，也不得未经跨进程硬件验证删除 read-back。** 初始化失败可按配置回退；开始 post 后若无法确认完成（部分 post、CQ 错误/超时、可见性失败），必须失败关闭，不能继续复用 buffer。没有 staging fallback。

host-only 推荐 `polling` 通知，尤其是运行时不支持 `cudaLaunchHostFunc` 时。逐层等待超时应先检查 worker、eventfd 和运行时错误；增加 `FLEXKV_LAYERWISE_WAIT_TIMEOUT_S`（默认 240 秒）不会修复缺失通知。

## 验证与性能解释

本提交仅保留小型 CPU 合同，入口与依赖见 [CPU 合同与硬件验证](README.zh-CN.md#cpu-合同与硬件验证)。`tests/gdr/test_contracts.py` 编译的是 fake CUDA/verbs 的 native/mapped 模型，`tests/test_rebase_gdr_config.py` 使用 mocked native extension。它们不要求真实 GPU/NIC，也**不能证明硬件可见性、实际 IPC 行为或性能**；此处不宣称任何验证已通过。硬件探针、性能扫描和 serving benchmark launcher 不在这套最小测试中。

上线前需在目标运行时和硬件上单独验证两个进程间的 H2D/D2H、layer-ready 后立即启动的 consumer、block 复用、owner lease 释放和重建。不要在通知与读取之间加入额外同步/临时 allocation 来掩盖可见性问题；同进程正确或最终读回正确都不是跨进程验收。

性能比较至少采用 **ABABAB** 多次交替测量（A 为基线，B 为 GDR），固定模型/TP、layout、fragmentation、cache/预热、NIC 和 CPU 线程设置，并报告运行间波动。单次 warm serving req/s 差异不能证明提升、回退或“噪声范围内”。微基准只测搬运，不代表服务收益；详细诊断日志应另跑，不纳入正式性能结论。

`OMP_NUM_THREADS`/`MKL_NUM_THREADS` 限制 CPU 库线程池，不限制 FlexKV 的 C++ CE/GDR 搬运线程，也不减少 GPU 计算进程。多进程环境的 CPU oversubscription 会干扰 CQ polling、eventfd 和调度，但合成负载中的现象不能直接外推为 serving 已存在相同瓶颈；应结合实际负载测量。
