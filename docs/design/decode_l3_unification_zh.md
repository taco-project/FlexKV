# GLM-5.3 Flash Decode L3：从一次 PD 请求看如何复用 FlexKV A

> 已实现并完成 NVIDIA PD 验证。第一至四节保留设计评审时的流程、估算和验收计划；**实际改动、实测结果、限制与启动方式见第五节**。FlexKV 唯一开发基线 A：`34aa4715a87a7c1b5cb85e94a58ebd68ee8d3ff2`。SGLang 基线：`feat/add_d_enable_flexkv@30c0218c83`。V2 是 SGLang 选择 A 原生接口的开关，不是 FlexKV 的版本判断。

**两种部署，只在 SGLang 选路。**

- 不设置或设置 `SGLANG_FLEXKV_DECODE_L3_V2=0`（默认）：SGLang 保留现有入口，配合另一个分支提供的旧 FlexKV 包。旧代码、旧包的发布与维护不进入 A。
- P、D 及独立 bootstrap 进程统一设置 `export SGLANG_FLEXKV_DECODE_L3_V2=1`：使用从上述 A 提交新建分支构建的包。沿用现有拉取、写入和成本模型开关。V2 只支持本次自动协商，不依赖旧包、旧布局文件或旧缓存对象。
- 两条路径按配置延迟导入。不探测包版本，不在异常时换接口，不支持新旧包混跑。可选 L3 不可用时按现有规则走普通 PD，与切换接口无关。

**从 A 的初始化流程出发。** P 沿用 `FlexKVConnector` 注册；D 的 `DecodeL3Reader(layout, namespace, store_config, settings)` 已能直接接收 FULL。原 Writer 把 DSV 的选池、配置和公共初始化写在一起，只需让 GLM 也能提供已绑定的布局，再进入同一套槽分配、预热、采集和后台发布流程。保留 A 原有 DSV 行为不是兼容旧 GLM 包。

**决策：让 D 读写 A 的 P 已经在使用的对象。** FlexKV 提供 P 实际注册的字节布局，SGLang 用已有 PD 工具把 D 的物理池与之配对。FULL 只调整 buffer 引用顺序，联合 STATE 只扩展原 gather 的源寻址。SGLang 决定哪些页可以省传、哪个时刻可以取快照。Writer 沿用 A 的批量 PUT 和回执，能否恢复由 P 按实际可用的连续前缀判断。

这里有两个独立的收益。**D 拉 FULL** 节省本次 P→D 传输，不改变 P 要算多少；**D 写 FULL + STATE** 才可能让下一次请求的 P 少算。两者能单独开关，不能以其中一个命中证明另一个也工作。

**范围：当前单节点 PP4 的 P、PP1 的 D、GLM-5.3 Flash + DFlash2。** 验收看 D 写入后 P 能恢复、D 能分担 PD 传输、成本模型能选择采用或拒绝。生产代码预计 **约 500–880 行**（逐项合计 FlexKV 210–370 行，SGLang 291–506 行）。Router、P 恢复、PD 数据传输协议、成本公式、FULL 单行搬运及 Store 均不改。预算和取舍见第三部分。

## 一、按时间顺序看一次请求

对照标准脚本 `/cfs/leolingli/glm53/121401/start_91x_real_pd.sh`：HTTP PD Router，Mooncake，P 为 PP4/TP2/CP2，D 为 PP1/TP8/EP8、Attention DP8/CP1，每个请求只有一个 D attention owner。每页 256 token，DFlash2 窗口 2,048 token。以下按依赖顺序说明，P 和 D 有并行工作，并非依次执行所有步骤。

先区分两种 L3 对象：**FULL** 是一整页主模型 KV 和对应 Index-K，**STATE** 是某个完整页末端的 KDA（Mamba 状态）和该边界之前的 draft K/V 窗口。两者使用同一前缀哈希、不同对象类型。不是每个 FULL 都必须有 STATE。

**行数口径**：每步标题是相对两仓基线的预计修改量。共享实现只计一次。第 0 步是启动，第 2 步含首次绑定，不是每个请求都要重复做。第三部分按模块汇总的是同一份预算，不重复相加。

### 0. 实例启动：在 SGLang 选路，P 按 A 注册｜85–145 行

- **FlexKV 45–75 行**：末 stage 留存原生摘要和 PP 传递 10–20 行，保留必要格式 15–25 行，提供已注册的有序组和字节位置 20–30 行。
- **SGLang 40–70 行**：开关和启动分流 10–20 行，P/D 身份组合 15–25 行，P 打包及接入原发布入口 15–25 行。继续使用现有握手字段，不加 RPC。

P 的 `FlexKVConnector._configure_mamba_registration()` 汇总各 PP stage 的主 KV、Index-K 和 KDA，只在末 stage 加入 draft 窗口。P 在 bootstrap 服务发布权重身份、布局描述和摘要。D 启动时独立计算本地权重身份；自动模式下，此时还不知道选中哪个 P，不应假设 Reader/Writer 已建好。

**哪些已有，哪些要补：**

- **权重是否相同**：P 末 stage 在构造 `DraftCachePlan` 时已经算出主模型和 draft 的摘要。只保留这两个值并随原 `all_gather_pp()` 分发。D 独立取本地摘要。SGLang 负责组合成握手身份，不比较含拓扑的计划指纹。见 §二.1.1。
- **P 把字节存在哪里**：A 已汇总 PP 各组、生成对象大小和命名空间。复用计划提取物理格式的逻辑，把实际注册顺序和必要格式通过 SGLang 的 `/route` 交给 D，不再汇总一次。见 §二.1.2。
- **D 从哪个 buffer 读写**：原 DSV Writer 根据 `decode_l3_prefill_peer` 在 D 推导布局。GLM 直接消费 P 的描述，SGLang 用本地物理池和 PD 已填好的 `KVArgs` 配对层和分片，FlexKV 接收排好序的引用和切片。只在首次绑定时做，计入第 2 步。见 §二.2.1、§二.4.2。

### 1. Router 同时发给 P 和 D｜0 行

`sgl-model-gateway/src/routers/http/pd_router.rs` 的 `select_pd_pair()` 选一对 worker，`inject_bootstrap_into_value()` 填入 P 的 bootstrap 地址和 `bootstrap_room`，`execute_dual_dispatch_internal()` 并发发出两份请求。P 失败则取消配对的 D 请求；正常由 D 的生成结果返回客户端。

**V2 不改 Router。** room 用于关联两边的一次传输，不是 L3 缓存键。Router 不查询 L3，不决定省传长度，也不等待 D 写回。

### 2. P 准备计算，D 用实际物理池初始化 A｜195–335 行

- **FULL 和公共描述，SGLang 60–100 行，FlexKV 0 行**：在原握手处识别 V2 描述 15–25 行，配对并排列引用 20–35 行，对照 `PageLayout.entries` 10–15 行，对照 `KVArgs` 及接入驻留页检查 15–25 行。不在 FlexKV 实现旧布局类。见 §二.2.1。
- **联合 STATE，SGLang 70–120 行，FlexKV 0 行**：准备 KDA 和 draft 源视图 15–25 行、调用已有分片函数 20–40 行、将切片对应到 P 的对象位置 35–55 行。只开 Reader 时跳过。FlexKV 仅扩展共享 gather，计在第 7 步。
- **创建实例 60–105 行**：SGLang 调用原生构造入口 20–35 行，FlexKV Writer 接收已绑定布局与必要参数 40–70 行。
- **后续请求复用绑定，SGLang 5–10 行**：读写共用当前 peer 的校验结果，不重复绑定。第 2 步合计 FlexKV 40–70 行、SGLang 155–265 行。
- P 的请求预取、现有握手协议、A 的 Host 分配及注册均为 0 行。首次初始化耗时与正常请求分开验证，见 §二.5。

- **P 侧**：`prefill.py::create_sender()` 建立发送端。`flexkv_cache_lifecycle.py::prefetch_request()` 在设备前缀之后发起预取，必要时从 L3 拉到本地存储。`FlexKVHybridRadixCache.match_prefix()` 协调各 rank 的设备命中，再通过 `lookup_kv()` 查本地可恢复数据。预取与实际恢复是两步，不在请求准入时同步等待远端查询。
- **D 侧**：从 P 的 `/route` 响应取得或复用已缓存的能力信息。`decode.py::_init_receiver()` 比对权重，`bind_decode_l3_peer()` 对首个兼容 peer 校验布局、绑定物理池，按开关建立 Reader 和 Writer。后续请求须有匹配的身份、有效的布局证明和相同的 capability；仅有相同的 capability 字符串不足以启用读写。不能就地替换已注册的布局。

**失败分两类**：双方明确报告的权重身份不同，现有接收端会中止该请求，不能降级为普通 PD。可选布局缺失或不受支持、但没有权重冲突时，跳过 L3 优化。V2 保留这个区别。

### 3. D 在分配 GPU 页之前预取 FULL｜40–70 行

SGLang 25–45 行：适配请求句柄、配置、提交和等待判断。FlexKV 15–25 行：Reader 透传请求作用域和布局版本。成本公式、GET 分波逻辑均为 0 行。

握手进入 `WaitingForInput` 后，`pop_preallocated()` 先调用 `_submit_l3_prefetch()`。必须有同一 capability、允许 DSA 后缀、early allocation、延迟释放和单个目标 owner。重建请求、特殊输入或无法证明页映射的配置沿用原门禁。

候选结束页是 `min(prompt_len - 1, req._compute_max_prefix_len(prompt_len)) // 256`，至少留一个输入 token 给 P。可证明的 D 本地驻留前缀决定候选起点。Reader 只占用 Host 槽，按容量截断范围；从 token 0 开始算链式哈希，只 GET 需要的 FULL 页。缺页、短读或迟到结果不能把中间的空洞算作命中。

**V2 变化**：SGLang 将请求转交 A 的 `submit_prefetch()`。保留 A 的成本模型、分波探测、限流和连续命中判定。标准脚本默认开启成本模型，预取等待预算 `wait_budget_s=0`，不为 GET 多等一轮。这个预算不控制第 4 步的 Pod 提交槽等待。

### 4. D 分配后确认真正能交付的前缀｜16–26 行

SGLang 16–26 行：查询就绪范围、传递分配流事件并提交 H2D 15–25 行；仅在提交给 A 时用 `pages.tolist()` 转换目标页号 1 行，避免 NumPy `int32` 参与 GPU 地址运算时溢出。PD 仍发送原 `int32` 数组。FlexKV 0 行：沿用 A 的提交槽策略和 FULL scatter。驻留页对接 `PageLayout.capacity` 已计入第 2 步，检查在本步执行。复现见 §四.1。

`_commit_l3_prefix()` 用实际前缀锁、请求页表和 DSA 页号复核驻留段，并检查输入和作用域没变。若实际起点比预估更早，取消旧尝试，按真实起点再试一次，不跳过缺页。只采用从实际起点连续就绪的部分。

把 D 已驻留长度记为 `R`，本次成功提交 H2D 的 FULL 页数记为 `N`，则 `wire_prefix_len = R + 256 × N`。这是 **D 已承诺负责的范围**，不是 P 本地缓存命中长度，也不是 H2D 已经完成。D 只把剩余主 KV 目标页及协商后的 DSA 后缀发给 P，同时携带 `decode_prefix_len` 和 capability。

**V2 变化**：SGLang 复用 `allocation_fence()` 和 `commit_h2d()`。开启成本模型且 Pod 槽被占用时，A 按原策略在约 1.5 ms 的预算内重试。最终未取得槽时返回 `False`，尚未发起 H2D，可用原前缀走普通 PD。若提交结果不明，禁止让 P 再覆盖同一段；进入失败排空流程。

### 5. P 独立计算剩余输入，按 D 的承诺发送｜0 行

`mooncake/conn.py::_accept_decode_l3_metadata()` 校验目标数、capability 和页对齐。`prefill.py::finalize_bootstrap()` 记录 `start_send_idx`，`_send_kv_chunk()` 只省略 D 已负责的主 KV。**只有该 room 明确协商了 L3 后缀，Index-K 才随之裁剪**；普通 D radix 命中并不自动改变 DSA 传输。

P 仍要交付当前请求末端的 KDA、完整的 DFlash2 窗口、必要的 DSA 尾部状态以及首个采样 token 等元数据。D 不从 L3 恢复旧 STATE 来替代本次 P 的最终状态。P 还可按已有策略异步发布 prompt，D 的预取不能假定这次发布已经完成。

**V2 不改 PD 协议和 P 的计算路径。** 即使 D 能取到 33 页，P 如果没有可恢复的对应状态，仍需自己计算。

### 6. D 等两边都完成后才开始 Decode｜25–45 行

SGLang 轮询、释放、取消和请求排空 15–25 行，`finish()` 异常清理及持续驱动本地回收 5–10 行，进程退出时调用 A 原生 `close()` 5–10 行。FlexKV 0 行。请求页回收仍要求 PD 与 H2D 双完成；进程退出不要求 A 返回旧共享 Store 的关闭回执。

`DecodeL3GatedKVReceiver.poll()` 等待 PD 成功和本地 H2D `READY`；接收队列核对元数据及 room，`_commit_transfer_to_req()` 只向请求写入第 2 步验证过的 peer capability，随后释放读尝试并交给 Decode。即使本次没有采用 L3 页，合法的 peer 仍可用于后续写回。若 A 的 `finish()` 抛错，适配器须先将该尝试交给原生取消与回收路径，不能只记日志后丢掉句柄。见 §二.3.2。

失败时分开证明两件事：远端 P 已停止写入（所需 ACK），本地 H2D 已排空。`resolve_deferred_releases()` 在两者都成立后才回收目标页。超时只隔离，不能强制复用。尚未返回的 GET 仍占用自己的 Host 槽，不应拖住已安全的 GPU 页。

### 7. D 跨过有效边界，采集新页和联合快照｜140–255 行

**A 的 P 端已有 Mamba + Draft 联合存储，D 端 Writer 也已有“FULL + 可选尾对象”的写入流程。** 第 7 步的 FlexKV 改动共 **110–200 行**，分为两类：

- **适配已有 Writer，50–90 行**：`checkpoint()` 接收外部边界和请求作用域 20–35 行；将单个 SWA 页号换成联合快照的源行号并校验 20–35 行；单条与合批构键传入对象类型和布局版本 10–20 行。
- **扩展 D 端共享 gather，60–110 行**：这是本步唯一缺少的底层搬运能力。原来一个对象只能按同一行号读各个 buffer 的整行；联合 STATE 要按不同物理行号读 KDA 和 draft，还要按 P 的 TP2 布局读取行内切片。扩展原 kernel，不另写一套搬运路径。

其余工作：

- **SGLang 30–55 行**：复用请求过滤并转换快照参数 15–25 行，在请求释放前提交本批采集 15–30 行。快照边界计算和 Ring 管理均为 0 行。
- **直接复用，0 行新增算法**：FULL 页号翻译、仅在目标末页附加快照、`pages_per_step` 策略、容量计算和拆批、CUDA 事件保护、D2H、批量 PUT、去重及回执。Writer 构造与 STATE 分段计划已计入第 2 步。

SGLang 的 `_record_decode_l3_spec_track()` 和 `_describe_decode_l3_checkpoint()` 确定可见边界 `end`、Mamba 物理槽和按时间排序的 draft 页。Writer 只对通过资格检查的请求采集。先把 GPU 读取及保护源数据的事件排入流，再允许请求结束和槽复用。D2H 和远端 PUT 在后续异步执行，客户端收到结果不代表 L3 已发布。

**V2 变化**：A 原来从最后一页推导一个 SWA 页号。GLM 让同一个 Writer 在 `end` 处采集一份联合 STATE，来源是一个 Mamba 槽和最多 8 个 draft 页。SGLang 在 `checkpoint_batch()` 返回前调用 A 的 `finish_step()`，不等远端 PUT。发布顺序和成功条件不变。见 §二.4。

### 8. 下一次请求复用 D 的结果｜0 行

在相同模型、布局、请求作用域及 token 前缀下，P 的 `flexkv/prefetch/planner.py::_query()` 对 Mamba 路径同时查询 KV 和 MAMBA 键。先取连续 FULL 前缀，再选其中最后一个存在的 checkpoint。若仅有 FULL，D 仍可能用它省传，但 P 不能凭它恢复 KDA；应回到更早的有效快照或重算。

P 沿用 `prepare_pp_stage_restore()` / `apply_pp_stage_restore_decision()` 统一各 stage 的恢复位置，`init_load_back()` 和 `_bind_ring_load()` 安排回载及 Ring 绑定。设备已有主 KV 时还可能只补状态（`mamba_draft_only`）。只有通过 `_require_mamba_restore_complete()` 等恢复检查，才可从该边界继续计算。**P 可少算的长度、D 已驻留的长度、D 让 P 省传的长度是三个不同的量。**

**V2 不新增 P 端恢复路径。** 这里反过来规定了 D Writer 必须生成的对象、键和字节顺序。验收必须看到后续 P 实际加载并正确续写，不能只看 PUT 成功。

**按流程合计**：启动、绑定和 peer 校验 280–480 行，D 拉取、提交和回收 81–141 行，D 采集和发布 140–255 行，共 **501–876 行**。Router、P 发送和下一次 P 恢复均直接复用。

## 二、按调用点确定最小改动

**先看 A 自己的 DSV 路径。** Reader 接收 `PageLayout`，对候选 FULL 分波 GET，按就绪前缀做 H2D。Writer 在初始化时选择 FULL-only 或 FULL + SWA；`checkpoint(req)` 推出已完成页，`_emit_range()` 翻译 FULL 页号和可选的最后一页 SWA 页号，`_execute_capture_chunk()` 合批采集并做 D2H，`_write()` 在后台收齐回执。原流程已经有“主对象 + 可选尾对象”的位置。GLM 复用这个位置，只改变尾对象的**来源、寻址和构键参数**，沿用原发布条件。

### 1. 启动：从 A 的注册结果取值｜第 0 步，85–145 行

以下身份和注册合计 75–125 行。SGLang 开关与启动分流另计 10–20 行，见 §二.3.1。

#### 1.1 P、D 如何比较权重｜25–45 行

**A 已有。** `weights_identity.py:104,132` 的 `draft_cache_identity()` 调用 `weights_digest()`，在输入字典的副本中填入 `weights_digest` 和 `draft_weights_digest`。`draft_cache.py:313` 的 `build_draft_cache_plan()` 把这份字典和实际层号、dtype、DFlash2 Ring 格式及窗口一起计算指纹。`connector.py:6663–6664` 用 `build_layout_fingerprint()` 和末 stage 的计划指纹生成 `sglang-pp-draft-cache-v1:{layout}:{tail_fingerprint}`。这个 `v1` 是 A 的命名空间格式，不是旧代码包的版本号。

**缺口。** P 只有末 stage 持有 draft 计划，计划只暴露混合了物理布局的指纹。即使权重完全相同，PP4 和 PP1 的指纹也可能不同。不能从指纹还原两份摘要，也不能直接哈希整个身份字典，因为它还可能含有本地路径和拓扑。SGLang 已有 `prepare_decode_l3_identity()` 和 `_init_receiver()`，只缺它们能比较的值。

1. **FlexKV 留存原值，10–20 行。** `draft_cache.py:191,313,350` 在 `DraftCachePlan` 末尾增加可选摘要对，取自 `description["identity"]` 的 `weights_digest` 和 `draft_weights_digest`。`connector.py:6599–6618` 随现有 PP 收集元组带出末 stage 的值。不在 FlexKV 生成握手 JSON 或模拟旧 connector 的私有属性。若生效配置影响缓存字节但尚未进入计划，只补到 GLM 原有计划的指纹输入，防止相同权重、不同配置串用对象；指纹算法和 DSV 输入不变。
2. **SGLang 组合身份，15–25 行。** P 从注册结果取摘要对，D 的 `prepare_decode_l3_identity()` 调 A 的 `draft_cache_identity()` 取本地摘要对。两端共用一个小函数，将两份摘要及必须一致的生效配置按固定顺序做 SHA-256，排除路径、rank、PP/TP 和角色专用参数。输出当前握手接受的 `{"weights":"auto-v1:<64位小写十六进制>"}`。任一必要摘要缺失不判为相同。`auto-v1` 是现有 PD 字段格式，不要求 FlexKV 实现旧的 `detect_glm53_weights_identity()`。

**末 stage 代表 P 的前提。** 当前单节点各 stage 共用同一份不可变制品及生效配置。沿用 `connector.py:599–605` 的计划失败处理和同 stage 指纹比对，以及 SGLang 的跨 rank 发布一致性检查。它们能检查发布结果一致，不能证明非末 stage 独立加载的文件相同。异构制品部署须逐 stage 核对，不在本次范围。末 stage 身份缺失时不发布自动 L3 能力。

**明确采用 A 的保证。** `weights_digest()` 对超过 64 MiB 的文件采样；`*.pt` 已覆盖 DFLASH 的 `mask_embedding.pt`。不另写 safetensors 解析、全文件扫描、文件锁、重试或另一套缓存。代价是采样不能识别任意字节变化，目录中无关文件也可能造成不命中。要求部署期间权重不可变；要求严格代际隔离时，由制品系统提供 A 已支持的 `SGLANG_MODEL_WEIGHTS_DIGEST` 和 `SGLANG_DRAFT_MODEL_WEIGHTS_DIGEST`，覆盖实际生效的制品和旁路配置。默认自动模式不依赖手填 ID。

#### 1.2 P 导出哪一份布局｜50–80 行

**A 已有。** `connector.py:6443,6608` 的 `_configure_mamba_registration()` 已生成 `full_specs`、`specs`，把 draft K/V 按窗口序号放入末 stage，调用 `all_gather_pp(local)` 汇总分组和各 stage 层数。`configure_mamba_pool()` 已校验组和容量，并算好 `snapshot_bytes`。不改 P 的存储布局、页大小或数据搬运。

**缺口。** PP 汇总让 P 的各 rank 知道完整布局，不会自动使 D 知道每一段属于哪一层。SGLang 的 `get_prefill_pd_capability()` 已能发布描述，但 A 没有提供它调用的 `export_decode_l3_layout()`。这里取注册结果做一次序列化，不从模型参数重新推导。

- **补充格式约 15–25 行。** `draft_cache.py:319–349` 已在构造指纹时提取池布局、逻辑 dtype、层号、行宽及复制标志。复用其中的取值逻辑，必要时抽成小函数，不保留或传输整份计划。它只覆盖建计划的本地池，不是 PP 全局布局。各 stage 注册时只补扁平 `LayerGroupSpec` 无法还原的成员类型、原始行形状、MLA/Index-K 编码、Conv 分组依据及 draft 布局，随同一次 PP 收集传递。
- **提取有序组约 20–30 行。** 复用 `common/config.py:310,315,782` 的 `ModelConfig.pp_stage_layer_groups()`、`MambaPoolConfig.pp_stage_layer_groups()` 和 `pp_stage_num_layers_of()`。按 stage 取组，累计层号基址，局部层号只转换一次。对完整的 FULL、STATE 布局分别调用 `common/storage.py:258` 的 `KVCacheLayout.group_region()`，取 `(rank_stride, span)`，累加前面各组的 `span` 得到起点。不能只看单个 stage，否则会漏掉末 stage 的复制组，误判其他组的 rank 跨度。
- **SGLang 打包发布约 15–25 行。** 上两项在 FlexKV，仅提供本地注册结果；SGLang 按注册顺序将类型、全局层号、格式、组起点、行宽、rank 跨度、draft 序号放入现有 `decode_l3_pd_layout`，附带页长、两种对象大小、身份、`cache_format_namespace` 和 `cache_config.mooncake_store_layout_version` 的最终值。不传 GPU 地址、路径或整份模型配置。

`disaggregation/prefill.py:370–389` 当前先读旧 connector 的 `_decode_l3_weights_identity` 再调用 `get_prefill_pd_capability()`。V2 先从上述注册结果生成身份，直接写 `kv_args.decode_l3_weights_identity` 并沿用固定权重门禁；发布布局继续复用现有规范化、摘要、多 rank 比对和 `/route`。即使只有 Writer，也要发布身份。FlexKV 不实现旧 `export_decode_l3_layout(identity=...)`，也不负责握手协议。

### 2. 绑定：把 P 的注册结果变成 D 的一次性搬运描述

#### 2.1 FULL：SGLang 配对物理池，直接构造 A 的 PageLayout｜第 2 步，SGLang 60–100 行

**已有。** SGLang 的 `_verified_decode_l3_pd_layout()`、`_decode_binding()` 和 `bind_decode_l3_peer()` 已处理 capability、单 owner 限制和活跃布局锁。`disaggregation/utils.py:1060` 的 `build_transfer_entry_pairs()` 按层号配对两侧成员；A 的 `draft_cache.py:354` 的 `standard_target_groups()` 已处理 MLA 分页、非连续层号及 `skip_topk_layers`。`dsv41_decode_l3_common.py:138` 的 `PageLayout(groups)` 已检查行连续性，生成 `entries`、偏移、容量和 tile 映射。

**缺口。** PD 配对解决的是两端 GPU 上的哪一层对应哪一层，不知道这一层在 L3 对象内的字节位置。例如，P 按 `[stage0 KV, stage0 Index-K, stage1 KV, stage1 Index-K, …]` 存储，D 的本地组却可能是 `[全部 KV, 全部 Index-K]`。即使总页宽相同也不能直接拼接，见 §四.1。D 只重排引用，不复制 GPU 数据，不重建 P 的 `ModelConfig` 或 `MambaPoolConfig`。

1. **SGLang 接收描述，15–25 行。** `disaggregation/common/conn.py:101–129` 的 `_verified_decode_l3_pd_layout()` 目前直接导入旧 FlexKV 布局类。保留公共身份、capability 摘要和页长检查，V2 只识别本次描述标记、必要字段及基本类型，返回原字典。P 发布与 D 绑定共用相同格式，不构造 `GLM53DecodeL3Layout` 或第二份模型配置。FULL 在下述配对中验证实际覆盖，STATE 在 §二.4.2 生成分段时验证，不再单独遍历两遍。
2. **SGLang 配对 FULL，20–35 行。** V2 在 `_decode_binding()` 中从 `full_attention_layer_id_mapping` 取层号，调用 A 的 `standard_target_groups()`。分别对主 KV、Index-K 取 P 和 D 的全局层号，按类型各调用一次 `build_transfer_entry_pairs()`，将 D 引用填回 P 的原始位置。非空组必须显式提供完整层号、两侧数量相等，不允许按位置兜底。该函数按出现顺序消费重复层号，不会拒绝所有多余目标；当前 FULL 同类型同层应唯一，调用方还要检查重复和遗漏。无需第二套层号匹配算法。
3. **SGLang 对照 P、D 布局，10–15 行。** 复用 `PageLayout(groups)` 生成的 `entries` 和 `size`。A 的 `PageLayout.full()` 用本地 DSV 规格核对总跨度，不知道 P 注册的组序，不能当作跨端校验。只补一次逐项对照：在转为字节视图前核对物理格式；按 P 顺序比对成员类型、全局层号、`entry.offset`、`entry.width` 和最终 `size`。不重算 D 偏移，不重复检查连续性。主 KV 和 Index-K 共用同一物理页号，原有 `base + row × width` 寻址成立。
4. **SGLang 对照 PD 注册与驻留页，15–25 行。** `decode_l3.py:231–258,279–288` 已有 `prove_resident()` 和 `_matches_pd_buffers()`，但最后调用的 `bound.matches_pd_buffers()`、`bound.validate_full_pages()` 不在 A 中。V2 只接下面两个缺口，不移植旧绑定类：
   - **首次绑定约 10–17 行。** `decode.py:673–717` 和 `disaggregation/utils.py:1624–1650` 已把主 KV 与 DSA 的地址、总字节数、每页字节数分别放进 `KVArgs`。沿用 `_matches_pd_buffers()` 的类型和数量门禁，直接与 `standard_target_groups()` 返回的实际行视图 `(data_ptr(), nbytes, 每行字节数)` 按类型、按本地顺序对照，再重排引用。Index-K 跳过层须与 PD 的非分配占位对应，不能忽略活动层缺失。不能只把池的注册函数再调用一次与自身比较，也不能拿 P 的 PP 顺序去比 D 的 PD 数组。
   - **请求期驻留页约 5–8 行。** `prove_resident()` 已验证锁、页内连续性、请求页表和 DSA 页号。仅对它已经得到的 CPU `resident_pages` 检查页号不重复且 `0 < page < PageLayout.capacity`。容量由 A 取全部成员的最小行数，不重新遍历各池，不再从 GPU 读回。这些页已驻留，不会进入 scatter。

**新写入的 H2D 目标页检查 0 行。** `decode.py:1704–1712` 已检查传输页与 DSA 后缀一致、与驻留段不相交；A 的 `dsv41_decode_l3_scatter.py:101–114` 在实际复制前检查数量、重复页、零页及越界。直接沿用，不在调度器再扫一遍。异步复制阶段报错仍按第 6 步失败排空，不能当作提交前拒绝。

Reader 用 `PageScatter` 写回，Writer 用 `PageLayout.gather()` 读出。当前 `cuda_2d` 映射到 A 的 `ce` 后端。`dsv41_decode_l3_scatter.py::_memcpy2d()` 已按运行时选择 CUDA 或 HIP，并非 AMD 专用。P、D 现场 PyTorch 均为 `2.14.1+cu130`，可解析 `cudaMemcpy2DAsync` 和 `Stream.priority_range`；这只证明接口存在，实机还需确认 `copy_method` 和结果。

`bind_decode_l3_peer()`、`create_reader()`、`create_writer()` 现在会分别走 `_decode_binding()`；V2 只绑定一次 FULL，读写共享，Writer 另加 STATE。只开拉取不要求本地有可写的快照源，STATE 源不兼容也不应禁掉已校验的 FULL 读取。请求期仍用 `_resident_tree()` 和 `prove_resident()` 证明持锁的页没有被替换。绑定检查“是不是同一个池”，驻留证明检查“这次是不是同一批页”。

**后续 peer 校验，另计 SGLang 5–10 行。** `common/conn.py:3214–3242` 允许保留 capability 而丢弃无效布局；`decode_l3.py:564–572` 在首个 peer 绑定后直接返回。因此“实例已绑定”不能替代“本次 peer 可用”。V2 在取得或更新 `/route` 信息时验证身份、描述摘要和页长，复用已有证明。每个请求只比较当前 peer 的有效身份、布局证明和已绑定的 capability，不重新解析布局或注册缓冲区。

`decode.py::_submit_l3_prefetch()` 和 `_commit_transfer_to_req()` 共用这个判定，不修改共享的 peer 信息。证明缺失或布局不同则本请求既不从 L3 拉取，也不向 Writer 传递写回资格；明确的权重冲突仍在 `_init_receiver()` 中止请求。不要用“是否提交过 GET”代替写回资格，否则只写模式和成本模型拒绝拉取的请求都会失去写回机会。

#### 2.2 复用原生 Key，统一哈希输入

原生构键函数 0 行。读侧参数接入 15–25 行计在第 3 步；写侧参数和对象类型分别包含在第 2 步 Writer 构造、第 7 步发布预算中。

- **先确定作用域**：P 使用 `[cache_format_namespace, *request_cache_namespace(extra_key, cache_salt)]`。有请求级作用域时，SGLang 生成一个 `sglang-cache-v1` JSON 分量，A 的 DSV `cache_namespace()` 则生成 `sglang:radix:v1` 和另一个 JSON 分量。两者哈希不同。GLM 由 SGLang 的 `_caller_namespace()` 传入已编码的作用域，读、写都只拼接一次模型命名空间。DSV 保持原编码。
- **再生成对象键**：沿用 `namespace_hasher()`、`gen_hashes()` 的 XXH3-128 链，以及 `build_key()` / `build_keys_batch()`。FULL 用 `PoolKind.KV`，联合 STATE 用 `PoolKind.MAMBA`。A 的 D 端调用默认未传 `layout_version`，GLM 必须传 P 实际公布的版本，包括显式覆盖值。当前单节点覆盖全部 PP 层，不加分 rank 后缀。16 字节输出及 P/D 键一致性放在测试中验证，不加旧扩展运行时探测。
- **不另设编码器**：A 的 `build_layout_fingerprint()` 已包含 Mamba 组和 draft tail 信息。沿用已验证的 128 位协议，不新增 draft 专用键后缀。布局描述中的一致性校验与对象键后缀是两件事。

以 A 的 P 端 `MooncakeStoreCacheEngine._build_pool_keys_batch()` 为准。D 在初始化时绑定 namespace、布局版本和附加对象类型，请求只传 scope。覆盖 `_prefetch()`、`_ensure_hasher()` 和 `_publish()` 的单条与合批路径。以同一批 token 在 A 的 P 和 D 生成相同键为通过条件，不要求与旧包键相等。

### 3. SGLang 选路与原生 Reader 接入

#### 3.1 SGLang 选择接口并初始化 A｜第 0 步 10–20 行，第 2 步 20–35 行

**开关放在导入之前。** 在 `environ.py` 增加默认关闭的 `SGLANG_FLEXKV_DECODE_L3_V2`。SGLang 的 `mem_cache/storage/flexkv/decode_l3.py` 保留旧入口，将 V2 的模型组装与调用集中在 SGLang 侧。调度循环、传输队列和 FlexKV 不根据包版本分支。以下是需要选路的调用点，具体业务逻辑已计在相应章节：

- **P 发布、bootstrap 注册**：`prefill.py`、`get_prefill_pd_capability()`、`common/conn.py::_verified_decode_l3_pd_layout()` 在导入旧布局类前分流。只改 D 工厂会使 P 发布或 bootstrap 注册失败，见 §二.1–2。
- **D 启动**：`scheduler.py::init_decode_l3_reader()` 在拉取或写入任一开启时准备身份；`init_batch_result_processor()` 不在 V2 提前创建 Writer。原 `SGLANG_FLEXKV_DECODE_L3_LAYOUT_PATH` 文件路径只供默认旧接口使用。首次收到可用 peer 后仍由 `bind_decode_l3_peer()` 挂接 Reader、Writer 及 Ring 元数据。
- **D 关闭**：V2 直接关闭 A 的引擎；只有旧路径使用 `_shared_store()` 和旧关闭协议，见 §二.5。

**工厂只组装 A 需要的输入。** 先复用 `_decode_binding()` 中的单 owner、capability 和固定布局限制，按 §二.2.1 绑定一次 FULL。后续两条路径分别启用，不因 Writer 缺少 Ring 而禁用已验证的 Reader。

- **Reader**：`decode_l3_reader.py:207` 已接收 `PageLayout`、namespace、Store 配置、`PullSettings`。直接用 A 的 `_load_store_config_and_settings()` 获取零 segment 配置。两条 SGLang 路径共用现有 `PullSettings` 参数取值，V2 将 `cuda_2d` 映射为 `ce`。薄适配器保留调度器需要的 `pd_capability`、`layout.resident_tree`、`layout.prove_resident()`、`settings` 和 `snapshot()`；不再向 A 传旧 `_ReaderLayout.keys()/scatter()` 回调。
- **Writer**：在 SGLang 核实 `StateType.DRAFT_SWA_RING` 和实际 Ring 视图，传入同一 FULL、STATE 分段、构键参数和当前槽数、页预算等必要设置。A 的 `_translate_pages_now()` 仍从静态 allocator 取 FULL 页号；KDA 和 draft 索引由 SGLang 提供。V2 不导入 `DecodeL3Store`、`WriteSettings`、`WriteCheckpoint`、`WriteStartupTimeout` 或 `WriteStartupRetained`。

#### 3.2 调度器接口如何映射到 A｜第 3、4、6 步，76–131 行

SGLang Reader 适配 61–106 行，FlexKV Reader 仅透传请求作用域和布局版本 15–25 行。下列名称转换只写在 SGLang，A 不增加同义方法或旧句柄类型。进程退出另列在 §二.5。

1. `submit` → `submit_prefetch(room, attempt_id, token_ids, start_page, max_end_page, …)`。每次提交使用新的 attempt ID，因为同一 room 可能重试。返回 `False` 时向上层返回 `None`，成功才返回二元句柄。按实际槽容量截断后计算 `suffix_tokens`，传入负载和已编码的 scope。
2. `should_wait` → `should_wait_for_prefetch()`；`ready_end` → `ready_end(..., wait_budget_s=0)`。跨调度轮次决定是否值得等，单次调用只查进度。
3. `commit` → 在分配流调用 `allocation_fence()`，把事件和 `pages.tolist()` 传给 `commit_h2d()`。`decode.py:2823–2827` 为 PD 序列化生成 `np.int32` 页号；A 的 `PageScatter.copy()` 只自动转换 Torch Tensor，`_copy_ce()` 直接计算 `entry.base + row × width`。必须在适配器将本次 H2D 的 CPU 页号切片转成 Python 整数列表，不改变 PD 数组，不增加 GPU 回读。提交布尔值和 `poll_h2d()` 的 `READY`、`PENDING`、`FAILED` 原样转发。
4. `release` → `finish(..., forward_stream)`；`cancel` 和 `drained` → 幂等调用 `cancel_and_poll_quiescent(..., gpu_only=True)`。已提交 H2D 的任务不能走仅取消预取的 `cancel_prefetch()`。超时隔离直接调用 A 的 `quarantine()`。

**释放异常与后台回收，计入第 6 步的 5–10 行。** `decode_l3_reader.py:1029–1044` 中，`forward_stream.wait_event()` 可能在 `job.retired = True` 前抛错；`decode.py:3636–3643` 的外层处理会记录异常并清空句柄。V2 适配器在 `finish()` 异常时先用原句柄调用上述取消接口，再向上抛出原异常。`gpu_only=True` 只证明目标 GPU 页能否回收，不代表 GET 已结束或 Host 槽可复用。

在 `decode.py::process_decode_queue()` 已有轮询处驱动 A 的 `poll_local_resources()`，即使没有新提交也要能清理已取消的尝试和迟到 GET。旧接口不依赖这个方法。沿用 A 的 `retired`、事件和槽回收机制，不建第二套回收队列。提交结果不明时保留原 `state.error` 路径：不发 PD 目标元数据，由 `_fail_l3_destination()` 和 `resolve_deferred_releases()` 排空，不能当作提交前拒绝。

**不修改 `decode_l3_cost_model.py`。** `evaluate_admission()` 按实际 FULL 页字节数估算能省多少 PD 时间，用历史命中率、采用率、GET、H2D 和负载估算净收益；`select_get_wave_pages()` 控制探测波次；正等待预算下 `compute_wait_budget_s()` 决定是否多等。固定要传的 KDA 和 draft 不能计入节省量。

**保留 A 的提交槽策略，不增加零等待参数。** `decode_l3_reader.py:849–873` 的 `_take_commit_slot()` 在本 rank 已达并发上限时直接拒绝。若只是 Pod 槽竞争，关闭成本模型时尝试一次，开启时在 1.5 ms 预算内重试，每次等待不超过 0.2 ms 或剩余预算。调度线程可能短暂等待。先在短回放中观察槽竞争与 TPOT，只有实测确认影响后再单独评估优化。

### 4. 写路径：让原 Writer 接受 GLM 的 checkpoint

构造与配置入口 40–70 行，计在第 2 步。以下分开标注初始化和每次写回所需的代码。

这里的 **checkpoint 是 D 在完整页边界上可供 P 恢复的推理状态快照**，不是模型权重。A 的 `DecodeL3Writer.__init__()` 排除混合状态模型，检查旧的 `enable_dp_attention` 和 `tp_size == dp_size`，还直接访问 `SGLANG_DSV41_DECODE_L3_*`。当前 SGLang 的 `arg_groups/parallel_hook.py` 已将 attention 分组数放在 `attn_dp_size`，`dp_size` 表示副本数。只删 `is_hybrid_ssm` 检查仍然无法启动。

**只分开布局来源，保持一次初始化。** `decode_l3_writer.py:219–282` 的 DSV 路径继续从 `decode_l3_prefill_peer` 选 FULL-only 或 FULL + SWA。其 `_draft_plan()` 要求 40 层 SWA 和 3 层 DSpark，不能用来推导 GLM 的 KDA + DFlash2。GLM 由 SGLang 用 `get_parallel()` 核实 PP1、attention CP1/TP1 和物理页映射，传入已绑定的 FULL、附加对象布局及类型、构键参数和必要配置。两条路径在 `TAIL_PACK_MAX_FULL × full.size + 附加对象大小` 处汇合，共用 `_allocate_staging()`、`_prewarm_kernels()` 和后台线程。保留通用页长和 `strip_thinking_cache` 限制，不伪造 DSV 环境变量，不新建 GLM Writer。

#### 4.1 谁确定快照边界｜第 7 步，35–60 行

FlexKV 接收外部边界和请求作用域 20–35 行，SGLang 适配请求资格和参数 15–25 行。原有快照计算 0 行。

**只扩展现有入口。** A 的 `decode_l3_writer.py:1017,1094` 只有 `checkpoint(req)`，自行推算完成页并用 DSV 规则编码请求作用域。建议扩展为 `checkpoint(req, *, end=None, state_rows=None, namespace=None)`。DSV 调用不变；GLM 由 SGLang 传入快照边界 `end`、按序源行号 `state_rows` 和已编码的请求作用域 `namespace`。后者不含模型命名空间，Writer 仍只拼接一次，见 §二.2.2。FlexKV 不解析旧 `WriteCheckpoint`、调度器批次或页表回调。

SGLang 的 `batch_result_processor.py::_describe_decode_l3_checkpoint()` 已在本轮结果仍持有源数据时确认以下三项。保留 `state` 字典和 `checkpoint_batch()` 在 SGLang 侧，后两项合成 `state_rows`：

- `end`：这份快照对应的有效前缀长度，不一定等于当前请求长度。
- `mamba_slot`：保存该边界 KDA 状态的物理槽位。
- `draft_ring_pages`：按逻辑先后排列、覆盖该边界 draft 窗口的物理页。`draft_ring_row` 标识请求在 ring 中的行，现有适配器向 Writer 传递的是已解析的页列表。

例如，请求已推进到 8,453 token，SGLang 确认的快照边界是 8,448（第 33 页末）。Writer 应采集截至 8,448 的新增 FULL 页、该位置的 KDA 状态和 `[6,400, 8,448)` 的 8 页 draft KV。不能把当前 KDA 状态当作 8,448 位置的历史状态。若无法证明源数据仍然有效，就跳过这次快照。

**SGLang 复用已有判断。** `batch_result_processor.py:1508–1654` 已处理撤回、终止、多模态、beam、投机接受长度、停止截断、前瞻覆盖、Mamba 双槽和 Ring 回绕。复用 `_WriterAdapter._checkpoint_args()` 中的请求槽、peer capability 检查和 `_caller_namespace()`，只补尚未覆盖的可编辑会话、LoRA 等限制及输入输出对象和 scope 未变的检查。V2 直接传上面的值，不创建旧 `WriteCheckpoint` 或 FULL 页号回调。

**FlexKV 保留上界，改用外部目标页。** `decode_l3_writer.py:1055–1064` 已取 `owned_kv_len()`、可见长度及 `len(prompt) + len(output) - 1` 的最小值（最新采样 token 还没有 KV）。外部 `end` 必须页对齐且不超过这个上界，否则跳过，不能截短后把同一份快照挂到更早的页。将 `end // PAGE` 作为 `_emit_range()` 的 `target_end`，沿用 `backfill_prompt=False`、`Prefix` 和未跨页快速返回。DSV 仍自行推导目标页。

#### 4.2 复用 SWA 的搬运逻辑：扩展寻址，不另写 kernel｜130–230 行

第 2 步 SGLang 生成 STATE 分段共 70–120 行；第 7 步 FlexKV 共享 gather 扩展 60–110 行。前者知道 KDA 如何分片、Ring 如何编号，后者只需要源视图、源行选择、跨度、目标偏移和复制宽度。

A 的 FULL 和 SWA 已共用 `PageLayout.gather()`。现有实现中，一个对象的所有成员使用同一个物理行号，每个成员从自己的 buffer 读取整行。GLM 的差异在于**从哪一行、哪一段读取**，而不在于如何复制字节。仅改 shape 不能表示以下两种情况：

- **多个行号**：同一份 STATE 的 KDA 使用一个 `mamba_slot`，draft K/V 使用按时间排列的多个物理页号。即使 ring 回绕，也要按 SGLang 给出的顺序读取，不能假设物理页连续。
- **行内分段**：D 的 KDA 完整行需要按 P 端 TP2 布局拆分。Temporal 按 head 切分，Conv 的 Q、K、V 各自切分，不能简单地把整行对半复制。

**SGLang 准备源视图，15–25 行。** 复用 `flexkv_hybrid_radix_cache.py:184` 的 `_mamba_state_groups()` 取 Conv、Temporal 的层号和张量，按类型和全局层号匹配 P 的组。复用 A 的 `draft_cache.py:112` 的 `_mha_page_rows()` 取得 K/V 物理页视图。每个 draft 层只有一套物理 K/V，却在快照内出现多个窗口序号，不能把窗口展开后按层号一对一配对。绑定一次物理视图，运行时用窗口序号选页。

**SGLang 调用已有切片函数，20–40 行。** `disaggregation/utils.py:1591–1623` 的 `setup_state_kv_args()` 已填好 `StateType.MAMBA` 的 `state_layer_ids`、`state_item_lens`、`state_dim_per_tensor`、`state_slice_outer_counts` 和 `state_conv_shard_groups`。按原注册项与实际源视图对应后直接取值，不假设按张量分组后的顺序和注册顺序相同。若 Conv 分组缺失，只接受可由当前 GLM 配置和形状共同验证的 Q/K/V 分组。调用 `disaggregation/utils.py:972` 的 `compute_mamba_state_slice_byte_blocks()`。写 L3 的方向是 D 完整槽到 P 两个 KDA 分片，即源 TP1、目标 TP2，分别指定目标 rank 0、1，不是 D 的 TP8。返回 `(源偏移, 分片内目标偏移, 字节数)`，切片算法本身 0 行。

**SGLang 将切片填入目标分段，35–55 行。** 从 P 描述取组起点，再加 `rank × rank_stride + 层在组内的序号 × 分片行宽 + 分片内偏移`。每组两个私有 rank 的数据都在下一组之前；复制组只保留一份。Draft 按窗口序号、K/V、层组织。检查源段不越过物理行，目标段没有空洞、重叠或越界，末端等于 P 的 `snapshot_bytes`。将分段和持有底层存储的张量引用交给 A。SGLang 不重算 P 的组跨度，FlexKV 不解析 SGLang 的池、拓扑和 PD 注册表。

**运行时只增加两个寻址量。** 初始化时将 `src_offset` 折入该段的源基址 `segment_base = base + src_offset`。保留原 `offset` 和 `width` 表示目标偏移和复制字节数。仅在多索引 gather 描述中增加：

- `row_index`：从本次快照的源索引向量中选哪一列。KDA 选 Mamba 槽，draft 按窗口顺序选对应页。
- `src_stride`：源 buffer 相邻物理行之间的字节跨度，与本次复制宽度分开。

`dsv41_decode_l3_kernels.py:28–38` 的 `_gather_rows` 原来按 `base + rows[page] × width` 取整行。多索引时改为 `segment_base + rows[page, row_index] × src_stride`，沿用原 tile 划分、目标偏移和字节复制。`PageLayout.gather()` 按索引矩阵的行数计对象，不能继续用 `rows.numel()`。用 Triton 编译期参数保留 FULL/SWA 的单行路径，不给 scatter 增加分支。

**复用 P 端的页表检查和短窗规则。** 入队前把 Host 上的有效 draft 页列表转成一维 `np.int64`，调用 A 的 `flexkv/kvtask.py:58` `validate_mamba_draft_gpu_blocks()`，检查数量 `min(end // PAGE, 8)`、非负和去重。另查 Ring 保留零页、各自池容量和 Mamba 槽有效性。按 `flexkv/transfer/worker.py:257` 的 `bind_draft_pages()` 约定，按时间顺序填 K/V 对，只对短窗末尾尚不存在的位置补零。该函数依赖 P 的 Host 目标槽和 `[槽, 窗口序号, GPU 页]` 映射，D 沿用其字节规则，不引入 TransferEngine。

**每份 STATE 只占一个有效位。** A 的单行路径由首个 tile 按最小容量写有效位，不能用一个 Mamba 槽号代表所有 draft 页都合法。多索引分支使用上述预校验结果并保留各段越界保护，不从 GPU 同步读回索引。必需页缺失或越界时拒绝该快照，不当作短窗补零。

**预热与参考实现计入共享 gather 预算。** `decode_l3_writer.py:411–418` 的 `_prewarm_kernels()` 对联合 STATE 使用与运行时相同的 `[1, 9]` GPU 索引和一个有效位；FULL/SWA 保持一维索引。`dsv41_decode_l3_common.py:187–223` 的 CPU gather 与 `PageLayout.reference()` 都要按每段对应的行号和切片组装字节，覆盖短窗补零，不能继续对每个 buffer 取同一整行。

#### 4.3 批处理、缓冲区和源数据保护｜第 7 步，35–65 行

FlexKV 接入联合快照行号及有效性判断 20–35 行，SGLang 调整批次提交时机 15–30 行。槽分配、拆批、事件保护和 D2H 不改。

**复用原来的尾对象字段。** `decode_l3_writer.py:847–855` 的 `_translate_pages_now()` 继续翻译 FULL 页号。DSV 仍由最后一页取 SWA 行号并检查 `swa_evicted_seqlen`；GLM 使用本轮已验证的 `[mamba_slot, draft_page_0, …, draft_page_7]`，不套用 SWA 淘汰字段。将 Host 索引转成 Writer 所在 GPU 上的 `[1, 9]` `torch.int64` 张量，存入 `_StagedCapture.tail`，短窗无效列仅用于掩码补零。沿用采集流对当前流的等待和 `item.tail.record_stream(capture_stream)` 保护索引存储。单条直接用 `tail`，多条沿用 `torch.cat(..., dim=0)` 得到 `[N, 9]`。仍是 N 份尾对象，不是 9N 份，不增加队列。

**沿用 A 的 `pages_per_step` 策略，0 行。** `decode_l3_writer.py:885–899` 只对可推迟的 FULL 采集执行每轮页预算，结束请求和要采集尾对象的请求豁免。GLM 联合 STATE 与 SWA 一样可能在下一轮被覆盖，沿用同一豁免，不加 GLM 专用限流分支。因此 `pages_per_step` 不是每轮总采集量的硬上限；槽容量、有效位和背压检查仍然生效。若多请求同时跨页实测影响 TPOT，再单独评估限流。

**精确边界由 A 保证。** `_emit_range()` 已有 `end == target_end`。若目标是第 34 页，前一批只采到第 33 页，且后续因无槽无法继续，就只写已采集的 FULL。不能把第 34 页的快照挂到第 33 页，也不把旧槽号留到下轮。

**提前提交采集，不提前等待 PUT。** A 可以将剩余采集推迟到 `finish_step()`。SGLang 在 `checkpoint_batch()` 返回后就会处理已结束的请求，此时 Mamba 槽和 draft 页可能被回收，晚于此时才读源数据会得到错误快照。

**最小改法是移动批次结束点。** `batch_result_processor.py:999–1083` 已在更新结果后、处理结束请求前调用批量入口。V2 适配器声明 `supports_checkpoint_batch=True`，保留调度器已有的 `begin_step()`，在 `checkpoint_batch()` 内逐个调用扩展后的 `checkpoint()`，正常返回前调用 A 的 `finish_step()`。原方法已检查 `_step_active`，调度器外层再调一次不会重复提交，也不必重置本轮预算。单条入口遵循相同源保护约束。异常时清理未提交项，不把半批留到释放请求后再执行。

沿用 `_execute_capture_chunk()` 对当前流和 forward 流的依赖，以及两条流对 gather 完成事件的等待。这样不会在 CPU 同步整张卡。若提交异常且无法证明源已不再被读取，必须阻止源复用，不能吞掉 `_CaptureDrainError`。GPU 暂存槽等 D2H 完成，Host 槽等实际 PUT 完成才能复用。

**容量和拆批直接复用。** `decode_l3_writer.py:910–916` 已按 FULL 和尾对象的实际字节数及有效位数量决定是否提交上一批。按当前 FULL 约 1.46 MiB、联合 STATE 约 112.78 MiB 估算，`17 × FULL + STATE` 约 137.6 MiB/槽，16 个 Host 槽约 2.15 GiB/owner，不含 Reader 和 GPU 暂存。一个槽放不下两份 STATE，原逻辑会拆批；不为每页 FULL 预留一份 STATE。需要压测多个请求同时跨页时的分批次数和峰值。

**L3 快照在页边界最多取 8 页 draft；PD 发送的是当前请求末尾的窗口，未对齐时可能跨 9 页。** 后者仍由 SGLang 处理。

#### 4.4 沿用 A 的批量发布｜第 7 步，10–20 行

**区分写入和可恢复。** 写入的对象必须是该前缀的正确字节，但不要求写入时 L3 已持有所有历史页。即使写前探测全部命中，P 读取前仍可能发生驱逐。能否恢复必须由读端确认，A 已经这样做。

1. **不探测历史 prompt。** 设置 `backfill_prompt=False`。`_seed_prompt_prefix()` 从完整 prompt 页数开始，`_ensure_hasher()` 在后台把这些 token 纳入链式哈希。跨 prompt 尾部的首个新整页仍由 D 写。无需查两遍历史键，也不让 D 回填 prompt。
2. **只改构键调用，10–20 行。** A 的 `flexkv/external/mooncake_store_keys.py:78` 已支持 `kind` 和 `layout_version`，但 `decode_l3_writer.py:1538–1573` 的 `_publish()` 写死了 `PoolKind.SWA`，也未传布局版本。单条与合批路径都给 FULL 和尾对象传入 P 的 `layout_version`。FULL 仍用 `PoolKind.KV`，尾对象由 DSV 默认的 `PoolKind.SWA` 参数化为 GLM 的 `PoolKind.MAMBA`。哈希和构键函数不变。
3. **发布条件不改。** `_publish()` 先合并 FULL，再按每条回执检查 `acked_full` 与 `prefix.broken`，通过后才 PUT 附加对象。若同一回执内第 33 页失败、第 34 页成功，允许第 34 页 FULL 留在 Store，但不发布该回执的 STATE。不增设逐页发送队列、第二个确认游标或额外去重。

**例：第 2 页 prompt 暂缺，第 3、4 页和第 4 页快照已到。** A 的 `planner._query()` 在第 2 页截断，只在第 1 页以内找快照。等第 2 页补齐，下一次查询才可能恢复至第 4 页。D 的 `_prefetch()` 也只推进当前起点后的连续命中；如果 D 已持锁驻留前两页，直接取第 3、4 页反而有效。代价是 Store 可能暂存不可用的后页，不是错误命中。见 §四.1 的缺页对照。

### 5. 运行保障：沿用 A 的资源生命周期｜第 6 步，SGLang 5–10 行，FlexKV 0 行

**不恢复旧包的共享 Store 封装。** 标准脚本默认直连 master，按角色生成 Store JSON，D 使用零 segment。Reader 和 Writer 用相同的本地 GPU、网卡和 Store 配置。A 的 `mooncake_store_utils.py:901–936` 已按进程、Store 类、master 和集群查找原生实例，再核对 metadata、协议、设备、主机和 segment 大小。配置匹配时可复用底层实例，不要求两个 Python 客户端相同，也不绕过 A 的配置冲突检查。

**区分进程关闭和单请求排空。** `scheduler.py:2109` 退出时调用 `close_decode_l3()`，旧路径判断 `True` 或 `closed_drained` 是为了决定能否释放外部共享 Store。V2 没有这个共享对象，SGLang 分别调用原生 Reader、Writer 的 `close()`，即使一个报错也要尝试关闭另一个。A 的 Reader 可由 `_close_after_drain()` 延后注销，Writer 在 `_finish_close()` 排空流后注销。沿用原生资源持有规则，不把 `None` 当排空证明，不新增关闭标志或重新绑定。单请求仍按 §二.3.2 等待本地 DMA 排空和必要的远端 ACK，不能靠 `close()` 释放页。

**不移植的部分及代价：**

- **Store 与 PUT。** 继续用 A 的零 segment 客户端、`batch_get_with_errors()`、`batch_put()`、重试与熔断。`_write()` 等 D2H 事件后进入同步 PUT，`_publish()` 返回时才释放槽。SDK 卡住会占住写线程和槽；GLM 关闭阻塞式背压，槽耗尽就跳过本次采集。不会为了超时提前归还槽，也不另做 PUT 任务池或承诺旧包的独立超时恢复能力。
- **内存和首次绑定。** 保留 A 的 pinned Host 槽和一次性注册。标准脚本偏好而非强制大页，允许走 pinned；强制大页不在本方案内，遇到明确强制要求应报不支持。首次绑定可能等待注册和预热，在正式回放前覆盖各 D owner，单独记录冷启动耗时。稳态调度线程不等待远端 I/O，但提交 H2D 时可能短暂等待 Pod 槽，见 §二.3.2。不另加异步初始化状态机。
- **观测。** 用 A 的 `snapshot()` 看预取、采用、拒绝、FULL 和附加对象确认数，用 SGLang 看 PD 实发字节和 P 回载。A 的布尔回执包括“已存在”，不能当成新增写入。验收使用独占前缀和写前、写后实际键检查，不为复刻旧包指标而改 Store 或将未知值记作成功。

## 三、工作量和代码边界

以 FlexKV `34aa4715` 和 SGLang `30c0218c83` 为基线，估算新增或实质改写的生产代码，替换一行计一次，不含空行搬移、测试和文档。各项互斥，按职责归入一项而不是按整个文件计数。**这是评审预算，不是已完成的 diff，也不是从零编写的行数。**

1. **A 原生读写核心，FlexKV 165–295 行。**
   - `decode_l3_reader.py` 15–25 行：只透传 scope 和布局版本。预取、成本模型、提交槽等待、散写、取消和回收均沿用 A。
   - `dsv41_decode_l3_common.py`、`dsv41_decode_l3_kernels.py` 60–110 行：可选多索引、源跨度、有效位、参考路径与预热。模型分段计划在 SGLang。
   - `decode_l3_writer.py` 90–160 行：绑定和参数入口 40–70 行；外部边界和作用域 20–35 行；联合快照行号及有效性判断 20–35 行；对象类型与布局版本 10–20 行。沿用 A 的目标末页判断、容量和拆批、两阶段回执、后台线程及缓冲池。
2. **P 注册结果，FlexKV 45–75 行。** `draft_cache.py`、`connector.py` 留存两份摘要并随 PP 汇总 10–20 行，保留必要格式 15–25 行，提供实际有序组和字节位置 20–30 行。复用 `weights_digest()`、`group_region()`、`build_layout_fingerprint()` 及命名空间公式。
3. **SGLang 启动与绑定 195–335 行。**
   - 第 0 步 40–70 行：开关与启动分流 10–20 行，组合身份 15–25 行，P 打包和发布 15–25 行。涉及 `environ.py`、`scheduler.py`、`disaggregation/prefill.py` 和 `mem_cache/storage/flexkv/decode_l3.py`。
   - 第 2 步 155–265 行：`disaggregation/common/conn.py` 与 SGLang 对接层识别描述 15–25 行、FULL 配对及核对 45–75 行、STATE 源视图与分段 70–120 行、调用原生构造入口 20–35 行、后续 peer 校验 5–10 行。
4. **SGLang 请求与退出 96–171 行。** Reader 句柄、配置、页号转换、事件映射及异常回收 61–106 行，Writer 批次及资格适配 30–55 行，原生关闭分流 5–10 行。保留现有调度、驻留证明和快照提取。

逐项合计 **501–876 行**（约 **500–880 行**），其中 FlexKV **210–370 行**、SGLang **291–506 行**。测试另计，见 §四.3。

**预算说明。** 本轮仅在 SGLang 侧预留 11–21 行：后续 peer 校验 5–10 行、目标页号转换 1 行、释放异常与持续回收 5–10 行。第 7 步仍为 **140–255 行**：GPU 索引、预热及参考实现已含在原预算内。沿用 A 的 Pod 提交槽等待、每轮页预算、容量管理、拆批、事件和后台发布策略，实测出现性能问题再单独评估。

**代码评审边界**：FlexKV 的 diff 从 `34aa4715` 算起。只保留 A 的一套 Reader/Writer，不改包级默认导出，不引入通用模型插件注册系统，不给 STATE 增加 D 端 scatter，不改原 DSV 的组装规则、DSpark/SWA 语义、AMD 默认参数或文件名。若实施时需要改 Router、P 的恢复算法或 FULL kernel，应先给出原路径不能覆盖的反例再扩大范围。

## 四、已验证的依据与尚待验收的部分

### 1. 已完成的 CPU 对照

**FULL scatter 地址运算：已复现，尚未实施 V2 修复。** P、D 标准解释器均为 NumPy 2.3.5。两端用模拟基址 `1 << 46` 和行宽 `131072` 验证，`np.int32` 页号即使为 1，参与基址加法也会触发 `OverflowError`。在 P 上提取 A 的原始 `_copy_ce()`，用模拟 memcpy 检查页号 `[1, 2, 5]`：直接传 `np.int32` 数组报错，传 `pages.tolist()` 后，连续两页和独立一页的起始地址均正确。这验证了适配器的类型转换，不是实际 CUDA H2D 验收。

**发布与缺页：直接验证 A。** 在 P 节点从 `34aa4715` 提取 `_query()` 和 `_publish()`，模拟 Store 元数据、PUT 回执及内存槽。没有启动服务或访问真实 Store。

- 4 页 FULL 和 4 个 STATE 的全部 **256 种**存在组合，`_query()` 返回的页数都等于连续 FULL 范围内最后一个有效快照位置，无快照时为 0。
- 257 页、每 256 页一批的 **6 种**情况，覆盖开头、中间、批次交界缺页及全命中。缺页时不越过空洞，补齐后重查可恢复到第 257 页。
- A Writer 单条回执含 4 页 FULL，全部 **16 种**确认组合中，只有 4 页全确认时才发附加对象。验证的是 A 原生 SWA 的回执分支，不能代替 GLM 合批、跨回执和 GPU 生命周期测试。

**布局与键：验证复用可行性。** 此前使用 `ceeda85e` 下 `tests/test_glm53_decode_l3_layout_cpu.py` 的 `p_fixture`、`d_fixture`，在内存中调用 A 的原生能力和 V1 参考实现。以下是缩小维度的合成输入。V2 的最终基准是 A 实际注册与回载的数据，不依赖安装旧包。

- **FULL 顺序的反例**：PP4、4 token/页、非连续层号并含跳过 Index-K 的层。直接按 D 分组拼接，页宽同为 320 B，但 3 页的 960 B 中有 **816 B 不同**。仅重排 buffer 引用后，各成员偏移和宽度一致；物理页 `[1,2,3]` 的 6 种排列，原生 gather 与 `PageScatter` 的 CPU 路径均正确。改为 256 token/页后，6 种排列的 FULL 仍与 V1 逐字节一致。
- **联合 STATE**：先对照 96 组 KDA 切片公式。再以 256 token/页、2,048 token 窗口、4 个 Mamba 槽、1/2/7/8/33 页边界和回绕页序 `(8,9,10,11,1,2,3,4)`，用 SGLang 分片函数组装快照。20 组与 V1 `gather_state()` 逐字节一致，覆盖短窗补零和回绕。此处使用了 V1 已解析的目标偏移和 rank 跨度，**没有独立验证新导出器或 GPU kernel**。
- **键**：SGLang `request_cache_namespace()` 加 P 端模型命名空间，调用 A 的哈希和 `build_keys_batch()`。无作用域、空 `extra_key`、普通 `extra_key`、仅 salt、含分隔符及 NUL 五组，各 4 页、KV/MAMBA 两类，**40/40 与对照一致**。改用 DSV 默认 scope 编码，4 个带作用域的用例都不一致；省略布局版本也不一致。需要改的是调用参数。

### 2. 已跑通的 V1 真实请求，不是 V2 验收结果

以第一阶段已验证的 8,473-token 请求为例，说明两种复用各自节省了什么：

- **P 复用 D 的计算结果**：P 从设备命中 8,192 token，再从 L3 恢复 D 新写的 256 token，从 8,448 位置继续计算。贪心续写 12 个 token 与原序列一致。
- **D 分担 PD 传输**：D 从 L3 采用 33 页，即 8,448 token。剩余 25 token 是主模型的逻辑尾部，并非 PD 的全部载荷。
- **仍需传输的内容**：P 还需发送最终 KDA 状态、完整对齐的 draft 窗口和必要索引。本例 KDA 约 72.78 MiB，draft 跨 9 页、约 45 MiB。独立同长度冷热对照中，PD 实发量从 170.59 MiB 降至 119.36 MiB，减少约 30%。

8,192 是 **P** 的设备命中量，不能据此推断 **D** 已驻留 32 页。历史短回放为 1,200 秒、并发 32、2,435/2,435 完成，含 65 条数据的临时兼容处理。记录在 P 的 `/cfs/leolingli/glm53/121601/phase1-1217`。回放和单请求样本都不是 V2 的收益承诺。

### 3. 实施顺序与通过条件

测试另计约 **350–650 行**。复用 A 的 `tests/test_dsv41_decode_l3_rw.py`、`test_sglang_draft_cache.py`、SGLang 的调度与 PD 用例，以及已有启动和回放脚本。以下只计 GLM 特有的输入、断言和集成用例，不重复实现已有测试框架。

**先验选路，计入第 1 项。** 在 SGLang 用隔离导入或桩验证：未设置与显式 `0` 只调用旧入口，不导入 V2 依赖；`1` 下只安装 A 新包，覆盖 P 发布、bootstrap 注册、D 启动与首次绑定、请求和退出，禁止导入旧包专属符号。分别验证只读、只写、双开及双关。旧分支不需要改代码或参与 V2 正确性对照。

1. **选路、协议与布局，80–150 行。** 从 A 的 P 注册独立生成基准字节和键。验证 16 字节哈希输出、同权重不同路径及拓扑、主模型或仅 draft 的摘要改变、末 stage 身份缺失、各 rank 发布不一致、影响缓存内容的配置变化、scope 和布局版本。覆盖非连续层号、跳过 Index-K、同页宽不同组序、缺层号、重复或多余目标、PD 地址或长度不符及末 stage 复制组。分别验证驻留页和 H2D 目标页的重复、零页和越界。验证 Reader 和 Writer 共用一次 FULL 绑定，STATE 源不可用时仍可单独读 FULL。
   - 首次成功绑定后切换 peer：相同 capability 但缺身份或布局、布局摘要不同，均不得触发该请求的 GET 或写回，且不替换原实例。权重明确冲突应中止。切回兼容 peer 后可复用原绑定；仅写模式和拉取被成本模型拒绝时仍可写回。
2. **隔离验证 D 拉取，60–110 行。** 关闭 D 写，记录同一 room 的驻留页、GET 页、采用页、P 实发字节与输出。覆盖首洞、短读、命中缩水、无 Pod 槽、取消及迟到 GET。对比成本模型关/开，触发拒绝、部分采用；另用正预算验证跨调度轮次等待。
   - 从真实 `np.int32` PD 页表切片进入适配器，验证原数组不变，连续和离散目标页均在 NVIDIA 的 `ce_memcpy2d` 路径逐字节写对主 KV 与 Index-K。仅检查 GET 命中或提交成功不算通过。
   - 注入 `finish()` 在标记 `retired` 前失败，并让 GET 迟到。验证取消时不提前复用 Host 槽，GET 返回后无新请求也能回收，活动尝试与槽数恢复到基线。另测提交结果不明时不发布 PD 目标且等排空后才回收。
3. **共享 gather，90–160 行。** 对照 DSV 原 FULL/SWA 和 A 的 P 端 GLM FULL/STATE，覆盖 TP2 分片、Ring 回绕、短窗末尾补零、必需页缺失、重复、零页及越界。验证预热与实际 GPU 索引形状一致，GPU 结果与 CPU gather、`reference()` 及 P 注册基准一致。用小尺寸混批验证 `[N, 9]` 只生成 N 个有效位；用实际大小验证两份 STATE 自动拆批。检查单行路径性能及 GLM 的峰值。
4. **隔离验证 D 写、P 复用，90–170 行。** 关闭 D 拉取，选只在生成阶段产生的新整页，确认两类键从未命中变为命中。下次请求排除 P 本地已有该页，核实 storage 回载、实际少算长度和贪心续写。覆盖 8 页快照与 9 页 PD 窗口、低 `pages_per_step` 下尾对象沿用原生豁免、槽耗尽时不误挂快照、prompt 缺页后补齐、同一链多条回执部分失败、PUT 卡住时槽不复用，以及 `checkpoint_batch()` 返回后立即复用源槽。
5. **联合回归，30–60 行。** 只安装从 A 开发分支构建的 FlexKV 包。GLM 用标准 NVIDIA 配置做双开定向验证和短回放，以同一包、同配置关闭 Decode L3 拉取和写入为对照，检查输出、吞吐、TTFT、TPOT、资源峰值和退出排空。短回放默认只生成 1 token，不能代替跨页测试。DSV 跑 A 的原有回归，共享 kernel 需在 AMD 实机确认。

**完成标准**：D 写出的页和快照能被 A 的 P 正确恢复；D 能只拉连续 FULL，P 补尾且输出正确；成本模型有可观测的采用和拒绝。两种模型共用 A 的读写流程和搬运实现，保留原文件名和 DSV 默认行为。D 端不新增 STATE 读回路径。以上是实施后的验收条件，不是已通过的 V2 测试。

## 五、V2 实现与实机验收（2026-12-17 至 18 日）

**结论：两条链路均已在标准 GLM-5.3 Flash + DFlash2 PD 环境独立跑通。** 只读时 D 从 L3 采用 33 页，单请求 PD 实发减少约 30%；只写时 D 发布一个新页及其联合快照，下一次 P 从 storage 恢复 256 token。双开短测 1,897/1,897、4 小时长测 26,956/26,956 请求成功。请求成功不等于后台缓存写入全部成功，也不代表逐 token 确定性，具体限制见 §五.4。

### 1. 落地范围和代码量

两个仓库都在新分支 `feat/glm53_dflash2_l3_v2`。下面按 `git diff --numstat` 统计，相对各自基线，含改写、移动、注释和空行，不含本文。

- **FlexKV `34aa4715` → `de62976c`，生产 +399/−110，测试 +226。** P 从已有 PP 注册结果导出实际顺序、字节位置、格式和权重摘要。Reader 只补作用域和布局版本。Writer 能接收已绑定布局、精确的 token 边界、物理行号和命名空间；沿用原生 FULL 与尾对象的采集、拆批、CUDA 事件、后台 PUT 和回执。GLM 的尾对象使用 `PoolKind.MAMBA`，关闭 prompt 回填。`PageLayout.from_segments()` 和共享 gather 增加多行索引、源跨度和切片，支持一个 KDA 槽及最多八页 draft，短窗补零。FULL/SWA 保留单行路径，未复制一套 GLM Reader、Writer 或 Store。
- **SGLang `30c0218c83` → `90a34c4fd1`，生产 +579/−43，测试 +454。** V2 开关在导入前选路。沿用 `/route`，以主模型、draft 摘要和生效配置识别权重。D 首次绑定时复用层号配对和 Mamba 分片函数，核对 PD 注册并按 P 顺序排列 FULL，生成联合 STATE 的源切片。后续按请求核对 peer 证明。调度器继续决定驻留范围、承诺前缀及快照时机，适配原生请求句柄、流事件、取消与排空；请求源槽复用前调用 `finish_step()`。
- **实机暴露的必要修正。** CFS 上打开权重文件前的路径时间戳可能滞后，两端曾报 `Weight shard changed during fingerprinting`。改为对同一已打开文件 `fstat` 和采样，核对读取前后签名以及路径身份，仍拒绝中途修改或替换；未改摘要算法。NumPy 2 的 `int32` 页号在 CE 地址运算中会溢出，SGLang 在提交处转为 Python 整数列表，PD 原数组不变。

合计生产 **+978/−153**、测试 **+680**。实际 diff 超过评审估算，主要增量在物理视图与分片校验、请求生命周期适配及 CFS 实机修正。未改 Router、PD 数据协议、P 的恢复算法、成本公式、Pod 槽等待、FULL scatter 或 DSV 文件名。FlexKV 不承担旧 GLM 包兼容。

### 2. 两项能力如何确认

**D 写入，P 复用。** 只开写入，使用独立 `cache_salt`。首个 8,447-token 请求让 P 只生成 1 个 token，先核对原有前缀，再直接查询第 33 页的 FULL 和同边界 MAMBA 键，结果 `[0, 0]`。相同输入在 D 生成 47 个 token，跨过 8,448；等待后台发布后键变为 `[1, 1]`，Writer 的 `full_pages`、`state_pages` 各增加 1。下一次输入为原前缀加前 26 个输出，长度 8,473。P 命中 `device=8192, host=0, storage=256`，同一请求有成功 H2D 记录，续写与原序列对应位置 12/12 一致。没有把 Writer 的“已存在”回执当成新写入。双开下普通作用域和带 salt 的定向样本也通过。

**D 拉取，P 少传。** 只开拉取，清除 D radix，P 先发布同一输入的 33 页。读路径预热后，D 驻留为 0，从 L3 采用 33 × 256 = 8,448 token，`adopted_bytes=50,645,760`。P 的 8 个 sender 合计实发从 **178,873,496 B 降至 125,161,112 B**，减少 53,712,384 B；冷热输出 12/12 一致。双开另一次独立测量得到相同字节数。L3 采用字节与 PD 节省字节是两个计数器，不能互换。

本例只省略已承诺的 FULL 前缀。**25 token 是主 KV 逻辑尾部，不是 PD 全部载荷。** 同一 room 的日志仍有 `mamba=1, dsa=1, dsa_tail=6, draft_swa_ring=9`。2,048-token 窗口在非整页结尾跨 9 个物理页；D 写到 L3 的快照则在整页边界，只需 8 页。没有用历史 STATE 替代当前请求的最终状态。

**成本模型。** 两页候选触发 `skip_cost_min_pages +1`，未发 GET；33 页样本有探测、等待判断和实际采用。长测有 124 次低收益拒绝、150 次提交页数不足和 48 次 Pod 压力拒绝。`skip_host_slots` 增加 12,841，说明 Host 槽竞争会使部分尝试回退，不能把每个候选都算作收益。未改 A 的打分或限流算法。

### 3. 回归、短测与 4 小时长测

- P 上联合回归 **358 passed**，包括 A 的 DSV 回归、PP 注册与联合对象字节对照、CPU/NVIDIA gather、Ring 回绕、短窗、无效源、拆批、作用域、绑定、提交异常和迟到 GET 回收。单独用 NVIDIA `ce_memcpy2d` 验证实际 FULL 页宽 1,534,720 B，物理页 `[2,3,7,5]` 共 6,138,880 B 逐字节一致。旧包 `ceeda85e` 下开关未设与显式 `0` 各 **76 passed**，为同一组用例。双关、只写、只读、双开分别实际启动 D，覆盖 8 个 owner；最终恢复双开，P、D、Router 健康检查及 Router 单请求通过。
- 两轮均走标准 native 回放，`MAX_INFLIGHT=32`、`PACING=max`、`PREFILL_ONLY=1`、每条输出 1 token。短测发压窗口 1,200 秒，**1,897/1,897**，1.557 QPS，缓存命中率 75.21%，可观测 TTFT 1,173 条，p50/p95 为 18.47/36.35 秒。D 预取 242,935 页，采用 241,118 页（370,048,616,960 B）。
- 正式长测北京时间 12 月 17 日 23:54:30 至 18 日 03:54:31，`dispatch_end - work_start = 14,400.19 s`，`stop_reason=duration`，末请求于 03:54:37 完成。摘要的 `duration_s=14,397.03` 从窗口开始计至最后一次发出请求。**26,956/26,956**，HTTP 200、每条 1 token、错误及任务异常为 0。1.870 QPS，缓存命中率 81.63%，可观测 TTFT 16,513 条，p50/p95 为 16.30/27.49 秒。D 发起 13,943 次预取，预取 3,591,978 页，采用 **3,566,174 页（5,473,078,561,280 B）**。这是 Reader 采用量，不是对照测得的网络节省量。
- 两轮结束时 D 的活动尝试、活动 H2D、卡住的槽、隔离、Store/H2D 错误和超时、熔断均为 0。单 token 回放不产生可用 TPOT 样本，也没有跨页写回压力；写回能力由 §五.2 的多 token 实验验证。两轮缓存热度不同，未做相同流量双关的 4 小时吞吐对照，不据此宣称性能提升。

**输入与失败记录。** 保留原始录制、标准脚本和服务校验。只在 P 的临时副本中兼容历史工具定义：短测 65 条（缺失参数、旧版 tuple `items`）；长测另有 7 条工具正则改为 Python 可接受的 Unicode 字符类、6 条省略 `logprobs:null` 使用默认值。完整输入仍为 20,407 条，长测按标准设置循环。前两次长测分别在 2 个 schema 400、1 个 Router 反序列化 400 后主动排空，保存在 `schema400/`、`null400/`，未拼入正式结果。正式长测上述 13 条均返回 200。

### 4. 限制、异常和未覆盖项

- **P 后台写入受容量限制。** 本次复用 Mooncake 的 200 GiB RDMA segment，驱逐高水位 0.95。短测、长测 P 端 H2REMOTE 成功操作分别为 3,123、42,916；失败 40、650 次，均为单个 118,259,712 B 的 STATE，SDK 同窗口报告等量 `BatchPut failed ... insufficient space`。另有 `shed_mooncake_put_ops` 增量 1、39。它们是 P 原生异步缓存发布的失败或退避，不是 D Reader 错误，也不算成功写入；后续缺少快照时可能少命中。没有为消除告警而改 Store、绕过回执或更改正式回放配置。若要求降低丢写，应先验证扩容或降低高水位的效果。
- **贪心并非逐次确定。** 一份合成输入曾在 D 没采用 L3 页时发生续写差异。长测后以该固定输入、温度 0、每个 owner 独立 salt、每次清 D radix 复查：双开冷请求 6/8、采用 33 页的热请求 5/8 与原 12-token 参考一致；D 双关冷请求 4/8、热请求 7/8 一致。两组各有 5/16 在第 4 个 token 从 `200` 分叉为 `225`。双关也能复现，不能把它归为 D 拉取独有问题；未确认底层数值原因，也不据此保证任意输入逐 token 一致。原始对照在 `post_long_compare.json`、`off_compare.json`。
- **首个 GET 不一定来得及。** 初始等待预算 0、槽 384 MiB 的空载诊断中有 GET 成功但提交时尚未就绪。正式配置也观察到只读模式三个 owner 首次大 GET 未及时采用，均正确回退完整 PD，预热后才测到节省。等待预算是上限，不是固定延迟。未承诺零等待、零回退或绝不丢缓存。
- **范围外未验证。** 未跑 AMD 真机或其他拓扑，未单独做长期多 token 写入压测、强制大页、故障下的进程级退出或成本模型关闭的实机性能 A/B。没有引入旧版 GLM 的独立超时线程池或 D 端 STATE 读取。当前 GLM 配置所需的两条路径均已实现。

### 5. 启动与复核

从 P 节点操作。生产入口是 `/cfs/leolingli/glm53/121401/start_91x_real_pd.sh`，不减配。P 用 PP4/TP2/CP2，分层 `12,11,11,11`；D 用 PP1/TP8/EP8、Attention DP8、radix，页长 256、DFlash2 窗口 2,048。两端和独立 bootstrap 都要指向本次两个分支，D 的环境变量须在远端生效。

```bash
export CACHE_MODE=flexkv
export SGLANG_FLEXKV_DECODE_L3_V2=1
export DECODE_L3_WRITE=1 DECODE_L3_PULL=1 DECODE_L3_PD_STATS=1
export SGLANG_FLEXKV_DECODE_L3_PULL_COST_MODEL=1
export SGLANG_FLEXKV_DECODE_L3_PULL_WAIT_BUDGET_MS=20
export SGLANG_FLEXKV_DECODE_L3_PULL_SLOT_MIB=1410
```

标准脚本将 `DECODE_L3_WRITE/PULL` 转成 D 上的 `SGLANG_FLEXKV_DECODE_L3_WRITE/PULL`。无需指定布局文件或权重 ID。不设 `V2` 或设置为 `0` 时需使用旧 FlexKV 包，不能仅切换变量混用两个包。

本次 P 的复现实验目录为 `/cfs/leolingli/glm53/121601/v2-1217`，`env.sh` 指定两个独立工作树、库路径和上述配置，`launch.sh` 在 P 上控制两端。下列为**从停服状态**启动的顺序，已有服务时不要重复执行。若无 Store，先依次 `bash launch.sh master`、`bash launch.sh client` 并确认就绪。

```bash
cd /cfs/leolingli/glm53/121601/v2-1217
bash launch.sh prefill decode
python3 ready.py
bash launch.sh router
python3 ready.py router
cd run
bash verify.sh warm
```

P `10.101.2.106:18501`、bootstrap `18999`，D `10.101.0.101:18502`、Router `18500`。`run/` 内用 `python3 stats.py` 复核两轮快照差值。短测结果 `short/results/replay_20261217_221142_412134`，长测 `long/results/replay_20261217_235338_468569`。正式 D 日志归档为 `decode.bench.log`，另见 `prefill.log`、`router.log`、`verify.out`、`scope.out`、`payload.out`、`isolated_{off,write,pull}.log`、`isolated_pull_cold.log` 和 `combined.log`。这些是 P 上的实验记录，不是运行时依赖。
