# 在 master_nvidia 上接入 GLM-5.3 Flash

内部 SGLang 的对照版本为 `taco/sglang-internal@1412b7349`（`glm5.3_flash_pro5000_dev`）。
FlexKV 的基线为 `taco/master_nvidia@a39207b`，包含本地 PP reset 修复 `d01accc`。
GLM 的适配参考了 `peaceforeverCN/FlexKV@a3550fd`，保留内部 128 位块哈希、权重标识、L3 和 HA 实现。
升级时应同步更新所有阶段的连接器、服务端和传输进程。不要混用不同版本的 IPC 消息或复用不同格式的缓存。

## 单机接入

- 普通 PP 模式继续使用各阶段独立的 Full KV 和 KDA 槽号。混合模型逐层恢复时，SGLang 同时为注意力池和状态池注册完成计数器。
- PP 草稿模式需要完整 PP 组、启用集合通信、配置阶段映射通道（`server_recv_port`）。仅最后一个阶段注册草稿池。使用嵌入式服务，外部服务暂不支持混合布局协商。
- PP4 的 TP2 或 CP2 草稿窗口使用 `FLEXKV_KV_SHARED_ACROSS_RANKS_MODE=sharded`。CP2 要求本地 TP 为 1，Full KV 和 Index-K 在各卡上有相同副本。KDA 仍按卡保存。
- DFlash2 需要单个可复制的 K/V 池、相同的页大小和最多 2048 个 token 的窗口。默认自动识别。显式设置 `FLEXKV_MAMBA_DRAFT_TAIL=1` 会强制检查联合布局，仅用于符合条件的草稿任务。请求环使用独立的物理页号。
- 逐层恢复会先复制草稿页，再启动 Full KV 和 KDA 的逐层传输。普通目标已全部命中、仅缺草稿时，只从 CPU L2 恢复精确匹配的检查点，不增加目标命中数。

## NVIDIA 上的验收

先在 Linux CUDA 机器的干净检出中运行仓库验证。

```bash
python scripts/ci/verify.py --base a39207b --tier 0 --tier 1 --tier 2 --strict-tier2 \
  --evidence-out /tmp/flexkv-nvidia.json --summary-out /tmp/flexkv-nvidia.md
```

仓库冒烟测试使用小模型。生产切换前还需要在上述 SGLang 版本上分别运行原有 DeepSeek、普通 GLM PP4 和 DFlash2 PP4（TP2、CP2）任务。

1. 固定模型权重和输入，对照关闭缓存时的贪心输出。冷启动写入，再用相同前缀和不同后缀触发命中。
2. 让各 PP 阶段分配不同的物理页，验证非逐层和逐层恢复后的 Full、Index-K、KDA 与草稿页内容。对比首 token 延迟和吞吐。
3. 保留目标 L1 命中，替换请求环所在行。验证仅恢复草稿时目标命中增量为零，后续生成一致。
4. 检查 L3 冷读、重复写入、取消和 reset。确认任务完成后所有阶段释放槽位，旧布局不会命中新命名空间。
