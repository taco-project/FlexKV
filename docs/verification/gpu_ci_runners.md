# FlexKV Fixed Tier 2 GPU CI Runners (H20 CUDA + A3X MI308X ROCm)

This guide documents the two fixed single-GPU CI containers provisioned for non-blocking Tier 2 verification on every MR (`block-mr: false` in `.ci/gpu-check.yml`).

## 1. Provisioned Fixed Machines & Persistent Single-GPU Containers

| Role | Host | Container Name | GPU Isolation | Base Image | Pre-cached Submodules |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CUDA (H20)** | `146.56.198.165:34` (`VM-0-34-tencentos`) | `flexkv-ci-h20-cuda` (`--restart unless-stopped`) | `--gpus device=0` (single GPU, leaves cards 1–7 untouched) | `ccr.ccs.tencentyun.com/taco/sglang:v0.5.19` (`e6238090791a`, PyTorch 2.13+cu130, `--enable-flexkv`) | `/opt/flexkv-ci/third_party/{xxHash,spdlog}` |
| **ROCm (MI308X)** | `43.180.254.48` (`VM-0-174-tencentos`, direct IP) | `flexkv-ci-a3x-rocm` (`--restart unless-stopped`) | `HIP_VISIBLE_DEVICES=0` / `ROCR_VISIBLE_DEVICES=0` | `ccr.ccs.tencentyun.com/taco/sglang-rocm:0922-mi308x-hy4-w4a8-release` (`4a31225b5a83`, PyTorch 2.11+rocm7.14, `--enable-flexkv`) | `/opt/flexkv-ci/third_party/{xxHash,spdlog}` |

Both containers pre-export:
- `FLEXKV_THIRD_PARTY_CACHE=/opt/flexkv-ci/third_party` (automatic zero-network reuse by `scripts/ci/check-native-build.sh` and `scripts/ci/check-cpp-cpu.sh`)
- `FLEXKV_PIP_NO_DEPS=1` (avoids PyPI resolution stalls during editable builds)
- `PIP_INDEX_URL=https://mirrors.tencent.com/pypi/simple`

> [!NOTE]
> `taco/sglang:v0.5.19` (`e6238090791a`, built 2026-09-05) predates FlexKV's `use_mla -> kv_dim` and `register_to_server` signature refactor, so `flexkv-ci-h20-cuda` carries a 3-line compatibility shim in `/sgl-workspace/sglang/python/sglang/srt/mem_cache/storage/flexkv/flexkv_connector.py` (lines 779, 789, 806, 809–814). Once a newer CUDA `taco/sglang` release image (with PyTorch <= 2.13 or FlexKV `-std=c++20` support) is published, the container can be recreated directly from that image with zero shims.

## 2. Verified End-to-End Results (2026-12-07)

| Runner | Tier 0 (ty/ruff + contracts + governance + C++ ctest) | Tier 2 Native Build | Tier 2 GPU Dataplane + 238 C++ Tests + SGLang E2E | Total | GPU Residual After Run |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **H20 CUDA** (`flexkv-ci-h20-cuda`, GPU 0) | PASS (`2.48s`) | PASS (compiled in container, warm `--skip-build`) | PASS (`96.78s`, bit-exact GQA/MLA + 238 pytest + 2-layer dummy SGLang E2E) | `99.28s` (`--skip-build`) | GPU 0: 76 MiB / 97 GB (0%), GPUs 1–7 untouched |
| **A3X MI308X ROCm** (`flexkv-ci-a3x-rocm`, GPU 0) | PASS (`14.06s`) | PASS (`61.90s`, cold ROCm build with pre-cached submodules) | PASS (`90.20s`, bit-exact GQA/MLA + 238 pytest + 2-layer dummy SGLang E2E) | `166.41s` (full build + E2E) | GPU 0–7: 0% util, baseline VRAM only |

## 3. Registering Both Containers in BKCI / Gongfeng Stream

1. Open **蓝盾 (BKCI) → 环境管理 → 节点 → 导入第三方构建机** (Linux).
2. Copy the generated one-line install script and run it **inside each persistent container**:
   ```bash
   # On H20 (146.56.198.165:34) -> register into pool `flexkv-gpu-h20-cuda`:
   ssh -p 34 root@146.56.198.165 "docker exec flexkv-ci-h20-cuda bash -c '<BKCI_INSTALL_CMD>'"

   # On A3X MI308X (43.180.254.48) -> register into pool `flexkv-gpu-a3x-rocm`:
   ssh root@43.180.254.48 "docker exec flexkv-ci-a3x-rocm bash -c '<BKCI_INSTALL_CMD>'"
   ```
3. In BKCI **环境管理 → 构建集群**, bind the two nodes to private pools matching `.ci/gpu-check.yml`:
   - `flexkv-gpu-h20-cuda`
   - `flexkv-gpu-a3x-rocm`
4. Every MR to `master` will now automatically trigger non-blocking (`block-mr: false`) Tier 2 CUDA + ROCm checks alongside the blocking (`block-mr: true`) Tier 0 + Tier 1 CPU gate in `.ci/cpu-check.yml`.

## 4. Manual One-Command Trigger (Before or Alongside BKCI)

```bash
# Inside either container at any FlexKV checkout:
FLEXKV_ENABLE_METRICS=0 python3 scripts/ci/verify.py \
  --tier 0 --tier 2 \
  --strict-tier2 \
  --backend auto \
  --evidence-out /opt/flexkv-ci/last-evidence.json \
  --summary-out /opt/flexkv-ci/last-summary.md
```
