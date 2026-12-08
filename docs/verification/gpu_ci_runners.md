# FlexKV Tier 2 GPU CI Runners

Each merge request runs one CUDA check and one ROCm check in Stream. Each pool has four single-GPU slots, so four merge requests can run the two architecture checks concurrently. Tier 2 is reported with `block-mr: false`.

| Pool | Host | Host slots | Runner image |
| --- | --- | --- | --- |
| H20 CUDA | `VM-0-34-tencentos` | 0–3 | `flexkv-ci/h20-smoke:sglang-v0.5.19-flexkv-v3` |
| MI308X ROCm | `VM-0-174-tencentos` | 0–3 | `taco/sglang-rocm:0922-mi308x-hy4-w4a8-release` |

## Dispatch and isolation

Stream sends a Git archive of the checked-out merge result over SSH. The host claims the first free slot using `flock`, then creates a new container with its own PID, network and IPC namespaces. Slot 0 uses the original lock file so existing single-GPU dispatches can finish alongside the new pool. Each check has up to 900 seconds to acquire a slot and 600 seconds of container runtime.

On CUDA the NVIDIA container runtime exposes only the assigned device. On the current MI308X host, ROCr needs the render nodes to enumerate the XCP partitions. The runner passes the render nodes and pins `ROCR_VISIBLE_DEVICES` to the host slot, with `HIP_VISIBLE_DEVICES=0` selecting the corresponding logical ordinal. This is a runtime selection on ROCm. Preflight requires PyTorch to see exactly one device and records the host slot and GPU UUID.

The runner extracts source inside the container and mounts the host's `/opt/flexkv-ci/third_party/{xxHash,spdlog}` cache read-only. It logs time spent waiting for a slot separately from container runtime. Result JSON and Markdown are under `/opt/flexkv-ci/runs/<backend>-<commit>-<id>/results/`. The runner removes its container and uploaded archive on exit.

## Prepare the images

Use the local image IDs pinned in `.ci/gpu-check.yml`. The H20 image rebuild keeps the existing SGLang connector compatibility changes and includes the liburing headers and Python dependencies needed for offline execution in the job container.

```bash
docker build --pull=false -t flexkv-ci/h20-smoke:sglang-v0.5.19-flexkv-v3 \
  - < scripts/ci/gpu-runner-h20.Dockerfile
docker image inspect --format '{{.Id}}' flexkv-ci/h20-smoke:sglang-v0.5.19-flexkv-v3
```

Build on the H20 host using its `taco/sglang:v0.5.19` base image. If the image is rebuilt, update the pin in the workflow to the installed image ID. On the MI308X host, install the pinned ROCm release image locally before running the pool.
