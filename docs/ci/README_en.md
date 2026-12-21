# FlexKV Continuous Integration

[中文文档](README_zh.md)

This document describes the GitHub Actions workflow in
[`publish.yml`](../../.github/workflows/publish.yml), including where it runs,
what it validates, and how to supply the separate GPU and SSD reports.

## When the workflow runs

The `flexkv ci` workflow runs for:

- pull requests targeting `main` or `dev`;
- pushes to `main` or `dev`.

The build reads repository contents. A separate job reads PR file lists and
check results. Pull requests upload test reports only. Protected-branch pushes
upload the generated wheel to COS after the CPU and service tests pass.

## Runner and version matrix

| Item | Current value |
| --- | --- |
| Runner | GitHub-hosted `ubuntu-22.04` |
| Python | `3.10` |
| PyTorch | `2.6.0` |
| CUDA toolkit | `12.4` |
| CUDA architectures | `8.9`, `9.0+PTX` |
| Parallel build jobs | `4` |

This is currently a single build configuration, not a multi-version matrix.
The GitHub-hosted runner is a CPU runner: CUDA is installed to compile the
wheel, but the unit-test stage does not require a GPU.

## What the CI validates

The `Build Wheel` job performs these steps in order:

1. Checks out the pull request or protected-branch commit.
2. Installs the Linux build dependencies.
3. Installs Python 3.10, CUDA 12.4, and PyTorch 2.6.0.
4. Runs `./build.sh --release`, including release-mode Cython compilation.
5. Installs `requirements.txt` and then force-installs the newly built wheel.
6. Changes to the runner's temporary directory and runs the CPU unit tests.
7. Runs the DP service tests over local IPC and saves the CPU and service reports.
8. On `main` or `dev` pushes only, uploads `dist/` to COS.

Running tests outside the source tree is intentional: imports must resolve to
the installed wheel, so the job validates the built artifact rather than the
checkout's Python files.

## CPU unit-test selection

CI discovers every `tests/**/test_*.py` file containing this module-level
marker:

```python
import pytest

pytestmark = pytest.mark.unit
```

The [test runner](../../.github/workflows/scripts/dp_lifecycle.py) fails on
an empty selection. It uses a ten-minute timeout per suite and runs pytest with
the project fixtures, `--maxfail=1`, and `-o pythonpath=`. Run this from the checkout.

```bash
RUNNER_TEMP=$(mktemp -d) bash .github/workflows/scripts/run-dp-ci.sh cpu
```

To add a test to this CI tier:

1. Keep it CPU-only and independent of GPUs, network services, storage
   devices, and repository secrets.
2. Add `pytestmark = pytest.mark.unit` at module scope.
3. Confirm it passes against an installed release wheel from outside the
   repository directory.

## Local reproduction on Ubuntu 22.04

Run the following from the FlexKV repository root. The environment setup
scripts install system packages and may require `sudo` access.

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

## Reference duration

[GitHub Actions run #31087143283](https://github.com/taco-project/FlexKV/actions/runs/31087143283)
completed successfully on August 6, 2026. Rounded step durations were:

| Stage | Duration |
| --- | ---: |
| Linux environment setup | 1m 31s |
| Python setup | 30s |
| CUDA installation | 5m 06s |
| PyTorch installation | 2m 10s |
| Release-wheel build | 6m 49s |
| Wheel/dependency installation | 5s |
| CPU unit-test step | 4s |
| Complete job | **17m 05s** |

That run discovered 12 unit-test modules and reported `198 passed, 1 skipped in
1.01s`. The total duration is a reference, not an SLA; runner availability and
dependency caches can change it substantially.

## DP lifecycle checks

Keep the [required case IDs](../../.github/workflows/scripts/dp_required.json)
in sync with reviewed changes to the tests, including parametrized cases.
The list is independent of discovery. A missing, skipped, or expected-failure
case (including an unexpected pass) fails the check. Unrelated optional tests
can still skip. The service suite runs the real server loop with controlled
transfer completions. The `dp-lifecycle-*` artifact contains the tested SHA,
module paths, required outcomes, service event order and JUnit XML.

For PRs touching the four DP lifecycle test modules, their CI scripts or both
`kvtask.py` and `server/server.py`, require **Verify DP hardware report** in
addition to **Build Wheel**. The hardware provider may still be pending when
a PR opens. The repository owner must configure the required checks before merge.

1. On a project-approved Linux host with two GPUs, check out the **same PR merge
   SHA** as Build Wheel (`GITHUB_SHA`), build and install its release wheel.
   Set `FLEXKV_DP_SSD_ROOT` to a writable directory on a dedicated physical SSD
   and `FLEXKV_DP_SSD_DEVICE` to the mounted partition's device path. The
   runner verifies the mount and rotation flag using metadata only. The provider
   must confirm the physical backing. A temporary directory alone is insufficient.
2. Set `RUNNER_TEMP` to a fresh job directory and run
   `bash .github/workflows/scripts/run-dp-ci.sh hardware`. Archive
   `$RUNNER_TEMP/dp-reports/`, including the one- and two-DP overlap, SSD hits,
   byte counts and exact readback evidence.
3. Configure the repository variable `FLEXKV_DP_HARDWARE_APP_ID` with the
   external CI GitHub App ID. The app publishes a `FlexKV DP hardware` check
   run on the same SHA. Report success only after the command passes and the
   app has archived `hardware.json`. Set `details_url` to the report's HTTPS
   URL with a path ending in `/<full PR merge SHA>/hardware.json`. The gate
   verifies the latest matching check and URL without downloading the report.
   Re-run **Verify DP hardware report** when evidence arrives. Missing
   configuration, a failed check or an invalid report link blocks acceptance.
   The PR workflow never schedules a job on a self-hosted runner.

## Artifact upload

The COS upload step runs only for pushes to `main` or `dev`. It requires these
repository secrets:

- `COS_SECRET_ID`;
- `COS_SECRET_KEY`;
- `COS_BUCKET`;
- `COS_ENDPOINT`.

The workflow uploads `dist/` to `flexkv/<date>/<time>`. Pull requests always
skip the date/time and COS upload steps, so missing COS secrets in a pull request
must not be treated as a build or test failure.

## What this workflow does not cover

The GitHub-hosted CPU job does not validate:

- GPU runtime correctness or CUDA kernel execution;
- multi-GPU, physical TP/DP/PP transfers, or cross-node behavior;
- SSD, GDS, RDMA, Mooncake, Redis, or COS round trips;
- vLLM, SGLang, Dynamo, or TensorRT-LLM end-to-end serving;
- performance or soak regressions;
- other Python, PyTorch, CUDA, or Ubuntu versions.

Those paths require separate GPU and integration testing before release.

## Checking a pull request

Use the GitHub pull-request page, or query it with the GitHub CLI:

```bash
gh pr checks <pr-number> --repo taco-project/FlexKV
```

For a failure, inspect the first failed step and its complete log. In
particular, distinguish build or unit-test failures from secret-dependent
COS upload failures. Only COS upload is restricted to pushes.
