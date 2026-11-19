# FlexKV-internal CPU CI runner

The `cpu-check` workflow sends same-repository PRs targeting `master` to a
Linux ARM64 runner with a label unique to the run and attempt. Fork PRs use
GitHub-hosted infrastructure. A host runs one VM at a time.

Run `python3 scripts/ci/runner-controller.py --state DIRECTORY --limactl
/path/to/limactl` on a logged-in Apple Silicon macOS host with Lima, `gh`,
`curl`, and SSH. The controller uses the host's `gh` authentication and needs
repository admin access to create just-in-time runners.

Place `vm.yaml` in the private state directory. Use a verified Ubuntu 22.04
ARM64 cloud image on disk as the `images` location. Lima also accepts an
explicit image digest in this configuration:

```yaml
vmType: vz
arch: aarch64
cpus: 4
memory: 4GiB
disk: 16GiB
images:
  - location: /absolute/path/to/verified-ubuntu-22.04-arm64.img
    arch: aarch64
mounts: []
ssh:
  loadDotSSHPubKeys: false
  forwardAgent: false
```

Run the controller as a user launch agent with `RunAtLoad` and `KeepAlive`
for automatic service startup. Install the host-side script from a trusted
revision outside the guest and keep host GitHub credentials there. The guest
receives a one-job runner configuration. The controller polls the repository
queue, provisions the VM and runner, and removes both after the job. An
interrupted run is reclaimed on service restart. The controller records each
VM's progress in `DIRECTORY/logs`. The host must remain online for queued checks
to start.
