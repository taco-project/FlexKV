#!/usr/bin/env python3
"""Provision one isolated Lima VM at a time for this repository's CPU check."""

import argparse
import fcntl
import hashlib
import json
import logging
import os
import signal
import subprocess
import time
from pathlib import Path


REPO = "taco-project/FlexKV-internal"
WORKFLOW = ".github/workflows/cpu-check.yml"
POLL_SECONDS = 10


def github(endpoint, payload=None, *, delete=False):
    cmd = ["gh", "api", f"repos/{REPO}/{endpoint}"]
    if payload is not None:
        cmd += ["--method", "POST", "--input", "-"]
    if delete:
        cmd += ["--method", "DELETE"]
    result = subprocess.run(
        cmd, input=json.dumps(payload) if payload is not None else None,
        text=True, stdout=subprocess.PIPE, check=True, timeout=30,
    )
    return json.loads(result.stdout) if result.stdout else None


def queued_job(retry_at):
    endpoint = "actions/workflows/cpu-check.yml/runs?event=pull_request&per_page=100"
    runs = [
        run for status in ("queued", "in_progress")
        for run in github(f"{endpoint}&status={status}")["workflow_runs"]
    ]
    for run in sorted(runs, key=lambda item: item["created_at"]):
        if (run["path"] != WORKFLOW
                or (run.get("head_repository") or {}).get("full_name") != REPO):
            continue
        run_id, attempt = run["id"], run["run_attempt"]
        label = f"flexkv-cpu-{run_id}-{attempt}"
        jobs = github(f"actions/runs/{run_id}/attempts/{attempt}/jobs")["jobs"]
        for job in jobs:
            if (job["name"] != "cpu-check" or job["status"] != "queued"
                    or set(map(str.lower, job["labels"])) != {"self-hosted", "linux", "arm64", label}
                    or retry_at.get(job["id"], 0) > time.monotonic()):
                continue
            for link in run["pull_requests"]:
                pr = github(f"pulls/{link['number']}")
                if (pr["state"] == "open" and pr["base"]["ref"] == "master"
                        and (pr["head"].get("repo") or {}).get("full_name") == REPO
                        and pr["head"]["sha"] == run["head_sha"]):
                    return job["id"], pr["number"], label
    return None


def runner_archive(state):
    release = next(
        item for item in github("actions/runners/downloads")
        if (item["os"], item["architecture"]) == ("linux", "arm64")
    )
    archive = state / "runner.tar.gz"
    partial = state / "runner.download"

    def digest(file):
        sha = hashlib.sha256()
        with file.open("rb") as source:
            for chunk in iter(lambda: source.read(1024**2), b""):
                sha.update(chunk)
        return sha.hexdigest()

    checksum = release["sha256_checksum"]
    if not archive.exists() or digest(archive) != checksum:
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "240", "-o", str(partial),
             release["download_url"]], check=True, timeout=500,
        )
        if digest(partial) != checksum:
            raise ValueError("GitHub runner archive checksum mismatch")
        partial.replace(archive)
    return archive


def lima(state, limactl, *args, log):
    subprocess.run(
        [limactl, *args], env={**os.environ, "LIMA_HOME": str(state / "vms")},
        stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300,
    )


def cleanup(state, limactl, name, log):
    instance = state / "vms" / name
    try:
        if (instance / "lima.yaml").exists():
            lima(state, limactl, "delete", "--force", name, log=log)
    finally:
        runners = github(f"actions/runners?name={name}")["runners"]
        for runner in runners:
            if runner["name"] == name:
                github(f"actions/runners/{runner['id']}", delete=True)
    (state / "active").unlink()
    logging.info("Reclaimed VM and runner %s", name)


def serve_job(state, limactl, job_id, pr, name):
    archive = runner_archive(state)
    (state / "active").write_text(name + "\n")
    logging.info("PR #%s job %s queued; creating %s", pr, job_id, name)
    with (state / "logs" / f"{name}.log").open("ab") as log:
        try:
            lima(state, limactl, "start", "--yes", "--plain", "--mount-none",
                 f"--name={name}", str(state / "vm.yaml"), log=log)
            ssh = [
                "ssh", "-T", "-a", "-o", "BatchMode=yes",
                "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2",
                "-F", str(state / "vms" / name / "ssh.config"), f"lima-{name}",
            ]
            setup = (
                'set -eu; test -z "${SSH_AUTH_SOCK:-}"; '
                'test -z "$(findmnt -nr -t virtiofs,9p)"; '
                '. /etc/os-release; test "$VERSION_ID" = 22.04; '
                'test "$(uname -m)" = aarch64; '
                'sudo apt-get -o APT::Update::Error-Mode=any update -qq </dev/null; '
                'sudo env DEBIAN_FRONTEND=noninteractive apt-get -y -qq '
                '-o DPkg::Lock::Timeout=120 install build-essential cmake git '
                'curl ca-certificates libicu70 libssl3 unzip </dev/null; '
                'mkdir -m 700 "$HOME/actions-runner"; '
                'tar -xzf - -C "$HOME/actions-runner"'
            )
            with archive.open("rb") as source:
                subprocess.run(
                    [*ssh, setup], stdin=source, stdout=log, stderr=subprocess.STDOUT,
                    check=True, timeout=300,
                )
            if github(f"actions/jobs/{job_id}")["status"] != "queued":
                return
            jit = github("actions/runners/generate-jitconfig", {
                "name": name, "runner_group_id": 1,
                "labels": ["self-hosted", "Linux", "ARM64", name],
            })
            logging.info("Starting one-job runner %s for PR #%s", name, pr)
            subprocess.run(
                [*ssh, 'set -eu; IFS= read -r config; cd "$HOME/actions-runner"; '
                 'exec ./run.sh --jitconfig "$config"'],
                input=(jit["encoded_jit_config"] + "\n").encode(),
                stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900,
            )
            job = github(f"actions/jobs/{job_id}")
            logging.info("PR #%s job %s: %s/%s", pr, job_id, job["status"], job["conclusion"])
        finally:
            cleanup(state, limactl, name, log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--limactl", required=True)
    args = parser.parse_args()
    state = args.state.resolve()
    (state / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with (state / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        logging.info("Polling %s for queued CPU checks", REPO)
        retry_at = {}
        while True:
            try:
                active = state / "active"
                if active.exists():
                    name = active.read_text().strip()
                    if not name.startswith("flexkv-cpu-") or not all(
                        part.isdecimal() for part in name.removeprefix("flexkv-cpu-").split("-")
                    ):
                        raise ValueError("Invalid runner name in recovery state")
                    with (state / "logs" / f"{name}.log").open("ab") as log:
                        cleanup(state, args.limactl, name, log)
                now = time.monotonic()
                retry_at = {job: until for job, until in retry_at.items() if until > now}
                request = queued_job(retry_at)
                if request:
                    job_id, pr, name = request
                    try:
                        serve_job(state, args.limactl, job_id, pr, name)
                    finally:
                        retry_at[job_id] = time.monotonic() + 45
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, StopIteration) as error:
                logging.error("Controller operation failed: %s", error)
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
