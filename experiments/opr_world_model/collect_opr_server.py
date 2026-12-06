"""Monitor active Slurm jobs on ladhpc and retrieve all verified result JSONs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
SOCK = Path.home() / ".ssh/wm-opr-20261202.sock"
SERVER = os.environ.get("OPR_SSH_HOST", "user@slurm-host")
REMOTE_DIR = "/home/weizhixin/ssd/opr_wm_20261202"
SSH_BASE = ["ssh", "-S", str(SOCK), "-p", "2222"]

REQUIRED_GROUPS = [
    ["results/dp_staged_d16_s0/summary.json"],
    ["results/dp_staged_d16_s1/summary.json"],
    ["results/dp_staged_d16_s2/summary.json"],
    ["results/dp_staged_d32_s0/summary.json"],
    ["results/dp_puredamped_d16_s0/summary.json"],
    ["results/dp_puredamped_d16_s1/summary.json"],
    ["results/dp_puredamped_d16_s2/summary.json"],
    ["results/dp_unstaged_all6_fast/summary.json", "results/dp_unstaged_all6_d16_s0/summary.json"],
    ["results/anisotropic_cartpole/summary.json"],
    ["results/lehami_five_env/summary_ckpts.json"],
    ["results/lehami_five_env/summary_e2e64_mass_spring.json"],
    ["results/lehami_five_env/summary_e2e64_cart_pole.json"],
    ["results/matched_20k_32d/summary.json"],
]

REMOTE_PROBE = r"""
import json, pathlib, subprocess, sys
root = pathlib.Path(sys.argv[1])
groups = json.loads(sys.argv[2])
done = []
for g in groups:
    if g == ["results/anisotropic_cartpole/summary.json"]:
        ok = (root / g[0]).is_file() or all((root / f"results/anisotropic_cartpole_s{s}/summary.json").is_file() for s in (0, 1, 2))
        done.append(ok)
    else:
        done.append(any((root / rel).is_file() for rel in g))
sq = subprocess.run(["squeue", "-u", "weizhixin", "-h", "-o", "%i|%j|%T|%M"], capture_output=True, text=True).stdout.strip().splitlines()
print(json.dumps({"done": done, "squeue": sq}))
"""


def sync_results(local_dest: Path):
    local_dest.mkdir(parents=True, exist_ok=True)
    ssh_e = f"ssh -S {SOCK} -p 2222"
    subprocess.run(
        ["rsync", "-avz", "-e", ssh_e, f"{SERVER}:{REMOTE_DIR}/results/", str(local_dest / "results") + "/"],
        check=True,
    )
    subprocess.run(
        ["rsync", "-avz", "-e", ssh_e, f"{SERVER}:{REMOTE_DIR}/logs/", str(local_dest / "logs") + "/"],
        check=True,
    )
    manifest = {}
    for p in sorted((local_dest / "results").rglob("*.json")):
        manifest[str(p.relative_to(local_dest))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (local_dest / "SHA256SUMS.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    dest = HERE / "server_received"
    while True:
        cmd = f"/usr/bin/python3 - {REMOTE_DIR} '{json.dumps(REQUIRED_GROUPS)}'"
        try:
            proc = subprocess.run([*SSH_BASE, SERVER, cmd], input=REMOTE_PROBE, text=True, capture_output=True, check=True)
        except subprocess.CalledProcessError as err:
            if err.returncode == 255:
                print(f"[{time.strftime('%H:%M:%S')}] transient SSH drop (255), retrying in 15s...", flush=True)
                time.sleep(15)
                continue
            raise
        st = json.loads(proc.stdout)
        done_cnt = sum(st["done"])
        active = len(st["squeue"])
        print(f"[{time.strftime('%H:%M:%S')}] done={done_cnt}/{len(REQUIRED_GROUPS)} active_slurm_tasks={active}", flush=True)
        if done_cnt == len(REQUIRED_GROUPS):
            manifest = sync_results(dest)
            print(f"ALL {len(REQUIRED_GROUPS)} GROUPS COMPLETED! Synced {len(manifest)} JSON files.", flush=True)
            break
        if active == 0 and done_cnt < len(REQUIRED_GROUPS):
            missing = [REQUIRED_GROUPS[i] for i, ok in enumerate(st["done"]) if not ok]
            sync_results(dest)
            print(f"ERROR: 0 active Slurm tasks but missing: {missing}", file=sys.stderr, flush=True)
            sys.exit(2)
        time.sleep(30)


if __name__ == "__main__":
    main()
