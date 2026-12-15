"""Minimal RunPod REST v2 client (https://api.runpod.io/v2). The key comes from runpod_key.py.

  python -m ttc_reasoning.strand_b.remote.pods list
  python -m ttc_reasoning.strand_b.remote.pods create NAME GPU_ID [--disk 30] [--volume 60] [--cloud SECURE]
  python -m ttc_reasoning.strand_b.remote.pods show ID        # raw JSON
  python -m ttc_reasoning.strand_b.remote.pods ssh ID         # "root@IP PORT" once the pod is up
  python -m ttc_reasoning.strand_b.remote.pods wait-ssh ID    # block until sshd answers; prints "root@IP PORT"
  python -m ttc_reasoning.strand_b.remote.pods add-key ID     # set PUBLIC_KEY on an existing pod
  python -m ttc_reasoning.strand_b.remote.pods exec ID "shell command"   # via the API, no SSH needed (<= 25 s)
  python -m ttc_reasoning.strand_b.remote.pods stop|start|terminate ID

Creating or running pods costs money; the scripts never create pods on their own.
"""

import argparse
import json
import os
import socket
import sys
import time

import httpx

from ttc_reasoning.strand_b.remote.runpod_key import runpod_key

BASE = "https://api.runpod.io/v2"
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
GPUS = {  # short name -> catalog id
  "pro6000": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
  "h100": "NVIDIA H100 80GB HBM3",
  "4090": "NVIDIA GeForce RTX 4090",
  "5090": "NVIDIA GeForce RTX 5090",
  "6000ada": "NVIDIA RTX 6000 Ada Generation",
}


def call(method: str, path: str, body: dict | None = None) -> dict:
  r = httpx.request(method, BASE + path, json=body, headers={"Authorization": f"Bearer {runpod_key()}"}, timeout=60)
  if r.status_code >= 400:
    raise SystemExit(f"{method} {path}: {r.status_code} {r.text[:1000]}")
  return r.json() if r.content else {}


def public_key() -> str:
  """RunPod images only start sshd when PUBLIC_KEY is set; pods created via the API do not get the
  account's SSH keys injected (the web console does), so pass the local key explicitly."""
  return open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()


def ssh_target(pod: dict) -> str | None:
  d = (pod.get("ssh") or {}).get("direct")
  if d:
    return f"{d['username']}@{d['host']} {d['port']}"
  """Find the public IP and the host port mapped to container port 22, whatever the nesting."""
  ip, port = None, None

  def walk(o):
    nonlocal ip, port
    if isinstance(o, dict):
      for k, v in o.items():
        if k.lower() in ("publicip", "ip") and isinstance(v, str) and v and v[0].isdigit():
          ip = ip or v
        walk(v)
      priv = o.get("privatePort") or o.get("containerPort") or o.get("internal")
      pub = o.get("publicPort") or o.get("hostPort") or o.get("external")
      if str(priv) == "22" and pub:
        port = pub
        ip = o.get("ip") or o.get("publicIp") or ip
    elif isinstance(o, list):
      for x in o:
        walk(x)

  walk(pod)
  return f"root@{ip} {port}" if ip and port else None


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument(
    "cmd", choices=["list", "create", "show", "ssh", "wait-ssh", "add-key", "exec", "stop", "start", "terminate"]
  )
  ap.add_argument("args", nargs="*")
  ap.add_argument("--disk", type=int, default=30)
  ap.add_argument("--volume", type=int, default=60, help="persistent volume at /workspace (GB)")
  ap.add_argument("--cloud", default="SECURE")
  ap.add_argument("--min-ram", type=int, default=64)
  ap.add_argument("--min-vcpu", type=int, default=8)
  ap.add_argument("--gpu-count", type=int, default=1)
  a = ap.parse_args()
  if a.cmd == "list":
    for p in call("GET", "/pods").get("pods", []):
      print(p.get("id"), p.get("name"), p.get("desiredStatus") or p.get("status"), ssh_target(p) or "")
  elif a.cmd == "create":
    name, gpu = a.args
    body = {
      "name": name,
      "image": IMAGE,
      "cloud": a.cloud,
      "disk": a.disk,
      "ports": ["22/tcp"],
      "env": {"PUBLIC_KEY": public_key()},
      "gpu": {"id": GPUS.get(gpu, gpu), "count": a.gpu_count, "minRamPerGpu": a.min_ram, "minVcpuCountPerGpu": a.min_vcpu},
      "mounts": {"persistent": {"size": a.volume, "path": "/workspace"}},
    }
    p = call("POST", "/pods", body)
    print(json.dumps({k: p.get(k) for k in ("id", "name", "desiredStatus", "costPerHr", "status") if k in p}))
  elif a.cmd == "show":
    json.dump(call("GET", f"/pods/{a.args[0]}"), sys.stdout, indent=1)
  elif a.cmd == "ssh":
    print(ssh_target(call("GET", f"/pods/{a.args[0]}")) or "not ready")
  elif a.cmd == "wait-ssh":  # poll until sshd answers on the pod's *current* port (ports change on restart)
    t_end = time.time() + 600
    while time.time() < t_end:
      pod = call("GET", f"/pods/{a.args[0]}")
      d = (pod.get("ssh") or {}).get("direct")
      if pod.get("status") == "RUNNING" and d:
        try:
          with socket.create_connection((d["host"], d["port"]), timeout=5) as sock:
            if sock.recv(4).startswith(b"SSH"):
              print(f"{d['username']}@{d['host']} {d['port']}")
              return
        except OSError:
          pass
      time.sleep(10)
    raise SystemExit("ssh did not come up within 10 min")
  elif a.cmd == "add-key":  # for pods created without PUBLIC_KEY (restarts the container)
    p = call("PATCH", f"/pods/{a.args[0]}", {"env": {"PUBLIC_KEY": public_key()}})
    print(p.get("name"), p.get("status"), "env:", list(p.get("env") or {}))
  elif a.cmd == "exec":
    r = call("POST", f"/pods/{a.args[0]}/exec", {"command": ["sh", "-c", a.args[1]], "timeoutSeconds": 25})
    sys.stdout.write(r.get("stdout", ""))
    sys.stderr.write(r.get("stderr", ""))
    if r.get("timedOut"):
      print("[timed out waiting; the command may still be running]", file=sys.stderr)
    raise SystemExit(r.get("exitCode") or 0)
  elif a.cmd == "terminate":
    call("DELETE", f"/pods/{a.args[0]}")
    print("terminated", a.args[0])
  else:
    print(json.dumps(call("POST", f"/pods/{a.args[0]}/action", {"action": a.cmd}))[:300])


if __name__ == "__main__":
  main()
