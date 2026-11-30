"""Install a CUDA-enabled PyTorch when an NVIDIA GPU is present, else CPU torch.

CUDA wheels bundle their own runtime; only an NVIDIA driver is required.
The driver's advertised CUDA version determines the candidate wheel indices.
"""
import argparse
import re
import subprocess
import sys

BASE = "https://download.pytorch.org/whl"


def run(cmd):
    return subprocess.run(cmd, text=True, capture_output=True)


def gpu_names():
    r = run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    if r.returncode == 0:
        return [x.strip() for x in r.stdout.splitlines() if x.strip()]
    return []


def driver_cuda():
    r = run(["nvidia-smi"])
    if r.returncode != 0:
        return None
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", r.stdout)
    return (int(m.group(1)), int(m.group(2))) if m else None


def candidates(ver):
    if ver is None:
        return ["cu124", "cu121", "cu118"]
    major, minor = ver
    out = []
    for idx, v in [("cu130", (13, 0)), ("cu128", (12, 8)), ("cu126", (12, 6)),
                   ("cu124", (12, 4)), ("cu121", (12, 1)), ("cu118", (11, 8))]:
        if (major, minor) >= v:
            out.append(idx)
    return out


def pip_install(index, force=False):
    cmd = [sys.executable, "-m", "pip", "install", "torch", "--index-url", f"{BASE}/{index}"]
    if force:
        cmd.insert(4, "--force-reinstall")
    return subprocess.run(cmd).returncode == 0


def torch_works():
    r = run([sys.executable, "-c", "import torch; print(torch.__version__)"])
    return r.returncode == 0, (r.stdout.strip() if r.returncode == 0 else r.stderr.strip())


def cuda_works():
    r = run([sys.executable, "-c", "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"])
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force-cpu", action="store_true")
    ap.add_argument("--index", default=None, help="force e.g. cu124")
    args = ap.parse_args()

    gpus = gpu_names()
    ver = driver_cuda()
    print("GPU:", ", ".join(gpus) if gpus else "none")
    print("Driver CUDA:", "%d.%d" % ver if ver else "unknown")

    if args.force_cpu or not gpus:
        plan = ["cpu"]
    elif args.index:
        plan = [args.index]
    else:
        plan = candidates(ver) + ["cpu"]

    print("Install plan:", " -> ".join(plan))
    if args.dry_run:
        return 0

    ok, info = torch_works()
    if ok and not args.force_cpu and not args.index:
        if gpus and cuda_works():
            print("PyTorch already sees CUDA:", info)
            return 0
        if not gpus:
            print("No GPU detected; using the existing PyTorch build:", info)
            return 0

    for index in plan:
        print("Installing torch from %s ..." % index)
        if not pip_install(index, force=True):
            print("  failed, trying next")
            continue
        ok, info = torch_works()
        if not ok:
            print("  torch import failed:", info)
            continue
        if index == "cpu" or cuda_works():
            print("Installed:", info)
            if index == "cpu":
                print("CUDA is not available; training will run on CPU.")
            else:
                print("CUDA is available.")
            return 0
        print("  torch installed, but CUDA is still unavailable; trying next")

    print("Could not install a working PyTorch build.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
