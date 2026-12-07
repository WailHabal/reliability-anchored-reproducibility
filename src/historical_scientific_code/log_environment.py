# Sanitised historical scientific/deposition script.
# Local paths and identifiers were redacted for public deposition.
# Exact numerical reproduction requires the restricted institutional archive.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
log_environment_for_methods.py

Small environment-capture script for Melasma Methods section.

Use inside any sbatch before running the model:
    python3 <REDACTED_HPC_SCRIPT_PATH>

It prints:
- Python version
- OS/platform
- PyTorch version
- torchvision version
- timm version
- CUDA version reported by PyTorch
- CUDA availability and GPU names
- NVIDIA driver/GPU info if nvidia-smi is available
- key package versions
- ConvNeXtV2 base.fcmae timm pretrained configuration if available
"""

import sys
import os
import platform
import subprocess
from pathlib import Path
import importlib.metadata as md


def print_header(title):
    print("\n" + "=" * 80, flush=True)
    print(title, flush=True)
    print("=" * 80, flush=True)


def package_version(name):
    try:
        return md.version(name)
    except Exception:
        return "NOT FOUND"


def run_command(cmd):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
        print(out, flush=True)
    except Exception as e:
        print(f"Command failed or unavailable: {e}", flush=True)


def main():
    print_header("CORE PYTHON / OPERATING ENVIRONMENT")
    print("Python executable:", sys.executable, flush=True)
    print("Python version:", sys.version.replace("\n", " "), flush=True)
    print("Platform:", platform.platform(), flush=True)
    print("System:", platform.system(), flush=True)
    print("Release:", platform.release(), flush=True)
    print("Machine:", platform.machine(), flush=True)
    print("Processor:", platform.processor(), flush=True)
    print("Current working directory:", os.getcwd(), flush=True)

    print_header("OS RELEASE")
    os_release = Path("/etc/os-release")
    if os_release.exists():
        print(os_release.read_text(), flush=True)
    else:
        print("/etc/os-release not found", flush=True)

    print_header("SLURM ENVIRONMENT")
    slurm_keys = [
        "SLURM_JOB_ID",
        "SLURM_JOB_NAME",
        "SLURM_PARTITION",
        "SLURM_CPUS_PER_TASK",
        "SLURM_MEM_PER_CPU",
        "SLURM_GPUS",
        "SLURM_JOB_GPUS",
        "SLURM_NODELIST",
        "CUDA_VISIBLE_DEVICES",
    ]
    for key in slurm_keys:
        print(f"{key}: {os.environ.get(key, 'NOT SET')}", flush=True)

    print_header("PACKAGE VERSIONS")
    packages = [
        "torch",
        "torchvision",
        "torchaudio",
        "timm",
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "Pillow",
        "matplotlib",
        "opencv-python",
        "tqdm",
    ]
    for pkg in packages:
        print(f"{pkg}: {package_version(pkg)}", flush=True)

    print_header("PYTORCH / CUDA")
    try:
        import torch
        print("torch.__version__:", torch.__version__, flush=True)
        print("torch.version.cuda:", torch.version.cuda, flush=True)
        print("torch.backends.cudnn.version():", torch.backends.cudnn.version(), flush=True)
        print("torch.cuda.is_available():", torch.cuda.is_available(), flush=True)
        print("torch.cuda.device_count():", torch.cuda.device_count(), flush=True)

        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                print(f"CUDA device {i} name:", torch.cuda.get_device_name(i), flush=True)
                props = torch.cuda.get_device_properties(i)
                print(f"CUDA device {i} total_memory_GB:", round(props.total_memory / 1024**3, 2), flush=True)
                print(f"CUDA device {i} capability:", props.major, props.minor, flush=True)
    except Exception as e:
        print("PyTorch/CUDA check failed:", repr(e), flush=True)

    print_header("TIMM / CONVNEXTV2 PRETRAINED CONFIG")
    try:
        import timm
        print("timm.__version__:", timm.__version__, flush=True)

        model_name = "convnextv2_base.fcmae"
        print("Model requested:", model_name, flush=True)

        try:
            from timm.models import get_pretrained_cfg
            cfg = get_pretrained_cfg(model_name)
            print("\nRaw pretrained config:", cfg, flush=True)
            try:
                print("\nPretrained config dict:", cfg.to_dict(), flush=True)
            except Exception as e:
                print("Could not convert pretrained cfg to dict:", repr(e), flush=True)
        except Exception as e:
            print("Could not get pretrained config:", repr(e), flush=True)

        try:
            print("\nAvailable local timm ConvNeXtV2 models containing 'base':", flush=True)
            models = [m for m in timm.list_models("*convnextv2*") if "base" in m]
            for m in models:
                print("  ", m, flush=True)
        except Exception as e:
            print("Could not list timm ConvNeXtV2 models:", repr(e), flush=True)

    except Exception as e:
        print("timm check failed:", repr(e), flush=True)

    print_header("NVIDIA-SMI")
    run_command(["nvidia-smi"])
    run_command(["nvidia-smi", "-L"])

    print_header("CUDA COMPILER / MODULE CLUES")
    run_command(["which", "nvcc"])
    run_command(["nvcc", "--version"])

    print_header("DONE")
    print("Environment capture complete.", flush=True)


if __name__ == "__main__":
    main()
