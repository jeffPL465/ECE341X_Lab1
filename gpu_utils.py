import time
import subprocess
from typing import Dict, Any, Optional

try:
    import torch
except Exception:
    torch = None

# NVML is preferred for power/energy. Some GPUs/drivers do not expose total energy.
try:
    from pynvml import (
        nvmlInit,
        nvmlShutdown,
        nvmlDeviceGetHandleByIndex,
        nvmlDeviceGetPowerUsage,
        nvmlDeviceGetTotalEnergyConsumption,
    )
    _HAS_NVML = True
except Exception:
    _HAS_NVML = False

_NVML_INIT = False
_HANDLE = None

_BASELINE_ENERGY_MJ: Optional[int] = None
_BASELINE_TIME_S: Optional[float] = None


def _run(cmd: str) -> str:
    """Run a shell command and return stdout (best-effort)."""
    try:
        out = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True)
        return out.strip()
    except subprocess.CalledProcessError as e:
        return (e.output or "").strip()


def _nvml_ensure_init(device_index: int = 0) -> None:
    """
    Initialize NVML once and cache a handle.

    TODO-STUDENT:
      - Call nvmlInit()
      - Set global _HANDLE = nvmlDeviceGetHandleByIndex(device_index)
      - Initialize baseline time and (if available) baseline total energy
    """
    global _NVML_INIT, _HANDLE, _BASELINE_ENERGY_MJ, _BASELINE_TIME_S

    if not _HAS_NVML or _NVML_INIT:
        return

    # TODO-STUDENT: initialize NVML and set baselines
    nvmlInit()
    _NVML_INIT = True
    _HANDLE = nvmlDeviceGetHandleByIndex(device_index)
    _BASELINE_TIME_S = time.time()
    try:
        _BASELINE_ENERGY_MJ = nvmlDeviceGetTotalEnergyConsumption(_HANDLE)
    except Exception:
        _BASELINE_ENERGY_MJ = None


def get_gpu_info(device_index: int = 0) -> Dict[str, Any]:
    """
    get_gpu_info: return a dictionary of GPU info and *current state*.

    TODO-STUDENT (required):
      Include at least:
        - torch device name + total memory (if torch cuda available)
        - torch + cuda runtime versions (if available)
        - nvidia-smi query string output with utilization, memory used, power draw (best effort)
        - full `nvidia-smi` output text (best effort)

    Tip: use _run("nvidia-smi ...") and torch.cuda.get_device_properties.
    """
    # Gather all GPU/runtime details into one dictionary.
    info: Dict[str, Any] = {}
    if torch is not None:
        # PyTorch version in this environment.
        info["torch_version"] = getattr(torch, "__version__", None)
        # CUDA version that PyTorch was built with.
        info["torch_cuda_version"] = getattr(torch.version, "cuda", None)
        # Whether CUDA is usable right now.
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            try:
                # Ask CUDA for the selected GPU's properties.
                props = torch.cuda.get_device_properties(device_index)
                # Friendly GPU name (e.g., "A100").
                info["device_name"] = props.name
                # Total GPU memory in bytes.
                info["total_memory_bytes"] = int(props.total_memory)
            except Exception:
                pass

    # Best-effort current utilization/memory/power via nvidia-smi.
    info["nvidia_smi_query"] = _run(
        "nvidia-smi --query-gpu=utilization.gpu,utilization.memory,"
        "memory.total,memory.used,power.draw --format=csv,noheader,nounits"
    )
    # Full nvidia-smi output for a complete snapshot.
    info["nvidia_smi_full"] = _run("nvidia-smi")
    return info


def get_power_watts(device_index: int = 0) -> Optional[float]:
    """Instantaneous power draw (Watts), best-effort."""
    if _HAS_NVML:
        try:
            _nvml_ensure_init(device_index)
            mw = nvmlDeviceGetPowerUsage(_HANDLE)  # milliwatts
            return float(mw) / 1000.0
        except Exception:
            pass

    out = _run("nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits")
    try:
        line = out.splitlines()[0].strip()
        return float(line)
    except Exception:
        return None


def get_current_energy(device_index: int = 0, reset_baseline: bool = False) -> Dict[str, Any]:
    """
    get_current_energy: return energy since the last baseline.

    Preferred: NVML total energy consumption counter (mJ) if supported.
    Fallback: approximate energy = power * time.

    TODO-STUDENT (required):
      - Support reset_baseline=True to reset baseline time (+ baseline energy if available).
      - If NVML total energy is available, return delta energy in Joules with method "nvml_total_energy_mj".
      - Otherwise, approximate energy with power×time and method "power_times_time_approx".

    Returns dict with keys:
      - joules (float or None)
      - method (string)
      - optionally power_watts, elapsed_s
    """
    global _BASELINE_ENERGY_MJ, _BASELINE_TIME_S

    # Best-effort ensure NVML is ready (if available).
    if _HAS_NVML:
        _nvml_ensure_init(device_index)

    # Reset baseline timestamps/energy if requested by caller.
    if reset_baseline or _BASELINE_TIME_S is None:
        _BASELINE_TIME_S = time.time()
        if _HAS_NVML:
            try:
                _BASELINE_ENERGY_MJ = nvmlDeviceGetTotalEnergyConsumption(_HANDLE)
            except Exception:
                _BASELINE_ENERGY_MJ = None
        else:
            _BASELINE_ENERGY_MJ = None

    # If NVML provides total energy, use the delta for exact Joules.
    if _HAS_NVML and _BASELINE_ENERGY_MJ is not None:
        try:
            current_mj = nvmlDeviceGetTotalEnergyConsumption(_HANDLE)
            joules = float(current_mj - _BASELINE_ENERGY_MJ) / 1000.0
            return {"joules": joules, "method": "nvml_total_energy_mj"}
        except Exception:
            pass

    # Fallback: estimate energy = average power * elapsed time.
    power_watts = get_power_watts(device_index)
    elapsed_s = None
    if _BASELINE_TIME_S is not None:
        elapsed_s = time.time() - _BASELINE_TIME_S
    if power_watts is None or elapsed_s is None:
        return {
            "joules": None,
            "method": "power_times_time_approx",
            "power_watts": power_watts,
            "elapsed_s": elapsed_s,
        }
    joules = float(power_watts) * float(elapsed_s)
    return {
        "joules": joules,
        "method": "power_times_time_approx",
        "power_watts": power_watts,
        "elapsed_s": elapsed_s,
    }


def nvml_shutdown() -> None:
    global _NVML_INIT
    if _HAS_NVML and _NVML_INIT:
        try:
            nvmlShutdown()
        except Exception:
            pass
        _NVML_INIT = False
