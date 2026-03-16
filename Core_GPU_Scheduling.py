"""GPU 資源調度中心 — 裝置調度、VRAM 清理、狀態監控與負載平衡。"""

import sys
import gc
import subprocess
import shutil

try:
    import torch
except ImportError:
    torch = None


def _nvidia_smi_lines(args: list[str]) -> list[str] | None:
    """Run nvidia-smi with given args; return stripped output lines or None."""
    if not shutil.which("nvidia-smi"):
        return None
    extra = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    try:
        out = subprocess.run(
            ["nvidia-smi"] + args, capture_output=True, text=True, timeout=3, **extra
        )
        if out.returncode == 0:
            return [l.strip() for l in out.stdout.strip().split("\n") if l.strip()]
    except Exception:
        pass
    return None


def get_gpu_device(setting: str = "auto") -> str:
    """根據設定回傳 PyTorch 裝置字串 (auto/cpu/gpu_only/cuda:N)。"""
    if not torch:
        return "cpu"

    if setting == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if setting == "gpu_only":
        if torch.cuda.is_available():
            return "cuda"
        raise RuntimeError("No CUDA GPU detected — cannot run in GPU-only mode.")

    if setting.startswith("cuda"):
        try:
            # 驗證指定的 GPU 是否存在
            idx = int(setting.split(":")[1]) if ":" in setting else 0
            if torch.cuda.is_available() and idx < torch.cuda.device_count():
                return setting
            print(f"[GPU] Specified device {setting} unavailable, falling back to CPU.")
            return "cpu"
        except Exception:
            return "cpu"

    return "cpu"

def flush_gpu_memory(aggressive: bool = False):
    """釋放 CUDA VRAM；aggressive=True 時執行 3 輪 GC 並重置 peak stats。"""
    if torch and torch.cuda.is_available():
        try:
            rounds = 3 if aggressive else 2
            for _ in range(rounds):
                gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            if aggressive:
                torch.cuda.reset_peak_memory_stats()
            used, total, _ = get_vram_info()
            free = total - used
            print(f"[VRAM] Cache cleared{' (aggressive)' if aggressive else ''}. Free: {free:.2f} GB / {total:.2f} GB")
        except Exception as e:
            print(f"[VRAM] Error clearing cache: {e}")
    else:
        gc.collect()

def unload_ai_models():
    """呼叫所有 cleanup hooks 並清理 VRAM。"""
    _purge_cleanup_hooks()
    flush_gpu_memory()


# ══════════════════════════════════════════════════════════════════════════════
# Model Cleanup Registry
# ══════════════════════════════════════════════════════════════════════════════

_MODEL_CLEANUP_HOOKS: list = []


def register_cleanup_hook(fn):
    """Register a callable that releases model references when invoked."""
    if fn not in _MODEL_CLEANUP_HOOKS:
        _MODEL_CLEANUP_HOOKS.append(fn)


def _purge_cleanup_hooks():
    """Call all registered cleanup hooks to release model references."""
    for hook in _MODEL_CLEANUP_HOOKS:
        try:
            hook()
        except Exception as e:
            print(f"[VRAM] Cleanup hook error: {e}")


def deep_cleanup():
    """Full VRAM reset between songs: purge hooks + aggressive GPU flush."""
    print("[VRAM] Deep cleanup starting...")
    _purge_cleanup_hooks()
    flush_gpu_memory(aggressive=True)

def is_vram_low(threshold_gb: float = 1.0) -> bool:
    """判斷可用顯存是否低於閾值。"""
    used, total, _ = get_vram_info()
    return (total - used) < threshold_gb

def get_vram_info(device_id: int = 0) -> tuple[float, float, str]:
    """獲取指定 GPU 的 VRAM 使用資訊 (已用 GB, 總共 GB, 來源)。"""
    used_gb = total_gb = 0.0
    source = "torch"

    lines = _nvidia_smi_lines([
        "--query-gpu=memory.used,memory.total",
        "--format=csv,noheader,nounits",
        f"--id={device_id}",
    ])
    if lines:
        try:
            parts = lines[0].split(",")
            used_gb = int(parts[0].strip()) / 1024
            total_gb = int(parts[1].strip()) / 1024
            source = "nvidia-smi"
        except Exception:
            pass

    if source == "torch" and torch and torch.cuda.is_available():
        try:
            used_gb = torch.cuda.memory_reserved(device_id) / (1024 ** 3)
            total_gb = torch.cuda.get_device_properties(device_id).total_memory / (1024 ** 3)
        except Exception:
            pass

    return used_gb, total_gb, source

def test_gpu_computation(device_str: str) -> str:
    """
    進行小型 CUDA 運算測試，確認 GPU 真的可用。
    回傳成功訊息或丟出異常。
    """
    if not torch:
        raise RuntimeError("PyTorch is not installed")

    # 映射 "auto" 或其他設定到實際裝置
    real_device = device_str
    if device_str in ("auto", "gpu_only"):
        if not torch.cuda.is_available():
            if torch.version.cuda is None:
                raise RuntimeError("Current PyTorch version does not support CUDA (CPU-only build). Please reinstall PyTorch with CUDA support.")
            raise RuntimeError("CUDA hardware detected but PyTorch cannot use it. Please check your drivers.")
        real_device = "cuda:0"

    if not torch.cuda.is_available():
        raise RuntimeError("This PyTorch instance does not support CUDA computation.")

    a = torch.randn(128, 128, device=real_device)
    b = torch.randn(128, 128, device=real_device)
    c = torch.mm(a, b)
    torch.cuda.synchronize()
    
    dev_idx = int(real_device.split(":")[1]) if ":" in real_device else 0
    name = torch.cuda.get_device_name(dev_idx)
    mem_total = torch.cuda.get_device_properties(dev_idx).total_memory // (1024**2)
    
    return f"{name} ({mem_total} MB)"

def get_cuda_device_count() -> int:
    """獲取 CUDA 裝置數量（Torch 優先，次用 nvidia-smi）。"""
    if torch and torch.cuda.is_available():
        return torch.cuda.device_count()
    lines = _nvidia_smi_lines(["--query-gpu=name", "--format=csv,noheader"])
    return len(lines) if lines else 0


def get_cuda_device_name(index: int) -> str:
    """獲取 CUDA 裝置名稱（Torch 優先，次用 nvidia-smi）。"""
    if torch and torch.cuda.is_available():
        try:
            return torch.cuda.get_device_name(index)
        except Exception:
            pass
    lines = _nvidia_smi_lines(["--query-gpu=name", "--format=csv,noheader"])
    if lines and 0 <= index < len(lines):
        suffix = "" if (torch and torch.cuda.is_available()) else " (Torch-CPU)"
        return lines[index] + suffix
    return "Unknown"

def is_torch_gpu_ready() -> bool:
    """檢查目前的 PyTorch 實例是否支援 CUDA。"""
    return torch is not None and torch.cuda.is_available()


# ══════════════════════════════════════════════════════════════════════════════
# VRAM-aware Model Loading
# ══════════════════════════════════════════════════════════════════════════════

_VRAM_ESTIMATES: dict[str, float] = {
    'bs_roformer': 2.0,
    'whisper_turbo': 4.5,
    'whisper_small': 0.6,
    'wav2vec2': 1.2,       # Wav2Vec2 大型模型 (zh/ja/ko)
    'wav2vec2_en': 0.9,    # 英文 torchaudio 內建模型 (較小)
    'torchcrepe': 0.5,
    'silero_vad': 0.1,
}


def estimate_vram_for_step(step_name: str) -> float:
    """預估各步驟的 VRAM 需求 (GB)。"""
    return _VRAM_ESTIMATES.get(step_name, 0.5)


def safe_load_model(step_name: str, buffer_gb: float = 0.3, max_retries: int = 2) -> str:
    """確認 VRAM 足夠後回傳 'cuda'，否則清理後仍不足則退回 'cpu'。"""
    if not is_torch_gpu_ready():
        return "cpu"

    needed = estimate_vram_for_step(step_name)

    for attempt in range(max_retries + 1):
        used, total, _ = get_vram_info()
        available = total - used

        if available >= needed + buffer_gb:
            print(f"[GPU] {step_name}: need {needed:.1f}GB, available {available:.2f}GB → CUDA")
            return "cuda"

        if attempt < max_retries:
            print(f"[GPU] VRAM insufficient ({available:.2f}GB < {needed + buffer_gb:.2f}GB), cleaning (attempt {attempt + 1})...")
            if attempt == 0:
                flush_gpu_memory(aggressive=True)
            else:
                deep_cleanup()

    print(f"[GPU] Still insufficient after {max_retries} attempts ({available:.2f}GB < {needed:.2f}GB) → CPU")
    return "cpu"
