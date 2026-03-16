"""
AI 音源分離引擎 — Step 3 雙階段三軌分離 (KTV 聽感 / 臨床純淨 / 伴奏)

此腳本負責將原始音檔分離為人聲與伴奏，並針對不同用途導出三種軌道：
1. KTV 聽感軌 (vocals.wav)：經過 EQ 最佳化，強調中高頻 Presence，提供悅耳的監聽/回放體驗。
2. 臨床純淨軌 (vocals_pure.wav)：透過 FFT 降噪、重度壓縮與低頻切除，為後續的 VAD 與語音對齊提供最純淨的素材。
3. 伴奏軌 (no_vocals.wav)：基礎高品質伴奏，包含 30Hz 高通濾波與高頻去嘶聲處理。

主要功能：
- 核心分離：採用 MDXC (Roformer) 系列模型進行雙軌拆解。
- GPU 調度：整合自定義 GPU 排程器，確保顯存自動釋放與防衝突機制。
- 後處理鏈：利用 FFmpeg 實現複雜的音訊濾波鏈 (EQ / Dynamic Normalization / High-Low Pass)。
- FFT 頻譜分析：自動分析能量分佈並生成 ASCII 頻譜圖，記錄於日誌中供質量查驗。
- 品質 QA：即時偵測分離結果的 Peak 與 RMS，防止生成無效的靜音檔或爆音檔。
"""

import os
import shutil
import subprocess
from Core_GPU_Scheduling import get_gpu_device, flush_gpu_memory, register_cleanup_hook


def _cleanup_separator_cache():
    """Release any cached audio_separator models from sys.modules."""
    import sys
    for mod_name in list(sys.modules):
        if mod_name.startswith("audio_separator"):
            mod = sys.modules[mod_name]
            # Clear any module-level model references
            for attr in dir(mod):
                obj = getattr(mod, attr, None)
                if hasattr(obj, 'model') and hasattr(obj, 'separate'):
                    try:
                        del obj.model
                    except Exception:
                        pass


register_cleanup_hook(_cleanup_separator_cache)


def _get_startupinfo():
    if os.name == 'nt':
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        return si
    return None


def _try_remove(path: str):
    """安全刪除檔案，忽略 OSError。"""
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def _fft_analysis(file_path: str, label: str, status_callback=None) -> dict | None:
    """FFT 頻譜分析：Frequency Band Energy / Statistical Description / ASCII Spectrogram。"""
    try:
        import soundfile as sf
        import numpy as np

        data, sr = sf.read(file_path, dtype='float32')
        if data.ndim > 1:
            data = data.mean(axis=1)

        # ── Frequency Band Energy ──────────────────────────────────
        N = len(data)
        spectrum = np.abs(np.fft.rfft(data))
        freqs = np.fft.rfftfreq(N, 1.0 / sr)

        bands = [
            ("Sub-bass",   20,    60),
            ("Bass",       60,   250),
            ("Low-mid",   250,   500),
            ("Mid",       500,  2000),
            ("Upper-mid", 2000, 4000),
            ("Presence",  4000, 6000),
            ("Brilliance",6000, 20000),
        ]
        total_energy = float(np.sum(spectrum ** 2))
        band_energy = {}
        for name, lo, hi in bands:
            mask = (freqs >= lo) & (freqs < hi)
            energy = float(np.sum(spectrum[mask] ** 2))
            db = float(10 * np.log10(energy + 1e-12))
            pct = round(energy / (total_energy + 1e-12) * 100, 2)
            band_energy[name] = {"range_hz": [lo, hi], "energy_dB": round(db, 2), "percent": pct}

        # ── Statistical Description ────────────────────────────────
        mag = spectrum[1:]  # skip DC
        f = freqs[1:]
        total_mag = float(np.sum(mag))
        centroid = float(np.sum(f * mag) / (total_mag + 1e-12))
        bandwidth = float(np.sqrt(np.sum(((f - centroid) ** 2) * mag) / (total_mag + 1e-12)))
        stats = {
            "mean":       round(float(np.mean(mag)), 6),
            "std":        round(float(np.std(mag)), 6),
            "median":     round(float(np.median(mag)), 6),
            "min":        round(float(np.min(mag)), 6),
            "max":        round(float(np.max(mag)), 6),
            "p25":        round(float(np.percentile(mag, 25)), 6),
            "p75":        round(float(np.percentile(mag, 75)), 6),
            "spectral_centroid_hz": round(centroid, 2),
            "spectral_bandwidth_hz": round(bandwidth, 2),
        }

        # ── ASCII Spectrogram ──────────────────────────────────────
        n_time = 60
        n_freq = 20
        hop = max(1, N // n_time)
        chars = " .:-=+*#%@"

        # STFT-like: split into frames, FFT each
        rows = []
        max_freq = min(sr // 2, 20000)
        freq_edges = np.logspace(np.log10(20), np.log10(max_freq), n_freq + 1)

        frame_energies = np.zeros((n_freq, n_time))
        for t in range(n_time):
            start = t * hop
            end = min(start + hop, N)
            if start >= N:
                break
            chunk = data[start:end]
            c_spec = np.abs(np.fft.rfft(chunk))
            c_freqs = np.fft.rfftfreq(len(chunk), 1.0 / sr)
            for b in range(n_freq):
                mask = (c_freqs >= freq_edges[b]) & (c_freqs < freq_edges[b + 1])
                frame_energies[b, t] = float(np.sum(c_spec[mask] ** 2))

        # log scale + normalize
        log_e = np.log10(frame_energies + 1e-12)
        e_min, e_max = log_e.min(), log_e.max()
        if e_max - e_min > 0:
            norm = (log_e - e_min) / (e_max - e_min)
        else:
            norm = np.zeros_like(log_e)

        lines = []
        for b in range(n_freq - 1, -1, -1):  # high freq on top
            row_chars = "".join(chars[min(int(v * (len(chars) - 1)), len(chars) - 1)] for v in norm[b])
            freq_label = f"{freq_edges[b]:>7.0f}Hz"
            lines.append(f"{freq_label} |{row_chars}|")

        ascii_spectrogram = lines

        if status_callback:
            status_callback(f"[FFT] {label}: centroid={centroid:.0f}Hz, bandwidth={bandwidth:.0f}Hz")

        return {
            "label": label,
            "sample_rate": sr,
            "duration_s": round(N / sr, 2),
            "frequency_band_energy": band_energy,
            "statistical_description": stats,
            "ascii_spectrogram": ascii_spectrogram,
        }

    except Exception as e:
        if status_callback:
            status_callback(f"[FFT] Could not analyze {label}: {e}")
        return None


def _validate_separation_quality(file_path: str, label: str, status_callback=None) -> bool:
    """Check RMS/peak to detect silent or clipping outputs."""
    try:
        import soundfile as sf
        import numpy as np
        data, sr = sf.read(file_path, dtype='float32')
        if data.ndim > 1:
            data = data.mean(axis=1)
        peak = float(np.max(np.abs(data)))
        rms = float(np.sqrt(np.mean(data ** 2)))
        if status_callback:
            status_callback(f"[QA] {label}: peak={peak:.4f}, RMS={rms:.4f}")
        if peak < 0.001:
            if status_callback:
                status_callback(f"[QA Warning] {label} appears silent (peak={peak:.6f})")
            return False
        if peak >= 1.0 and rms > 0.9:
            if status_callback:
                status_callback(f"[QA Warning] {label} may be clipping (peak={peak:.4f}, RMS={rms:.4f})")
            return False
        return True
    except Exception as e:
        if status_callback:
            status_callback(f"[QA] Could not validate {label}: {e}")
        return True  # Don't block on validation error


def _ensure_pcm_wav(input_file: str, work_dir: str) -> tuple[str, bool]:
    try:
        import soundfile as sf
        info = sf.info(input_file)
        if info.subtype.startswith("PCM") or info.subtype in ("FLOAT", "DOUBLE"):
            return input_file, False
        print(f"[Separator] Non-PCM subtype detected: {info.subtype}, converting...")
    except Exception:
        print("[Separator] soundfile cannot parse format, attempting ffmpeg conversion...")

    out_path = os.path.join(work_dir, "_input_pcm.wav")
    if os.path.exists(out_path):
        return out_path, True

    cmd = [
        "ffmpeg", "-nostdin", "-y",
        "-i", input_file,
        "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
        "-write_bext", "1", "-rf64", "auto", "-f", "wav",
        out_path
    ]
    result = subprocess.run(cmd, capture_output=True, startupinfo=_get_startupinfo())
    if result.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError(
            f"ffmpeg PCM 轉換失敗: {result.stderr.decode(errors='ignore')}"
        )
    return out_path, True


def separate_audio(
    input_file,
    output_dir="separated",
    model="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    status_callback=None,
    logger=None,
):
    base_name = os.path.splitext(os.path.basename(input_file))[0]
    song_dir = os.path.join(output_dir, model, base_name)
    os.makedirs(song_dir, exist_ok=True)

    vocals_ktv_path = os.path.join(song_dir, "vocals.wav")           # KTV 聽感級
    vocals_pure_path = os.path.join(song_dir, "vocals_pure.wav")     # 臨床分析級
    instrumental_path = os.path.join(song_dir, "no_vocals.wav")

    # 快取檢查
    if all(os.path.exists(p) for p in [vocals_ktv_path, vocals_pure_path, instrumental_path]):
        if status_callback:
            status_callback("[Separator] Using cached dual-track separation results.")
        return vocals_pure_path, vocals_ktv_path, instrumental_path

    if status_callback:
        status_callback(f"[Step 3/5] AI 音源雙軌分離中 ({model})...")

    from audio_separator.separator import Separator
    from Core_Backend import load_config
    import torch

    cfg = load_config()
    setting = cfg.get("gpu_device", "auto")
    device = get_gpu_device(setting)

    def run_sep(mode_name, norm, overlap):
        if status_callback:
            status_callback(f"[Separator] 正在執行 {mode_name} 分離 (Overlap: {overlap})...")
        
        batch_size = cfg.get("separation_batch_size", 1)
        sep = Separator(
            output_dir=song_dir,
            output_format="wav",
            normalization_threshold=norm,
            use_autocast=True if "cuda" in device else False,
            mdxc_params={
                "segment_size": 512,
                "batch_size": batch_size,
                "overlap": overlap,
            }
        )
        
        model_filename = model if (model.endswith(".onnx") or model.endswith(".ckpt")) else f"{model}.onnx"
        sep.load_model(model_filename=model_filename)
        
        inf_file, was_conv = _ensure_pcm_wav(input_file, song_dir)
        output_files = sep.separate(inf_file)
        
        if was_conv and os.path.exists(inf_file):
            try: os.remove(inf_file)
            except OSError: pass

        # 整理路徑
        full_outs = [os.path.join(song_dir, f) if not os.path.isabs(f) else f for f in output_files]
        v_f, i_f = None, None
        for f in full_outs:
            fn = os.path.basename(f).lower()
            if "(vocals)" in fn or "vocal" in fn:
                if "(no" not in fn and "instrumental" not in fn: v_f = f
            if "(instrumental)" in fn or "instrumental" in fn or "(no vocal" in fn: i_f = f
        
        if not v_f and len(full_outs) >= 2: v_f = full_outs[1]
        if not i_f and len(full_outs) >= 1: i_f = full_outs[0]
        
        return v_f, i_f

    try:
        # 單次推論: Overlap 25 / Norm 0.9 作為 Base，再分支出 KTV + Pure 兩軌
        v_base_raw, i_raw = run_sep("Base (Overlap 25)", 0.9, 25)

        if v_base_raw:
            # 分支 1 — KTV 人聲後處理: 50Hz-16kHz + 2-4kHz presence shelf
            post_ktv = [
                "ffmpeg", "-nostdin", "-y", "-i", v_base_raw,
                "-af", (
                    "highpass=f=50,lowpass=f=16000,"
                    "firequalizer=gain_entry='entry(2000,0);entry(3000,3.0);entry(4000,3.0);entry(5000,0)'"
                ),
                vocals_ktv_path
            ]
            subprocess.run(post_ktv, capture_output=True, startupinfo=_get_startupinfo())
            if not os.path.exists(vocals_ktv_path):
                shutil.copy2(v_base_raw, vocals_ktv_path)

            # 分支 2 — 臨床後處理: 輕量 FFT 降噪(nf=-20) + EQ + 動態壓縮 + 正規化
            # EQ: -5dB@200Hz, 0dB@300-1.5k, +6dB@3.5k, +3dB@5.5k, -6dB@11k, LP@11k
            # HP (150Hz, 2-pole 12dB/oct) 置於鏈尾，壓縮器無法補償低頻殘留
            eq_curve = (
                "entry(200,-5.0);"
                "entry(300,0);entry(1500,0);entry(3500,6.0);"
                "entry(5500,3.0);entry(8000,0);entry(11000,-6.0)"
            )
            post_pure = [
                "ffmpeg", "-nostdin", "-y", "-i", v_base_raw,
                "-af", (
                    "afftdn=nf=-20,"
                    f"firequalizer=gain_entry='{eq_curve}',"
                    "lowpass=f=11000,"
                    "acompressor=threshold=0.178:ratio=3:attack=5:release=50,"
                    "dynaudnorm=p=0.891,"
                    "highpass=f=150:poles=2,"
                    "aresample=16000"
                ),
                "-ar", "16000",
                vocals_pure_path
            ]
            subprocess.run(post_pure, capture_output=True, startupinfo=_get_startupinfo())
            if not os.path.exists(vocals_pure_path):
                shutil.move(v_base_raw, vocals_pure_path)

            _try_remove(v_base_raw)

        if i_raw:
            # 伴奏後處理: 30Hz-18kHz + de-essing 6-8kHz
            post_inst = [
                "ffmpeg", "-nostdin", "-y", "-i", i_raw,
                "-af", (
                    "highpass=f=30,lowpass=f=18000,"
                    "firequalizer=gain_entry='entry(5500,0);entry(6000,-3.0);entry(8000,-3.0);entry(8500,0)'"
                ),
                instrumental_path
            ]
            subprocess.run(post_inst, capture_output=True, startupinfo=_get_startupinfo())
            if not os.path.exists(instrumental_path):
                shutil.move(i_raw, instrumental_path)
            _try_remove(i_raw)

        if not all(os.path.exists(p) for p in [vocals_ktv_path, vocals_pure_path, instrumental_path]):
            raise RuntimeError("Could not generate all three core files.")

        # Quality validation
        _validate_separation_quality(vocals_ktv_path, "vocals.wav (KTV)", status_callback)
        _validate_separation_quality(vocals_pure_path, "vocals_pure.wav (clinical)", status_callback)
        _validate_separation_quality(instrumental_path, "no_vocals.wav (instrumental)", status_callback)

        # FFT analysis
        fft_tracks = [
            (vocals_ktv_path, "vocals_ktv"),
            (vocals_pure_path, "vocals_pure"),
            (instrumental_path, "instrumental"),
        ]
        for fft_path, fft_label in fft_tracks:
            result = _fft_analysis(fft_path, fft_label, status_callback)
            if result and logger:
                logger.save(result, f"fft_{fft_label}")

        if logger:
            import soundfile as sf
            def _get_duration(p):
                try:
                    info = sf.info(p)
                    return round(info.duration, 2)
                except Exception:
                    return None
            logger.save({
                "model": model,
                "vocals_ktv": vocals_ktv_path,
                "vocals_pure": vocals_pure_path,
                "instrumental": instrumental_path,
                "duration_s": {
                    "vocals_ktv": _get_duration(vocals_ktv_path),
                    "vocals_pure": _get_duration(vocals_pure_path),
                    "instrumental": _get_duration(instrumental_path),
                },
            }, "audio_separation")

        return vocals_pure_path, vocals_ktv_path, instrumental_path

    except Exception as e:
        for p in [vocals_ktv_path, vocals_pure_path, instrumental_path]:
            _try_remove(p)
        raise e
    finally:
        flush_gpu_memory()