

from __future__ import annotations

import wave
import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
# Audio I/O Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _load_audio_wav(path: str) -> tuple[np.ndarray, int]:
    """從 WAV 讀取 float32 音訊，回傳 (audio_f32, sample_rate)。"""
    with wave.open(path, 'rb') as wf:
        sr    = wf.getframerate()
        n_ch  = wf.getnchannels()
        sw    = wf.getsampwidth()
        raw   = wf.readframes(wf.getnframes())
    dtype = np.int16 if sw == 2 else np.int32
    audio = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    audio /= float(2 ** (8 * sw - 1))
    if n_ch > 1:
        audio = audio.reshape(-1, n_ch).mean(axis=1)
    return audio, sr


def _resample_to_16k(audio: np.ndarray, src_sr: int) -> np.ndarray:
    """簡易重採樣到 16000 Hz（整數比例時用 reshape mean，其他用 librosa）。"""
    if src_sr == 16000:
        return audio
    try:
        import librosa
        return librosa.resample(audio, orig_sr=src_sr, target_sr=16000)
    except ImportError:
        # 整數下採樣 fallback
        ratio = src_sr // 16000
        if ratio >= 2:
            return audio[::ratio]
        return audio


def get_audio_duration_s(path: str) -> float:
    """取得 WAV 總時長（秒）。"""
    try:
        with wave.open(path, 'rb') as wf:
            return wf.getnframes() / wf.getframerate()
    except Exception:
        return 0.0


# ══════════════════════════════════════════════════════════════════════════════
# Energy-based VAD (逐幀 RMS)
# ══════════════════════════════════════════════════════════════════════════════

def _compute_energy_scores(
    audio: np.ndarray,
    sr: int,
    frame_ms: int = 30,
) -> np.ndarray:
    """
    計算逐幀 RMS 能量，正規化至 [0, 1]。
    回傳形狀：(n_frames,)。
    """
    frame_size = max(1, int(sr * frame_ms / 1000))
    n_frames   = max(1, len(audio) // frame_size)
    energy = np.array([
        np.sqrt(np.mean(audio[i * frame_size:(i + 1) * frame_size] ** 2))
        for i in range(n_frames)
    ], dtype=np.float32)
    peak = energy.max()
    if peak > 0:
        energy /= peak
    return energy


# ══════════════════════════════════════════════════════════════════════════════
# Spectral Flux VAD (連續幀頻譜差值)
# ══════════════════════════════════════════════════════════════════════════════

def _compute_spectral_flux_scores(
    audio: np.ndarray,
    sr: int,
    frame_ms: int = 30,
) -> np.ndarray:
    """
    利用 librosa STFT 計算 Spectral Flux，正規化至 [0, 1]。
    Spectral Flux = 連續幀頻譜幅度的正差值總和（Superflux-like）。
    比純 RMS 對人聲更敏感，能捕捉持音的微弱頻率變化。

    失敗時 fallback 為全零陣列（長度由 energy_scores 對齊）。
    """
    n_frames = max(1, len(audio) // max(1, int(sr * frame_ms / 1000)))
    try:
        import librosa
        hop_length = max(1, int(sr * frame_ms / 1000))
        # 使用 mel-spectrogram 以貼近人耳感知（superflux 方法的核心）
        S = librosa.feature.melspectrogram(
            y=audio, sr=sr,
            n_fft=2048, hop_length=hop_length,
            n_mels=128, fmin=80, fmax=8000,
        )
        S_db = librosa.power_to_db(S, ref=np.max)
        # 正差值：只計算頻譜「增強」方向（onset / 攻擊）
        flux = np.maximum(0.0, np.diff(S_db, axis=1)).sum(axis=0)
        # Pad 讓長度對齊 n_frames
        if len(flux) < n_frames:
            flux = np.pad(flux, (0, n_frames - len(flux)))
        else:
            flux = flux[:n_frames]
        peak = flux.max()
        if peak > 0:
            flux = flux / peak
        return flux.astype(np.float32)
    except Exception:
        return np.zeros(n_frames, dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# Silero VAD — 逐幀機率 (per-frame probability)
# ══════════════════════════════════════════════════════════════════════════════

def _get_silero_frame_probs(
    audio_16k: np.ndarray,
    vad_threshold: float = 0.3,
) -> np.ndarray | None:
    """
    呼叫 Silero VAD，回傳逐 32ms 窗口的語音機率陣列 [0, 1]。
    失敗時回傳 None（讓 fuse 層跳過）。

    window_size = 512 samples @ 16000 Hz = 32ms
    """
    try:
        import torch
        model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            trust_repo=True,
            verbose=False,
        )
        model.eval()

        WINDOW = 512  # 32ms @ 16 kHz
        tensor_audio = torch.from_numpy(audio_16k).float()

        probs = []
        for i in range(0, len(tensor_audio), WINDOW):
            chunk = tensor_audio[i:i + WINDOW]
            if len(chunk) < WINDOW:
                chunk = torch.nn.functional.pad(chunk, (0, WINDOW - len(chunk)))
            with torch.no_grad():
                p = model(chunk.unsqueeze(0), 16000).item()
            probs.append(float(p))

        del model
        try:
            from Core_GPU_Scheduling import flush_gpu_memory
            flush_gpu_memory()
        except Exception:
            pass

        return np.array(probs, dtype=np.float32)

    except Exception:
        return None



# ══════════════════════════════════════════════════════════════════════════════
# Score Fusion → Binary Regions
# ══════════════════════════════════════════════════════════════════════════════

def _fuse_scores_to_regions(
    energy_scores:  np.ndarray,
    flux_scores:    np.ndarray,
    silero_probs:   np.ndarray | None,
    frame_ms:       int,
    threshold:      float  = 0.25,
    min_speech_ms:  int    = 400,
    min_silence_ms: int    = 1000,
) -> list[tuple[int, int]]:
    """
    【Silero 絕對優先融合策略】

    - Silero 成功載入 → combined = silero_probs（純 AI 判斷，排除大鼓等物理雜訊）
    - Silero 載入失敗 → combined = max(energy_scores, flux_scores)（物理 fallback）

    閾值化 → 合併短靜音 → 過濾短區間 → 安全氣囊 padding → 回傳 [(start_ms, end_ms), ...]

    【間距合併語義】
      Gap < min_silence_ms (預設 1000ms) → 換氣 / 緊湊歌詞 → 填滿，保留宏觀區塊
      Gap >= min_silence_ms              → 真正間奏 → 保留斷點，切成獨立區塊
    """
    n = len(energy_scores)

    # ── [AI 優先策略] ─────────────────────────────────────────────────
    # Silero 成功載入 → 純 AI 判斷（排除大鼓等物理雜訊）
    # Silero 載入失敗 → Fallback 到物理特徵 (Energy/Flux)
    if silero_probs is not None:
        sp = silero_probs
        # Silero 窗口 32ms，energy/flux 幀長 frame_ms(=30ms)，做時間軸對齊以防不配
        if len(sp) != n:
            ratio = n / max(len(sp), 1)
            indices = np.clip((np.arange(n) / ratio).astype(int), 0, len(sp) - 1)
            sp = sp[indices]
        combined = sp
    else:
        # Fallback：Silero 載入失敗，才退而求其次使用物理特徵
        fx = flux_scores[:n] if len(flux_scores) >= n else np.pad(flux_scores, (0, n - len(flux_scores)))
        en = energy_scores[:n] if len(energy_scores) >= n else np.pad(energy_scores, (0, n - len(energy_scores)))
        combined = np.maximum(en, fx)

    is_active = combined >= threshold

    # ── 合併短靜音（宏觀區塊整合）──────────────────────────────────────
    # Gap < min_silence_ms → 換氣/緊湊歌詞 → 填滿（保持同一宏觀唱段）
    # Gap >= min_silence_ms → 真正間奏 → 保留斷點（切成兩段）
    min_gap_frames = max(1, min_silence_ms // frame_ms)
    gap_start = -1

    for i in range(n):
        if not is_active[i]:
            if gap_start == -1:
                gap_start = i          # 開始計算靜音長度
        else:
            if gap_start != -1:
                gap_len = i - gap_start
                if gap_len < min_gap_frames:
                    # 情況 A：Gap < min_silence_ms → 填滿（換氣，前後句融合）
                    is_active[gap_start:i] = True
                # 情況 B：Gap >= min_silence_ms → 保留斷點（真正的間奏）
                gap_start = -1

    # ── 提取連續區間 ────────────────────────────────────────────────────
    min_region_frames = max(1, min_speech_ms // frame_ms)
    raw_regions: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if is_active[i]:
            j = i
            while j < n and is_active[j]:
                j += 1
            if j - i >= min_region_frames:
                raw_regions.append((i * frame_ms, j * frame_ms))
            i = j
        else:
            i += 1

    # ── 安全氣囊 Padding（前 -400ms / 後 +2000ms）───────────────────────
    # 前端 400ms：保護子音攻擊/氣音，保守值
    # 後端 2000ms：保護尾音延音（如「走」字等長母音），Silero 常在尾音衰減期就提早截斷
    start_pad_ms = 400
    end_pad_ms   = 2000
    regions: list[tuple[int, int]] = []
    for s, e in raw_regions:
        new_s = max(0, s - start_pad_ms)
        new_e = e + end_pad_ms
        if regions and new_s <= regions[-1][1]:
            # 重疊 → 合併成更大的宏觀區塊
            regions[-1] = (regions[-1][0], max(regions[-1][1], new_e))
        else:
            regions.append((new_s, new_e))

    return regions



# ══════════════════════════════════════════════════════════════════════════════
# Public API — Singing Region Detection
# ══════════════════════════════════════════════════════════════════════════════

def detect_singing_regions(
    vocals_path: str,
    vad_threshold: float = 0.25,
    min_speech_ms: int   = 400,
    min_silence_ms: int  = 1000,
    frame_ms: int        = 30,
    log_fn=None,
    logger=None,
) -> list[tuple[int, int]]:
    """
    【宏觀唱段偵測】Silero 優先 VAD。

    目標：切出「一大段連續演唱的區域」供 WhisperX 分段處理，
    不負責逐句分割（那是文本 (VAD) 標籤的工作）。

    Silero 成功 → 純 AI 判斷人聲機率
    Silero 失敗 → Energy + Spectral Flux fallback

    min_silence_ms=1000：< 1s 的靜音視為換氣，填滿保持連續；
                         >= 1s 才認定為真正間奏並切斷。
    建議從 LANG_PARAMS['min_silence_ms'] 傳入以覆蓋此預設值。

    回傳 [(start_ms, end_ms), ...] 宏觀唱段清單（含 ±400ms padding）。
    """
    def log(msg):
        if log_fn:
            log_fn(msg)

    try:
        raw_audio, src_sr = _load_audio_wav(vocals_path)
    except Exception as e:
        log(f"[VAD] Audio load failed: {e}")
        return []

    audio_16k = _resample_to_16k(raw_audio, src_sr)

    # ── 1. Energy scores
    log("[VAD] Computing energy scores...")
    energy_scores = _compute_energy_scores(audio_16k, 16000, frame_ms)

    # ── 2. Spectral Flux scores
    log("[VAD] Computing spectral flux (superflux)...")
    flux_scores = _compute_spectral_flux_scores(audio_16k, 16000, frame_ms)

    # ── 3. Silero per-frame probs (optional)
    log("[VAD] Running Silero VAD (priority mode)...")
    silero_probs = _get_silero_frame_probs(audio_16k, vad_threshold)
    if silero_probs is None:
        log("[VAD] Silero unavailable → fallback: Energy+Flux only")

    # ── 4. Fuse
    regions = _fuse_scores_to_regions(
        energy_scores, flux_scores, silero_probs,
        frame_ms=frame_ms,
        threshold=vad_threshold,
        min_speech_ms=min_speech_ms,
        min_silence_ms=min_silence_ms,
    )

    log(f"[VAD] Found {len(regions)} singing region(s)")
    if logger:
        logger.save({"singing_regions": regions}, "vad_engine")
    return regions


def detect_interlude_candidates(
    singing_regions: list[tuple[int, int]],
    audio_duration_ms: int,
    interlude_threshold_ms: int = 6000,
) -> list[tuple[int, int]]:
    """
    從人聲區間清單推斷間奏候補。

    Rules:
    - 人聲區間之間的空隙 > interlude_threshold_ms → 間奏
    - 第一個人聲起點前 > interlude_threshold_ms → 前奏間奏
    """
    candidates: list[tuple[int, int]] = []
    if not singing_regions:
        return candidates

    # 前奏
    if singing_regions[0][0] >= interlude_threshold_ms:
        candidates.append((0, singing_regions[0][0]))

    # 中間間奏
    for i in range(1, len(singing_regions)):
        gap_s = singing_regions[i - 1][1]
        gap_e = singing_regions[i][0]
        if gap_e - gap_s >= interlude_threshold_ms:
            candidates.append((gap_s, gap_e))

    return candidates


# ══════════════════════════════════════════════════════════════════════════════
# Beat Grid Detection (madmom)
# ══════════════════════════════════════════════════════════════════════════════

def detect_beat_grid(
    audio_path: str,
    log_fn=None,
    logger=None,
) -> list[int]:
    """
    使用 madmom RNNBeatProcessor 做節拍追蹤。
    回傳排序好的 beat 時間點清單 [beat_ms, ...]。

    失敗時回傳空清單（呼叫端應跳過 beat-aware alignment）。

    Dependencies: madmom (pip install madmom)
    """
    def log(msg):
        if log_fn:
            log_fn(msg)

    try:
        import madmom
        proc = madmom.features.beats.RNNBeatProcessor()
        beat_times = proc(audio_path)  # numpy array, seconds
        beat_ms = sorted(int(round(t * 1000)) for t in beat_times)
        log(f"[Beat] Detected {len(beat_ms)} beats")
        if logger:
            logger.save({"beat_grid_ms": beat_ms}, "beat_grid")
        return beat_ms
    except ImportError:
        log("[Beat] madmom not installed, beat-aware alignment disabled")
        return []
    except Exception as e:
        log(f"[Beat] Beat detection failed: {e}")
        return []


def snap_times_to_beats(
    char_start_ms: int,
    beat_grid_ms: list[int],
    snap_window_ms: int = 60,
) -> int:
    """
    將字元起始時間吸附到最近的 beat 時間點（若在 snap_window_ms 內）。
    不在窗口內則原樣回傳。
    """
    if not beat_grid_ms:
        return char_start_ms

    diffs = [abs(char_start_ms - b) for b in beat_grid_ms]
    min_diff = min(diffs)
    if min_diff <= snap_window_ms:
        return beat_grid_ms[diffs.index(min_diff)]
    return char_start_ms


# ══════════════════════════════════════════════════════════════════════════════
# Utilities
# ══════════════════════════════════════════════════════════════════════════════

def detect_breath_gaps(
    vocals_path: str,
    singing_regions: list[tuple[int, int]],
    min_silence_ms: int = 200,
    frame_ms: int = 20,
) -> list[tuple[int, int]]:
    """
    RMS 能量閾值法偵測演唱區間內的換氣靜音段落。
    比 Silero VAD 更敏感，能捕捉 150-400ms 的短暫換氣停頓。

    threshold = median_in_singing_energy × 0.12
    （典型演唱幀能量的 12%：換氣時能量通常 < 5%，靜音時 ≈ 0%）

    Returns [(gap_start_ms, gap_end_ms), ...] within singing_regions.
    """
    try:
        audio, sr = _load_audio_wav(vocals_path)
    except Exception:
        return []

    energy = _compute_energy_scores(audio, sr, frame_ms=frame_ms)
    n_frames = len(energy)

    # Build mask: frames inside any singing region
    in_singing = np.zeros(n_frames, dtype=bool)
    for rs, re in singing_regions:
        fi_s = max(0, int(rs / frame_ms))
        fi_e = min(n_frames, int(re / frame_ms) + 1)
        in_singing[fi_s:fi_e] = True

    singing_energy = energy[in_singing]
    if len(singing_energy) == 0:
        return []

    # Adaptive: 12% of median singing energy (robust to loud/quiet recordings)
    threshold = float(np.median(singing_energy)) * 0.12
    threshold = max(threshold, 0.005)   # floor at 0.5% of peak

    is_breath = (energy < threshold) & in_singing

    # Convert frame runs to time segments >= min_silence_ms
    min_frames = max(1, min_silence_ms // frame_ms)
    breath_gaps: list[tuple[int, int]] = []
    in_gap = False
    gap_start_f = 0

    for i in range(n_frames):
        if is_breath[i] and not in_gap:
            in_gap, gap_start_f = True, i
        elif not is_breath[i] and in_gap:
            in_gap = False
            if i - gap_start_f >= min_frames:
                gs_ms = gap_start_f * frame_ms
                ge_ms = i * frame_ms
                for rs, re in singing_regions:
                    if rs <= gs_ms and ge_ms <= re:
                        breath_gaps.append((gs_ms, ge_ms))
                        break

    # Handle trailing gap
    if in_gap and n_frames - gap_start_f >= min_frames:
        gs_ms = gap_start_f * frame_ms
        ge_ms = n_frames * frame_ms
        for rs, re in singing_regions:
            if rs <= gs_ms and ge_ms <= re:
                breath_gaps.append((gs_ms, ge_ms))
                break

    return breath_gaps


def is_in_singing(ms: int, singing_regions: list[tuple[int, int]]) -> bool:
    """判斷時間點 ms 是否落在任一人聲區間內。"""
    for s, e in singing_regions:
        if s <= ms <= e:
            return True
    return False
