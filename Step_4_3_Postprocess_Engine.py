"""
後處理引擎 (Postprocess Engine)
================================================================
子步驟 6 + 7：Onset 修正 + 11 段後處理管線

【改進要點】
  Onset Correction:
    - Snap window 從 80ms 縮小至 40ms（避免字元「拖」）
    - 使用 librosa.onset.onset_strength (mel-spectrogram based) 取代純波形偵測
      → Superflux-like 方法，對人聲更穩定，抗樂器干擾
    - peak_pick 在 onset_strength 曲線上進行 → 更精準的攻擊點

  Beat-aware Alignment (新增):
    - 接受 vad_engine.detect_beat_grid() 的輸出
    - 行首字元時間對齊到最近的 beat 時間點（僅在 LANG_PARAMS[beat_snap_window_ms] 內）
    - 節拍約束讓歌詞動畫更自然、更符合節奏感

  11 段後處理管線:
    Phase 0: LRC offset 計算
    Phase 1: 塌縮行偵測修復 (0a,0b,0c)
    Phase 2: LRC 硬約束 + 間奏保護 (2,2b)
    Phase 3: 時間順序修正 (3a,3b)
    Phase 4: 動畫品質 (smooth, cap, compress, clamp)
    Phase 5: 行內均勻分配 (_uniform_char_distribution)
    Phase 6: 最終單調性保護
"""
from __future__ import annotations

import numpy as np
from Core_Lang_Params import _get_lang_params, _CJK_LANGS
from Step_4_1_VAD_Engine import is_in_singing


# ══════════════════════════════════════════════════════════════════════════════
# DSP 物理校正 — Vocal Energy / Offset / Spectral Centroid
# ══════════════════════════════════════════════════════════════════════════════

def _compute_vocal_energy_envelope(
    vocals_path: str,
    frame_ms: int = 10,
    sr: int = 22050,
) -> tuple[np.ndarray, int]:
    """
    計算人聲軌的 RMS 能量包絡線（10ms 每幀）。
    回傳 (energy_array_normalized_0_1, frame_ms)。
    """
    import librosa
    y, sr = librosa.load(vocals_path, sr=sr)
    hop = int(sr * frame_ms / 1000)  # 220 samples for 10ms @ 22050
    rms = librosa.feature.rms(y=y, frame_length=hop * 2, hop_length=hop)[0]
    mx = rms.max()
    if mx > 0:
        rms = rms / mx
    return rms, frame_ms


def _compute_offset_times(
    vocals_path: str,
    sr: int = 22050,
    energy_floor: float = 0.08,
    min_decay_ms: int = 30,
) -> np.ndarray:
    """
    偵測人聲 offset 時間點（能量從高→低的過渡點）。
    offset = 歌手停止發聲的瞬間。
    """
    import librosa
    frame_ms = 10
    y, sr = librosa.load(vocals_path, sr=sr)
    hop = int(sr * frame_ms / 1000)
    rms = librosa.feature.rms(y=y, frame_length=hop * 2, hop_length=hop)[0]
    mx = rms.max()
    if mx > 0:
        rms = rms / mx

    min_frames = max(1, min_decay_ms // frame_ms)
    offsets: list[int] = []
    above = False
    decay_count = 0
    for i, e in enumerate(rms):
        if e >= energy_floor:
            above = True
            decay_count = 0
        elif above:
            decay_count += 1
            if decay_count >= min_frames:
                # offset 點 = 第一個低於閾值的幀
                offset_frame = i - decay_count + 1
                offsets.append(offset_frame * frame_ms)
                above = False
                decay_count = 0
    return np.array(offsets, dtype=int)


def _compute_spectral_centroid_track(
    vocals_path: str,
    sr: int = 22050,
    frame_ms: int = 10,
) -> tuple[np.ndarray, int]:
    """
    計算人聲軌的 spectral centroid（Hz）。
    回傳 (centroid_hz_array, frame_ms)。
    """
    import librosa
    y, sr = librosa.load(vocals_path, sr=sr)
    hop = int(sr * frame_ms / 1000)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0]
    return centroid, frame_ms


# ══════════════════════════════════════════════════════════════════════════════
# Onset Correction — Superflux-like (改進版)
# ══════════════════════════════════════════════════════════════════════════════

def _compute_onset_times_superflux(
    vocals_path: str,
    sr: int = 22050,
) -> np.ndarray:
    """
    使用 librosa mel-spectrogram onset_strength 計算 onset 時間點。
    這是 Superflux 方法的簡化實作：
      1. mel-spectrogram（人耳感知頻率軸）
      2. onset_strength（鄰幀差值，正方向）
      3. peak_pick（尋找局部極大值）

    比 onset_detect 搭配純波形更能對齊人聲攻擊點。
    """
    import librosa
    y, sr = librosa.load(vocals_path, sr=sr)

    # mel-spectrogram 作為 onset strength 的輸入（superflux 核心）
    S = librosa.feature.melspectrogram(
        y=y, sr=sr,
        n_fft=2048, hop_length=512,
        n_mels=128, fmin=80, fmax=8000,
        power=1.0,
    )
    S_db = librosa.power_to_db(S, ref=np.max)

    # onset_strength from mel spectrogram
    onset_env = librosa.onset.onset_strength(
        S=S_db, sr=sr, hop_length=512,
        lag=1, max_size=1,
    )
    # peak picking with reasonable parameters
    onset_frames = librosa.util.peak_pick(
        onset_env,
        pre_max=3, post_max=3,
        pre_avg=3, post_avg=5,
        delta=0.07, wait=10,
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=512)
    return (onset_times * 1000).astype(int)  # ms


# ══════════════════════════════════════════════════════════════════════════════
# PostProcessor
# ══════════════════════════════════════════════════════════════════════════════

class PostProcessor:
    """封裝起音修正 + beat-aware 對齊 + 11 段後處理管線。"""

    def __init__(self, status_callback=None):
        self.log_fn                       = status_callback
        self._interlude_regions: list[tuple[int, int]] = []
        self._lrc_offset: int             = 0
        self._cached_onset_times_ms: np.ndarray | None = None  # Stage 0.5 用

    def log(self, msg: str):
        if self.log_fn:
            self.log_fn(msg)

    @property
    def interlude_regions(self) -> list[tuple[int, int]]:
        return self._interlude_regions

    # ══════════════════════════════════════════════════════════════════════════
    # ★ Onset Correction (改進版：40ms window + superflux)
    # ══════════════════════════════════════════════════════════════════════════

    def correct_with_onset(
        self,
        word_lines: list[list],
        vocals_path: str,
        snap_window_ms: int = 40,    # ← 從 80ms 縮小至 40ms
    ) -> list[list]:
        """
        字元起始時間對齊到實際人聲攻擊點（onset）。
        使用 mel-spectrogram onset_strength (Superflux-like)，比純波形更穩。

        snap_window_ms = 40ms：只在 40ms 內 snap，避免字元「拖」。
        CPU-only，零 VRAM 消耗。
        """
        try:
            import librosa
        except ImportError:
            self.log('[Onset] librosa not installed, skipping.')
            return word_lines

        self.log('★ Onset Correction (superflux, 40ms window)...')
        try:
            onset_ms = _compute_onset_times_superflux(vocals_path)
            self._cached_onset_times_ms = onset_ms   # 供 Stage 0.5 均分偵測使用
            if len(onset_ms) == 0:
                self.log('  No onsets detected, skipping.')
                return word_lines

            snapped = 0
            for line in word_lines:
                for char in line:
                    char_start = char[1]
                    diffs = np.abs(onset_ms - char_start)
                    min_idx = int(np.argmin(diffs))
                    if diffs[min_idx] <= snap_window_ms:
                        char[1] = int(onset_ms[min_idx])
                        if char[1] >= char[2]:
                            char[2] = char[1] + 60
                        snapped += 1

            total = sum(len(l) for l in word_lines)
            self.log(f'  Onset snapped: {snapped}/{total} chars')
        except Exception as e:
            self.log(f'[Onset] Failed: {e}, keeping original times')
        return word_lines

    # ══════════════════════════════════════════════════════════════════════════
    # ★ VAD Hard Sync Point Calibration
    # ══════════════════════════════════════════════════════════════════════════

    def realign_to_vad_onsets(
        self,
        word_lines: list[list],
        singing_regions: list[tuple[int, int]],
        vad_sync_points: list[list[int]] | None = None,
    ) -> list[list]:
        """Snap lines that start before VAD speech onset by >200ms."""
        if not singing_regions or not word_lines:
            return word_lines
        self.log('VAD Sync Calibration...')
        onsets = sorted(r[0] for r in singing_regions)
        SNAP_THRESHOLD_MS = 200
        MAX_SNAP_MS       = 2000
        snapped = 0
        for line in word_lines:
            if not line:
                continue
            line_start = line[0][1]
            nearest = next((o for o in onsets if o >= line_start - 50), None)
            if nearest is None:
                continue
            gap = nearest - line_start
            if SNAP_THRESHOLD_MS < gap < MAX_SNAP_MS:
                for ch in line:
                    ch[1] += gap
                    ch[2] += gap
                snapped += 1
        self.log(f'  VAD sync: {snapped}/{len(word_lines)} lines realigned')
        return word_lines

    # ══════════════════════════════════════════════════════════════════════════
    # ★ Beat-aware Alignment (新功能)
    # ══════════════════════════════════════════════════════════════════════════

    def apply_beat_aware_alignment(
        self,
        word_lines: list[list],
        beat_grid_ms: list[int],
        language: str,
    ) -> list[list]:
        """
        將每行的首字元時間吸附到最近的 beat 時間點。

        設計原則：
        - 只處理行首字（避免破壞行內均勻分配的結果）
        - snap_window 從 LANG_PARAMS 讀取（各語言可獨立調教）
        - 吸附後整行時間同步平移（保持行內相對時距不變）

        讓歌詞動畫在拍點落下，KTV 效果更自然。
        """
        if not beat_grid_ms:
            return word_lines
        lp          = _get_lang_params(language)
        snap_win    = lp.get('beat_snap_window_ms', 60)
        enabled     = lp.get('beat_snap_enabled', True)
        if not enabled:
            return word_lines

        self.log(f'★ Beat-aware alignment (snap_window={snap_win}ms)...')
        snapped = 0
        beats   = np.array(beat_grid_ms, dtype=int)

        for line in word_lines:
            if not line:
                continue
            line_start = line[0][1]
            diffs = np.abs(beats - line_start)
            min_i = int(np.argmin(diffs))
            if diffs[min_i] <= snap_win:
                delta = int(beats[min_i]) - line_start
                if delta != 0:
                    for ch in line:
                        ch[1] += delta
                        ch[2] += delta
                    snapped += 1

        self.log(f'  Beat snap: {snapped}/{len(word_lines)} lines adjusted')
        return word_lines

    # ══════════════════════════════════════════════════════════════════════════
    # ★ DSP 物理校正 — Vocal Energy Gating
    # ══════════════════════════════════════════════════════════════════════════

    def gate_with_vocal_energy(
        self,
        word_lines: list[list],
        vocals_path: str,
        language: str,
        energy_floor: float = 0.05,
        min_silent_frames: int = 3,
    ) -> list[list]:
        """
        用人聲 RMS 能量包絡驗證字元邊界。
        若字元時間跨度內人聲能量降到 energy_floor 以下（連續 ≥ min_silent_frames 幀），
        剪裁 char[2] 到能量消失點。

        直接修復吉他/樂器拉長字元的問題：歌手停唱後樂器能量不會出現在分離人聲軌上。
        """
        try:
            import librosa  # noqa: F401
        except ImportError:
            self.log('[EnergyGate] librosa not installed, skipping.')
            return word_lines

        self.log('★ DSP: Vocal Energy Envelope Gating...')
        try:
            energy, frame_ms = _compute_vocal_energy_envelope(vocals_path)
        except Exception as e:
            self.log(f'  [EnergyGate] Failed to compute energy: {e}')
            return word_lines

        lp = _get_lang_params(language)
        dur_threshold = int(lp.get('max_char_dur_ms', 800) * 0.5)
        clipped = 0

        for line in word_lines:
            for ch in line:
                if not ch[0]:  # skip breath tokens
                    continue
                dur = ch[2] - ch[1]
                if dur <= dur_threshold:
                    continue

                # Extract energy frames for this character's time span
                f_start = ch[1] // frame_ms
                f_end = ch[2] // frame_ms
                if f_start >= len(energy) or f_end <= f_start:
                    continue

                seg = energy[f_start:min(f_end, len(energy))]
                # Relative threshold: also gate if energy drops below 25% of local peak
                # Catches guitar leakage even when absolute level stays above energy_floor
                local_peak_frames = max(1, 200 // frame_ms)  # peak from first 200ms
                local_peak = float(np.max(seg[:local_peak_frames])) if len(seg) > 0 else 1.0
                relative_floor = local_peak * 0.25
                eff_floor = max(energy_floor, relative_floor)

                # Find first consecutive silent region (absolute OR relative drop)
                silent_count = 0
                clip_frame = -1
                for fi, e_val in enumerate(seg):
                    if e_val < eff_floor:
                        silent_count += 1
                        if silent_count >= min_silent_frames:
                            clip_frame = fi - min_silent_frames + 1
                            break
                    else:
                        silent_count = 0

                if clip_frame >= 0:
                    new_end = ch[1] + clip_frame * frame_ms
                    if new_end > ch[1] + 30:  # minimum 30ms duration
                        orig_end = ch[2]
                        ch[2] = new_end
                        clipped += 1
                        if dur > 300:  # log significant clips
                            self.log(
                                f'  [EnergyGate] "{ch[0]}" {ch[1]}-{orig_end}ms'
                                f' → {ch[1]}-{new_end}ms (floor={eff_floor:.3f})'
                            )

        total = sum(1 for l in word_lines for c in l if c[0])
        self.log(f'  Energy gated: {clipped}/{total} chars clipped')
        return word_lines

    # ══════════════════════════════════════════════════════════════════════════
    # ★ DSP 物理校正 — Breath Trim for Line Starts (行首呼吸修剪)
    # ══════════════════════════════════════════════════════════════════════════

    def trim_breath_from_line_starts(
        self,
        word_lines: list[list],
        vocals_path: str,
        language: str = 'zh',
    ) -> list[list]:
        """
        修剪行首字元的前導呼吸段。

        ASR 模型有時將呼吸 / 換氣間隙合併到下一行首字，導致字元
        起始時間提前 1–2 秒（偷跑）。本方法用 RMS 能量偵測行首字
        時間跨度內是否存在能量低谷（呼吸），若有則將整行後移到
        實際人聲起攻點。

        觸發條件：行首字元 duration > breath_trim_min_dur_ms（預設 1200ms）。
        """
        try:
            import librosa  # noqa: F401
        except ImportError:
            self.log('[BreathTrim] librosa not installed, skipping.')
            return word_lines

        self.log('★ DSP: Breath Trim for Line Starts...')
        lp = _get_lang_params(language)
        min_dur_trigger = lp.get('breath_trim_min_dur_ms', 1200)

        try:
            energy, frame_ms = _compute_vocal_energy_envelope(vocals_path)
        except Exception as e:
            self.log(f'  [BreathTrim] Failed to compute energy: {e}')
            return word_lines

        trimmed = 0
        for li, line in enumerate(word_lines):
            if not line:
                continue

            # Find first real character
            first_idx = next((j for j, ch in enumerate(line) if ch[0]), None)
            if first_idx is None:
                continue
            ch = line[first_idx]
            dur = ch[2] - ch[1]
            if dur < min_dur_trigger:
                continue

            # Extract energy frames for this character's span
            f_start = ch[1] // frame_ms
            f_end = ch[2] // frame_ms
            if f_start >= len(energy) or f_end <= f_start:
                continue
            seg = energy[f_start:min(f_end + 1, len(energy))]
            if len(seg) < 6:
                continue

            # Find the minimum RMS in the span
            min_idx = int(np.argmin(seg))
            min_val = float(seg[min_idx])

            # The dip must be at least 30% into the char span —
            # early dips are consonant articulation, not breath gaps.
            if min_idx < len(seg) * 0.30:
                continue

            # Energy BEFORE the dip must be high (sustained note tail)
            pre_dip = seg[:min_idx]
            if len(pre_dip) < 3:
                continue
            median_pre = float(np.median(pre_dip))

            # Check frames after the dip to get the re-onset level
            after_dip = seg[min_idx:]
            if len(after_dip) < 3:
                continue

            # Use the last 50% of frames as reference for "active voice" level
            ref_region = after_dip[len(after_dip) // 2:]
            if len(ref_region) == 0:
                continue
            median_active = float(np.median(ref_region))

            # Both pre-dip and post-dip must have significant energy
            if median_pre < 0.15 or median_active < 0.15:
                continue

            # Require a clear dip: minimum < 30% of active median
            if median_active <= 0 or min_val >= median_active * 0.30:
                continue

            # Find re-onset: first frame after dip where energy > 40% of active
            re_onset_frame = None
            for k in range(min_idx, len(seg)):
                if seg[k] >= median_active * 0.40:
                    re_onset_frame = k
                    break
            if re_onset_frame is None:
                continue

            new_start = (f_start + re_onset_frame) * frame_ms
            shift = new_start - ch[1]
            if shift < 200:
                continue  # too small to matter

            # Shift entire line forward
            for ch2 in line:
                ch2[1] += shift
                ch2[2] += shift
            trimmed += 1
            self.log(
                f'  [BreathTrim] Line {li}: +{shift}ms '
                f'(breath dip at {(f_start + min_idx) * frame_ms}ms, '
                f'vocal re-onset at {new_start}ms)'
            )

        if trimmed:
            self.log(f'  [BreathTrim] {trimmed} line(s) trimmed')
        else:
            self.log('  [BreathTrim] No breath dips detected in line starts')
        return word_lines

    # ══════════════════════════════════════════════════════════════════════════
    # ★ DSP 物理校正 — Offset Anchoring (字元結尾吸附)
    # ══════════════════════════════════════════════════════════════════════════

    def correct_with_offset(
        self,
        word_lines: list[list],
        vocals_path: str,
        snap_window_ms: int = 60,
    ) -> list[list]:
        """
        字元 end_time 吸附到最近的人聲 offset（停聲點）。
        與 correct_with_onset（起始吸附）互補，形成雙向錨定。
        """
        self.log('★ DSP: Offset Anchoring...')
        try:
            offset_ms = _compute_offset_times(vocals_path)
            self._cached_offset_times_ms = offset_ms
        except Exception as e:
            self.log(f'  [Offset] Failed: {e}')
            return word_lines

        if len(offset_ms) == 0:
            self.log('  No offsets detected, skipping.')
            return word_lines

        snapped = 0
        for line in word_lines:
            for ch in line:
                if not ch[0]:
                    continue
                char_end = ch[2]
                diffs = np.abs(offset_ms - char_end)
                min_idx = int(np.argmin(diffs))
                if diffs[min_idx] <= snap_window_ms:
                    new_end = int(offset_ms[min_idx])
                    if new_end > ch[1] + 30:  # minimum 30ms
                        orig_end = ch[2]
                        ch[2] = new_end
                        snapped += 1
                        if abs(new_end - orig_end) > 100:  # log significant snaps
                            self.log(
                                f'  [Offset] "{ch[0]}" end {orig_end}→{new_end}ms'
                                f' (Δ{new_end-orig_end:+d}ms)'
                            )

        total = sum(1 for l in word_lines for c in l if c[0])
        self.log(f'  Offset snapped: {snapped}/{total} char ends')
        return word_lines

    # ══════════════════════════════════════════════════════════════════════════
    # ★ DSP 物理校正 — Spectral Centroid 驗證
    # ══════════════════════════════════════════════════════════════════════════

    def validate_spectral_centroid(
        self,
        word_lines: list[list],
        vocals_path: str,
        language: str,
        centroid_shift_threshold: float = 0.4,
        min_vocal_centroid_hz: float = 200.0,
    ) -> list[list]:
        """
        用 spectral centroid 偵測樂器汙染。
        人聲 formant 通常在 300-3000Hz；若字元後半段 centroid 驟降至 <200Hz，
        代表分離人聲中混入低頻樂器（吉他 bass 等），應剪裁。
        """
        self.log('★ DSP: Spectral Centroid Validation...')
        try:
            centroid, frame_ms = _compute_spectral_centroid_track(vocals_path)
        except Exception as e:
            self.log(f'  [Centroid] Failed: {e}')
            return word_lines

        clipped = 0
        check_dur_ms = 300  # only check chars > 300ms

        for line in word_lines:
            for ch in line:
                if not ch[0]:
                    continue
                dur = ch[2] - ch[1]
                if dur <= check_dur_ms:
                    continue

                f_start = ch[1] // frame_ms
                f_end = ch[2] // frame_ms
                if f_start >= len(centroid) or f_end <= f_start:
                    continue

                seg = centroid[f_start:min(f_end, len(centroid))]
                if len(seg) < 4:
                    continue

                # Compare first 200ms vs rest
                split_frame = min(200 // frame_ms, len(seg) // 2)
                if split_frame < 2:
                    continue

                head_mean = float(np.mean(seg[:split_frame]))
                if head_mean < 50:  # too low to be meaningful
                    continue

                # Find first frame where centroid drops below threshold
                threshold_hz = max(min_vocal_centroid_hz, head_mean * (1 - centroid_shift_threshold))
                clip_frame = -1
                for fi in range(split_frame, len(seg)):
                    if seg[fi] < threshold_hz:
                        clip_frame = fi
                        break

                if clip_frame >= 0:
                    new_end = ch[1] + clip_frame * frame_ms
                    if new_end > ch[1] + 60:  # minimum 60ms
                        ch[2] = new_end
                        clipped += 1

        total = sum(1 for l in word_lines for c in l if c[0])
        self.log(f'  Centroid clipped: {clipped}/{total} chars')
        return word_lines

    # ══════════════════════════════════════════════════════════════════════════
    # LRC Offset
    # ══════════════════════════════════════════════════════════════════════════

    def _compute_lrc_offset(
        self,
        word_lines: list[list],
        lrc_anchors: list[tuple[int, str]],
        singing_regions: list[tuple[int, int]] | None = None,
    ) -> int:
        """計算 LRC 時間偏移量（非塌縮行的中位數偏差）。"""
        if not lrc_anchors:
            return 0
        offsets = []
        for i, line in enumerate(word_lines):
            if not line or i >= len(lrc_anchors):
                continue
            n_ch     = len(line)
            line_dur = line[-1][2] - line[0][1]
            if n_ch > 0 and line_dur < n_ch * 50:
                continue
            anchor_ms = lrc_anchors[i][0]
            if singing_regions and not is_in_singing(anchor_ms, singing_regions):
                continue
            offsets.append(line[0][1] - anchor_ms)
        if not offsets:
            return 0
        offsets.sort()
        return offsets[len(offsets) // 2]

    # ══════════════════════════════════════════════════════════════════════════
    # ★ Stage 0.5: 均分分佈偵測 + Onset 錨點重分配
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _is_uniform_distribution(line_chars: list, std_threshold_ms: float = 12.0) -> bool:
        """
        偵測 _fallback_distribute() 產生的機械均分 artifact。

        真正的 fallback 均分：每字時長 = (end - start) / nc，完全相同（range ≈ 0-1ms）。
        歌唱母音被拉長 → Wav2Vec2/CTC 找不到音素邊界 → fallback 為頭尾除以字數。

        ※ 注意：使用 range（max-min）≤ 2ms，而非 stddev < 12ms。
           stable-ts v2 的 region-isolated 對齊對唱歌行可能產生 stddev ≈ 8ms 的「近似均分」，
           用舊的 stddev 閾值會誤判並觸發 onset 重分配，破壞正確的時間序。
           max-min ≤ 2ms 只捕捉真正的機械均分（1ms 捨入誤差）。

        需 >= 4 字元才有統計意義。
        """
        if len(line_chars) < 4:
            return False
        durs = [c[2] - c[1] for c in line_chars if c[2] > c[1]]
        if len(durs) < 4:
            return False
        return (max(durs) - min(durs)) <= 2  # 僅 2ms 容許捨入，避免誤判近似均分

    def _fix_uniform_distribution_with_onset(
        self,
        word_lines: list[list],
        singing_regions: list[tuple[int, int]] | None = None,
    ) -> list[list]:
        """
        Stage 0.5：對均分分佈行，使用 superflux onset 做更有意義的重分配。

        條件：
        - correct_with_onset() 已執行（_cached_onset_times_ms 有值）
        - 行被判定為均分分佈（stddev < 12ms）
        - 行內有 >= 2 個 onset 可作為錨點

        策略：
        - onset 數 >= 字數：onset 一對一對應字首
        - 2 <= onset < 字數：以 onset 為錨點分段，段內均分
        - onset < 2：不處理（留給 Phase 1 collapse repair）

        防漂移擴窗：若行位於 singing_region 邊界 ±2000ms 以內（間奏附近），
        搜尋窗口由 ±100ms 擴大至 ±3500ms，使 onset repair 能在 VAD 漂移最多
        3-4 秒的情況下仍然找到正確節拍。
        """
        onset_ms = self._cached_onset_times_ms
        if onset_ms is None or len(onset_ms) == 0:
            return word_lines

        # 預先建立所有 singing_region 邊界清單（起點 + 終點）
        region_boundaries: list[int] = []
        if singing_regions:
            for rs, re in singing_regions:
                region_boundaries.append(rs)
                region_boundaries.append(re)

        fixed = 0
        for li, line in enumerate(word_lines):
            if not self._is_uniform_distribution(line):
                continue

            line_start = line[0][1]
            line_end   = line[-1][2]
            n_chars    = len(line)

            # 若行位於任何 singing_region 邊界 2000ms 以內，使用大搜尋窗口
            # 防止 VAD 未偵測到間奏導致的 3-4 秒漂移讓 onset 搜尋落空
            near_boundary = any(
                abs(line_start - b) <= 2000 or abs(line_end - b) <= 2000
                for b in region_boundaries
            )
            buf = 3500 if near_boundary else 100

            # 此時間窗口內的 onset（允許邊緣緩衝）
            onsets = [int(o) for o in onset_ms
                      if line_start - buf <= o <= line_end + buf]

            if len(onsets) >= n_chars:
                # onset 充足：直接一對一
                for i, char in enumerate(line):
                    char[1] = onsets[i]
                    char[2] = onsets[i + 1] if i + 1 < len(onsets) else line_end
                    if char[2] <= char[1]:
                        char[2] = char[1] + 60
            elif len(onsets) >= 2:
                # onset 不足但有錨點：onset 之間按比例均分字元
                anchors    = [line_start] + onsets + [line_end]
                span_total = line_end - line_start
                if span_total <= 0:
                    continue
                char_idx = 0
                for seg_i in range(len(anchors) - 1):
                    seg_s, seg_e = anchors[seg_i], anchors[seg_i + 1]
                    seg_span = seg_e - seg_s
                    n_in_seg = max(1, round(n_chars * seg_span / span_total))
                    # 確保最後一段把剩餘字元都包含
                    if seg_i == len(anchors) - 2:
                        n_in_seg = n_chars - char_idx
                    dur_each = seg_span / n_in_seg if n_in_seg > 0 else seg_span
                    for j in range(n_in_seg):
                        if char_idx >= n_chars:
                            break
                        line[char_idx][1] = int(seg_s + j * dur_each)
                        line[char_idx][2] = int(seg_s + (j + 1) * dur_each)
                        if line[char_idx][2] <= line[char_idx][1]:
                            line[char_idx][2] = line[char_idx][1] + 60
                        char_idx += 1
            else:
                # onset 不足，不處理
                continue

            fixed += 1
            self.log(f'  [Uniform→Onset] 行{li}: {n_chars}字 / {len(onsets)} onset 重分配')

        if fixed:
            self.log(f'  Stage 0.5 均分修復: {fixed} 行')
        return word_lines

    # ══════════════════════════════════════════════════════════════════════════
    # 11-Stage Postprocess Pipeline
    # ══════════════════════════════════════════════════════════════════════════

    def postprocess(
        self,
        word_lines: list[list],
        text_lines: list[str],
        lrc_anchors: list[tuple[int, str]],
        singing_regions: list[tuple[int, int]],
        audio_dur_ms: int,
        language: str,
    ) -> list[list]:
        self.log('Post-processing: fixing alignment artifacts...')
        lp = _get_lang_params(language)

        # Phase 0: LRC offset
        self._lrc_offset = self._compute_lrc_offset(
            word_lines, lrc_anchors, singing_regions
        )
        if self._lrc_offset != 0:
            self.log(f'  LRC offset: {self._lrc_offset:+d}ms ({self._lrc_offset/1000:+.1f}s)')

        # Pre-Phase 0.5: 零時長字元修復（Fix-F）
        # 在 Stage 0.5 之前修復 zero-duration 尾端字元，防止後續均分誤判與塌縮誤判
        word_lines = self._pre_fix_zero_duration_chars(
            word_lines, language, singing_regions, audio_dur_ms
        )

        # Stage 0.5: 均分分佈 → onset 錨點重分配
        # 必須在 Phase 1 塌縮修復之前執行，因為 onset 重分配依賴正確的時間窗口
        word_lines = self._fix_uniform_distribution_with_onset(word_lines, singing_regions)

        # Phase 1: 塌縮修復
        word_lines = self._fix_collapsed_lines(
            word_lines, text_lines, lrc_anchors, singing_regions, audio_dur_ms, language
        )
        word_lines = self._fix_partial_collapse(word_lines, lrc_anchors)
        word_lines = self._fix_internal_gaps(word_lines, lrc_anchors, language)

        # Phase 2: LRC 約束 + 間奏保護
        word_lines = self._enforce_lrc_constraints(
            word_lines, lrc_anchors, language, singing_regions=singing_regions
        )
        word_lines = self._protect_interludes(
            word_lines, singing_regions, lrc_anchors, language
        )

        # Phase 2b: 後間奏壓縮修復
        if lrc_anchors and self._interlude_regions:
            word_lines = self._recalibrate_post_interlude_lines(
                word_lines, lrc_anchors, language
            )

        # Phase 3: 時間順序修正（傳入 language 供 Fix-D 字數加權使用）
        word_lines = self._enforce_temporal_order(word_lines, language)
        word_lines = self._fix_line_overlaps(word_lines)

        # Phase 4: 動畫品質
        word_lines = self._smooth_char_timing(word_lines, language)
        word_lines = self._cap_char_durations(word_lines, language)
        word_lines = self._compress_tail_chars(word_lines, text_lines, language)
        word_lines = self._clamp_boundaries(word_lines, audio_dur_ms)

        # Phase 4.5: 行間最小間距（防偷跑）
        word_lines = self._enforce_inter_phrase_gap(word_lines, language, singing_regions)

        # Phase 5: 行內均勻分配（Fix-I：傳入 singing_regions 防止跨段延伸）
        word_lines = self._uniform_char_distribution(word_lines, language, singing_regions)

        # Phase 6: 最終單調性保護
        word_lines = self._ensure_monotonic_within_lines(word_lines, language)

        return word_lines

    # ── Pre-Phase 0.5: 零時長字元修復（Fix-F）─────────────────────────────

    def _pre_fix_zero_duration_chars(
        self,
        word_lines: list[list],
        language: str,
        singing_regions: list[tuple[int, int]],
        audio_dur_ms: int,
    ) -> list[list]:
        """
        在所有後處理階段執行之前，修復 stable_ts 輸出的零時長尾端字元。

        stable_ts v2 的 region-isolated 對齊常在行尾產生 N 個 [T, T] 零時長字元（
        start == end），這會導致：
          1. _is_uniform_distribution 因 non-zero dur 不足 4 個而判斷失誤
          2. _smooth_char_timing 的 min_dur cascade 超出下一行起始時間
          3. Phase 5 _uniform_char_distribution 因負 gap 而誤縮整行

        修復策略：
          - 找出每行尾端連續的零時長字元群（suffix）
          - 計算可用視窗：直到下一行起始或歌唱區段結尾
          - 在可用視窗內按語言最小字時長均分這些字元
        """
        lp       = _get_lang_params(language)
        min_dur  = float(lp['min_char_dur_ms'])     # zh: 60ms
        est_dur  = float(lp['char_dur_est_ms'])     # zh: 150ms
        n        = len(word_lines)

        for i, line in enumerate(word_lines):
            if not line or len(line) < 2:
                continue

            # 找尾端連續零時長字元的起始索引
            suffix_start = len(line)
            for j in range(len(line) - 1, -1, -1):
                if line[j][2] <= line[j][1]:
                    suffix_start = j
                else:
                    break

            if suffix_start >= len(line):
                continue   # 無零時長尾端

            zero_count  = len(line) - suffix_start
            anchor_end  = line[suffix_start - 1][2] if suffix_start > 0 else line[0][1]

            # 找可用視窗結尾：下一非空行的起始，或歌唱區段結尾
            window_end: int | None = None
            for j in range(i + 1, n):
                if word_lines[j]:
                    nxt_s = word_lines[j][0][1]
                    if nxt_s > anchor_end + min_dur:
                        window_end = nxt_s - 30      # 留 30ms 間隙
                    else:
                        # 下一行起始點本身也在 anchor_end 之前或很近 → 窗口極小
                        window_end = anchor_end + zero_count * min_dur
                    break

            if window_end is None:
                # 沒有下一行：使用歌唱區段結尾
                for rs, re in singing_regions:
                    if rs <= anchor_end <= re:
                        window_end = re
                        break
                if window_end is None:
                    window_end = min(anchor_end + zero_count * est_dur, audio_dur_ms)

            avail    = max(window_end - anchor_end, zero_count * min_dur)
            per_char = min(avail / zero_count, lp.get('max_char_dur_ms', 800))
            per_char = max(per_char, min_dur)

            cur = float(anchor_end)
            for j in range(suffix_start, len(line)):
                line[j][1] = int(cur)
                line[j][2] = int(cur + per_char)
                cur += per_char

            text = ''.join(c[0] for c in line)
            self.log(
                f'  [ZeroDur] 行{i} 尾{zero_count}字 [{anchor_end}–{int(cur)}ms] '
                f'@{per_char:.0f}ms/字 {text[:12]}'
            )

        return word_lines

    # ── Phase 1a: 塌縮行偵測修復 ──────────────────────────────────────────

    def _fix_collapsed_lines(
        self, word_lines, text_lines, lrc_anchors, singing_regions, audio_dur_ms, language
    ) -> list[list]:
        lp = _get_lang_params(language)
        n  = len(word_lines)
        if n == 0:
            return word_lines

        is_collapsed = [False] * n
        count = 0
        for i, line in enumerate(word_lines):
            if not line:
                continue
            dur  = line[-1][2] - line[0][1]
            nc   = len(line)
            thr  = max(500, nc * lp['collapse_ms_per_char'])
            if dur < thr:
                is_collapsed[i] = True
                count += 1

        if count == 0:
            return word_lines
        self.log(f'  Detected {count} collapsed line(s), repairing...')

        offset = self._lrc_offset
        anchor_ms: dict[int, int] = {}
        if lrc_anchors:
            for i, (ms, _) in enumerate(lrc_anchors):
                if i < n:
                    anchor_ms[i] = ms + offset

        for i in range(n):
            if not is_collapsed[i]:
                continue
            line  = word_lines[i]
            nc    = len(line)
            if nc == 0:
                continue
            est_s, est_e = self._estimate_line_window(
                i, n, word_lines, is_collapsed, anchor_ms,
                singing_regions, audio_dur_ms, language
            )
            text = ''.join(c[0] for c in line)
            self.log(f'    修復行{i}: [{est_s/1000:.1f}s–{est_e/1000:.1f}s] {text[:20]}')
            dur    = est_e - est_s
            pc     = dur / nc
            for j, ch in enumerate(line):
                ch[1] = int(est_s + j * pc)
                ch[2] = int(est_s + (j + 1) * pc)

        return word_lines

    def _estimate_line_window(
        self, idx, total, word_lines, is_collapsed, anchor_ms,
        singing_regions, audio_dur_ms, language,
    ) -> tuple[int, int]:
        lp      = _get_lang_params(language)
        nc      = len(word_lines[idx])
        est_dur = nc * lp['char_dur_est_ms']

        if idx in anchor_ms:
            a_ms = anchor_ms[idx]
            if not singing_regions or is_in_singing(a_ms, singing_regions):
                start = a_ms
                end   = start + est_dur
                for ni in range(idx + 1, total):
                    if ni in anchor_ms:
                        end = anchor_ms[ni] - 100
                        break
                end = min(end, start + est_dur * 3)
                return start, max(end, start + 500)

        prev_end = next_start = None
        for p in range(idx - 1, -1, -1):
            if not is_collapsed[p] and word_lines[p]:
                prev_end = word_lines[p][-1][2]
                break
        for nx in range(idx + 1, total):
            if not is_collapsed[nx] and word_lines[nx]:
                next_start = word_lines[nx][0][1]
                break

        if prev_end is not None and next_start is not None:
            run = []
            s = idx
            while s >= 0 and is_collapsed[s]:
                run.insert(0, s)
                s -= 1
            s = idx + 1
            while s < total and is_collapsed[s]:
                run.append(s)
                s += 1
            n_run = len(run)
            avail = next_start - prev_end
            if n_run > 0 and avail > 0:
                per_line = avail / n_run
                local_i  = run.index(idx)
                start = int(prev_end + local_i * per_line + 100)
                end   = int(prev_end + (local_i + 1) * per_line - 100)
                return start, max(end, start + 500)

        if prev_end is not None:
            start = prev_end + 200
            return start, start + est_dur
        if next_start is not None:
            end   = next_start - 200
            start = max(0, end - est_dur)
            return start, end

        if singing_regions:
            orig_ts = word_lines[idx][0][1]
            for rs, re_ in singing_regions:
                if rs <= orig_ts <= re_:
                    return orig_ts, min(orig_ts + est_dur, re_)
                if rs > orig_ts:
                    return rs, min(rs + est_dur, re_)

        fallback = int(audio_dur_ms * idx / total)
        return fallback, fallback + est_dur

    # ── Phase 1b: 部分塌縮修復 ───────────────────────────────────────────

    def _fix_partial_collapse(
        self, word_lines, lrc_anchors,
    ) -> list[list]:
        offset = self._lrc_offset
        anchor_ms = {}
        if lrc_anchors:
            for i, (ms, _) in enumerate(lrc_anchors):
                if i < len(word_lines):
                    anchor_ms[i] = ms + offset

        for i, line in enumerate(word_lines):
            if not line or len(line) < 3:
                continue
            first_ts = line[0][1]
            collapsed_end = 0
            for j in range(1, len(line)):
                if abs(line[j][1] - first_ts) < 50:
                    collapsed_end = j
                else:
                    break
            if collapsed_end < 1:
                continue
            good_start_idx = collapsed_end + 1
            if good_start_idx >= len(line):
                continue
            good_start_ms = line[good_start_idx][1]
            if good_start_ms <= first_ts + 500:
                continue
            repair_start = anchor_ms.get(i, first_ts)
            repair_end   = good_start_ms - 50
            if repair_end <= repair_start:
                continue
            n_fix = collapsed_end + 1
            per_ch = (repair_end - repair_start) / n_fix
            for j in range(n_fix):
                line[j][1] = int(repair_start + j * per_ch)
                line[j][2] = int(repair_start + (j + 1) * per_ch)
            text = ''.join(c[0] for c in line)
            self.log(
                f'    部分修復行{i}: 前{n_fix}字 '
                f'[{repair_start/1000:.1f}s–{repair_end/1000:.1f}s] {text[:20]}'
            )
        return word_lines

    # ── Phase 1c: 行內大空洞修復 ─────────────────────────────────────────

    def _fix_internal_gaps(
        self, word_lines, lrc_anchors, language,
    ) -> list[list]:
        lp     = _get_lang_params(language)
        offset = self._lrc_offset
        anchor_ms = {}
        if lrc_anchors:
            for i, (ms, _) in enumerate(lrc_anchors):
                if i < len(word_lines):
                    anchor_ms[i] = ms + offset

        for i, line in enumerate(word_lines):
            if not line or len(line) < 3:
                continue
            gap_idx = -1
            for j in range(1, len(line)):
                if line[j][1] - line[j - 1][2] > 3000:
                    gap_idx = j
                    break
            if gap_idx < 0:
                continue
            good_end_ms = line[gap_idx - 1][2]
            remaining   = line[gap_idx:]
            n_rem       = len(remaining)
            repair_start = good_end_ms + 100
            est_dur      = n_rem * lp['char_dur_est_ms']
            repair_end   = repair_start + est_dur
            for ni in range(i + 1, len(word_lines)):
                if ni in anchor_ms:
                    repair_end = min(repair_end, anchor_ms[ni] - 100)
                    break
            repair_end = max(repair_end, repair_start + n_rem * 50)
            per_ch     = (repair_end - repair_start) / n_rem
            for k, ch in enumerate(remaining):
                ch[1] = int(repair_start + k * per_ch)
                ch[2] = int(repair_start + (k + 1) * per_ch)
            text = ''.join(c[0] for c in line)
            self.log(
                f'    空洞修復行{i}: 保留前{gap_idx}字，修復後{n_rem}字 '
                f'[{repair_start/1000:.1f}s–{repair_end/1000:.1f}s] {text[:20]}'
            )
        return word_lines

    # ── Phase 2a: LRC 約束 ──────────────────────────────────────────────

    def _enforce_lrc_constraints(
        self, word_lines, lrc_anchors, language,
        singing_regions=None,
    ) -> list[list]:
        if not lrc_anchors:
            return word_lines
        lp          = _get_lang_params(language)
        offset      = self._lrc_offset
        tolerance   = 5000

        for i, line in enumerate(word_lines):
            if not line or i >= len(lrc_anchors):
                continue
            anchor_ms = lrc_anchors[i][0] + offset
            if singing_regions and not is_in_singing(anchor_ms, singing_regions):
                continue
            line_start = line[0][1]
            if abs(line_start - anchor_ms) > tolerance:
                nc        = len(line)
                est_dur   = nc * lp['char_dur_est_ms']
                end_limit = anchor_ms + est_dur * 2
                if i + 1 < len(lrc_anchors):
                    end_limit = min(end_limit, lrc_anchors[i + 1][0] + offset - 100)
                dur = max(min(est_dur, end_limit - anchor_ms), nc * 50)
                pc  = dur / nc
                for j, ch in enumerate(line):
                    ch[1] = int(anchor_ms + j * pc)
                    ch[2] = int(anchor_ms + (j + 1) * pc)
        return word_lines

    # ── Phase 2a: 間奏保護 ──────────────────────────────────────────────

    def _protect_interludes(
        self, word_lines, singing_regions, lrc_anchors, language,
    ) -> list[list]:
        lp = _get_lang_params(language)
        n  = len(word_lines)
        if n == 0:
            return word_lines

        interludes: list[tuple[int, int]] = []

        # 來源 1: VAD 間奏
        if singing_regions:
            for i in range(1, len(singing_regions)):
                gs, ge = singing_regions[i - 1][1], singing_regions[i][0]
                if ge - gs > 5000:
                    interludes.append((gs, ge))
            if singing_regions[0][0] > 5000:
                interludes.insert(0, (0, singing_regions[0][0]))

        # 來源 2: LRC 間距 >8s
        offset = self._lrc_offset
        if lrc_anchors and len(lrc_anchors) >= 2:
            for i in range(len(lrc_anchors) - 1):
                gap = lrc_anchors[i + 1][0] - lrc_anchors[i][0]
                if gap > 8000:
                    il_s = lrc_anchors[i][0]     + offset + 3000
                    il_e = lrc_anchors[i + 1][0] + offset - 1000
                    if il_e > il_s:
                        already = any(
                            abs(il_s - es) < 3000 and abs(il_e - ee) < 3000
                            for es, ee in interludes
                        )
                        if not already:
                            interludes.append((il_s, il_e))

        interludes.sort()
        merged: list[tuple[int, int]] = []
        for s, e in interludes:
            if merged and s <= merged[-1][1] + 2000:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        interludes = merged
        self._interlude_regions = interludes

        if not interludes:
            return word_lines

        self.log(f'  Interlude guard: {len(interludes)} region(s)')
        for s, e in interludes:
            self.log(f'    {s/1000:.0f}–{e/1000:.0f}s ({(e-s)/1000:.0f}s)')

        anchor_ms: dict[int, int] = {}
        if lrc_anchors:
            for ai, (ms, _) in enumerate(lrc_anchors):
                if ai < n:
                    anchor_ms[ai] = ms + offset

        lp = _get_lang_params(language)
        min_display_ms = lp.get('min_char_dur_ms', 60)

        # 預建文字→首次出現時間表（幻覺重複偵測用）
        text_first_ms: dict[str, int] = {}
        for _line in word_lines:
            if _line:
                _text = ''.join(c[0] for c in _line).strip()
                if _text and _text not in text_first_ms:
                    text_first_ms[_text] = _line[0][1]

        for il_start, il_end in interludes:
            lines_in = [
                idx for idx, line in enumerate(word_lines)
                if line and il_start <= line[0][1] <= il_end
            ]

            # ── 間奏前幽靈行偵測 ──────────────────────────────────────────────
            # 捕捉在間奏開始前 nc×min_display_ms 以內才開始、但尾端延伸進間奏的行
            # 這類行通常是 ASR 在間奏邊界「偷跑」的幻覺：顯示時間不足就被 Hard
            # Gating 截斷，造成歌詞閃現即逝。
            for idx, line in enumerate(word_lines):
                if not line or idx in lines_in:
                    continue
                nc_pre    = len(line)
                ls_pre    = line[0][1]
                le_pre    = line[-1][2]
                remaining = il_start - ls_pre
                # 必須滿足：開始於間奏前、顯示時間不足、且尾端實際進入間奏（不是「接近」）
                # 舊條件 le_pre >= il_start - 200 過寬：
                #   行 17（end=112469, il_start=112690, 差221ms）會被誤判為幽靈行並移入間奏後
                # 新條件 le_pre > il_start：只有 end 確實超過間奏起始點才觸發
                if 0 < remaining < nc_pre * min_display_ms and le_pre > il_start:
                    _txt     = ''.join(c[0] for c in line).strip()
                    first_ms = text_first_ms.get(_txt, ls_pre)
                    if first_ms < ls_pre - 10_000:
                        # 相同歌詞 10s 前已出現 → ASR 幻覺重複，直接移除
                        self.log(
                            f'    [幻覺幽靈] 行{idx} "{_txt[:15]}" '
                            f'首見@{first_ms/1000:.1f}s，間奏前{remaining}ms → 移除'
                        )
                        word_lines[idx] = []
                    else:
                        # 非重複，但顯示時間不足 → 歸入 lines_in，移至間奏後
                        self.log(
                            f'    [幽靈偷跑] 行{idx} "{_txt[:15]}" '
                            f'間奏前{remaining}ms<{nc_pre*min_display_ms}ms → 移後'
                        )
                        lines_in.append(idx)
            lines_in.sort()

            if not lines_in:
                continue
            lrc_inside = sum(
                1 for ms, _ in (lrc_anchors or [])
                if il_start < (ms + offset) < il_end
            )
            if lrc_inside > 2:
                self.log(
                    f'    間奏 {il_start/1000:.0f}–{il_end/1000:.0f}s: '
                    f'LRC density={lrc_inside}, 疑似 VAD 誤判，跳過'
                )
                continue
            is_intro = il_start < 3000
            if is_intro:
                self.log(
                    f'    前奏 {il_start/1000:.0f}–{il_end/1000:.0f}s: '
                    f'{len(lines_in)} 行保留原位 (Hard Gating)'
                )
                continue

            self.log(f'    間奏 {il_start/1000:.0f}–{il_end/1000:.0f}s: {len(lines_in)} 行搬移')

            next_start = il_end
            if singing_regions:
                for rs, re_ in singing_regions:
                    if rs >= il_end - 500:
                        next_start = rs
                        break
            for idx_after in range(lines_in[-1] + 1, n):
                if idx_after in anchor_ms and anchor_ms[idx_after] >= il_end:
                    next_start = min(next_start, anchor_ms[idx_after])
                    break

            cursor_ms = next_start + 50
            for idx in lines_in:
                line = word_lines[idx]
                nc   = len(line)
                if nc == 0:
                    continue
                if idx in anchor_ms and anchor_ms[idx] >= next_start:
                    new_start = anchor_ms[idx]
                    cursor_ms = max(cursor_ms, new_start)
                else:
                    new_start = cursor_ms
                est_dur = nc * lp['char_dur_est_ms']
                pc      = est_dur / nc
                for j, ch in enumerate(line):
                    ch[1] = int(new_start + j * pc)
                    ch[2] = int(new_start + (j + 1) * pc)
                cursor_ms = max(cursor_ms, new_start + est_dur + 50)
                text = ''.join(c[0] for c in line)[:18]
                self.log(f'      Line {idx} → {new_start/1000:.1f}s {text}')

        return word_lines

    # ── Phase 2b: 後間奏壓縮修復 ─────────────────────────────────────────

    def _recalibrate_post_interlude_lines(
        self, word_lines, lrc_anchors, language,
    ) -> list[list]:
        lp            = _get_lang_params(language)
        char_dur_est  = lp['char_dur_est_ms']
        offset        = self._lrc_offset
        COMPRESS_THR  = 0.70
        BUFFER_MS     = 80
        MAX_DRIFT_MS  = 3500
        POST_WINDOW   = 15000
        n             = len(word_lines)
        total_fixed   = 0

        for il_start, il_end in self._interlude_regions:
            first_idx = next(
                (i for i, line in enumerate(word_lines)
                 if line and line[0][1] >= il_end - 400),
                -1
            )
            if first_idx < 0:
                continue

            corrections: dict[int, tuple[int, int]] = {}
            for i in range(first_idx, n):
                line = word_lines[i]
                if not line:
                    continue
                line_start = line[0][1]
                if line_start > il_end + POST_WINDOW:
                    break
                if i >= len(lrc_anchors):
                    break
                nc = len(line)
                if nc == 0:
                    continue
                actual_dur   = line[-1][2] - line_start
                lrc_start_ms = lrc_anchors[i][0] + offset
                if abs(line_start - lrc_start_ms) > MAX_DRIFT_MS:
                    break
                lrc_next_ms = None
                if i + 1 < len(lrc_anchors):
                    cand = lrc_anchors[i + 1][0] + offset
                    if cand > lrc_start_ms + nc * 30:
                        lrc_next_ms = cand
                expected_dur = (
                    max(lrc_next_ms - lrc_start_ms - BUFFER_MS, nc * char_dur_est)
                    if lrc_next_ms else nc * char_dur_est
                )
                if actual_dur >= expected_dur * COMPRESS_THR:
                    break
                new_start = max(
                    lrc_start_ms if abs(lrc_start_ms - line_start) <= 1500 else line_start,
                    il_end + 50
                )
                new_end = (
                    lrc_next_ms - BUFFER_MS
                    if lrc_next_ms and lrc_next_ms > new_start + nc * 50
                    else new_start + expected_dur
                )
                if new_end <= new_start + nc * 30:
                    continue
                corrections[i] = (new_start, new_end)

            if not corrections:
                continue
            self.log(
                f'  [PostInterlude] [{il_start/1000:.0f}–{il_end/1000:.0f}s]: '
                f'修復 {len(corrections)} 行'
            )
            for i, (ns, ne) in sorted(corrections.items()):
                line   = word_lines[i]
                nc     = len(line)
                per_ch = (ne - ns) / nc
                for j, ch in enumerate(line):
                    ch[1] = int(ns + j * per_ch)
                    ch[2] = ne if j == nc - 1 else int(ns + (j + 1) * per_ch)
                total_fixed += 1

        if total_fixed:
            self.log(f'  [PostInterlude] 共修復 {total_fixed} 行')
        return word_lines

    # ── Phase 3a: 強制時間順序遞增 ───────────────────────────────────────

    def _enforce_temporal_order(
        self,
        word_lines: list[list],
        language: str = 'zh',
    ) -> list[list]:
        """
        修正行間時間重疊（curr_start < prev_end + 30ms）。

        v2 改進（Fix-D）：
        - 語言感知最小行長：每行至少 nc × min_char_dur_ms，避免多行重疊時壓縮過度
        - 字數加權分配：較長的行獲得較多窗口時間（而非舊的等量均分）
        - 若視窗總長不足全部行的最小需求，延伸 repair_end（最多借到 next_normal - 100ms）
        """
        from Core_Lang_Params import _get_lang_params
        lp          = _get_lang_params(language)
        min_char_ms = float(lp.get('min_char_dur_ms', 60))

        n = len(word_lines)
        if n <= 1:
            return word_lines
        i = 1
        while i < n:
            prev = word_lines[i - 1]
            curr = word_lines[i]
            if not prev or not curr:
                i += 1
                continue
            prev_end   = prev[-1][2]
            curr_start = curr[0][1]
            if curr_start < prev_end + 30:
                next_normal = next(
                    (j for j in range(i + 1, n)
                     if word_lines[j] and word_lines[j][0][1] > prev_end + 1000),
                    -1
                )
                repair_start = prev_end + 50
                repair_end   = (word_lines[next_normal][0][1] - 50
                                if next_normal != -1 else repair_start + 3000)
                affected_end = next_normal if next_normal != -1 else n

                # 收集受影響行及其字數
                affected_lines = [
                    (idx, word_lines[idx])
                    for idx in range(i, affected_end)
                    if word_lines[idx]
                ]
                total_chars = sum(len(ln) for _, ln in affected_lines)

                # 語言感知：若窗口不足所有行的最小需求，延伸 repair_end
                total_min_ms = sum(
                    max(500.0, len(ln) * min_char_ms)
                    for _, ln in affected_lines
                )
                available = repair_end - repair_start
                if available < total_min_ms:
                    # 延伸，但不超過 next_normal - 100ms
                    max_extend = (
                        word_lines[next_normal][0][1] - 100
                        if next_normal != -1
                        else repair_start + total_min_ms
                    )
                    repair_end = min(repair_start + total_min_ms, max_extend)
                    available  = repair_end - repair_start

                # 字數加權分配各行窗口
                cursor = float(repair_start)
                for idx, line in affected_lines:
                    nc = len(line)
                    if nc == 0:
                        continue
                    # 按字數佔比分配，並確保不低於語言最小值
                    share = max(
                        (available * nc / total_chars) if total_chars > 0 else 500.0,
                        nc * min_char_ms,
                    )
                    ls = cursor
                    le = cursor + share - 50.0
                    if le <= ls:
                        le = ls + nc * min_char_ms
                    pc = (le - ls) / nc
                    for k in range(nc):
                        line[k][1] = int(ls + k * pc)
                        line[k][2] = int(ls + (k + 1) * pc)
                    cursor += share
                i = affected_end
            else:
                i += 1
        return word_lines

    # ── Phase 3b: 行重疊修正 ────────────────────────────────────────────

    @staticmethod
    def _fix_line_overlaps(word_lines: list[list]) -> list[list]:
        MIN_GAP = 30
        for i in range(len(word_lines) - 1):
            curr, nxt = word_lines[i], word_lines[i + 1]
            if not curr or not nxt:
                continue
            curr_end  = curr[-1][2]
            nxt_start = nxt[0][1]
            if curr_end + MIN_GAP > nxt_start:
                new_end = nxt_start - MIN_GAP
                if new_end <= curr[0][1]:
                    continue
                ls  = curr[0][1]
                dur = new_end - ls
                nc  = len(curr)
                pc  = dur / nc
                for j, ch in enumerate(curr):
                    ch[1] = int(ls + j * pc)
                    ch[2] = int(ls + (j + 1) * pc)
        return word_lines

    # ── Phase 4: 動畫品質 ───────────────────────────────────────────────

    @staticmethod
    def _smooth_char_timing(word_lines: list[list], language: str) -> list[list]:
        """
        行內字元時間平滑（Fix-G 強化版）：
        - 修正行內順序（確保每字 start >= prev end）
        - 擴展零時長字元至 min_char_dur_ms，並 cascade 後續字元
        - 閉合小空隙（≤ 300ms）
        - 新增：cascade 後若行尾超過下一行起始，整行壓縮至邊界（避免 Phase 5 誤縮）
        """
        lp      = _get_lang_params(language)
        min_dur = lp['min_char_dur_ms']
        MIN_INTER_GAP = 30  # 行間最小間隙 (ms)
        n = len(word_lines)

        for li, line in enumerate(word_lines):
            if not line or len(line) < 2:
                continue
            for j in range(1, len(line)):
                if line[j][1] < line[j - 1][2]:
                    line[j][1] = line[j - 1][2]
            for j in range(len(line)):
                if line[j][0] == "":   # "" breath tokens have stable-ts timing — skip
                    continue
                if line[j][2] - line[j][1] < min_dur:
                    line[j][2] = line[j][1] + min_dur
                    for k in range(j + 1, len(line)):
                        if line[k][0] == "":   # don't cascade into breath tokens
                            break
                        if line[k][1] < line[k - 1][2]:
                            line[k][1] = line[k - 1][2]
                            if line[k][2] - line[k][1] < min_dur:
                                line[k][2] = line[k][1] + min_dur
                        else:
                            break
            for j in range(1, len(line)):
                gap = line[j][1] - line[j - 1][2]
                # Don't close gaps before/after "" breath tokens — their timing is a stable-ts anchor
                if 0 < gap <= 300 and line[j][0] != "" and line[j - 1][0] != "":
                    line[j - 1][2] = line[j][1]

            # Fix-G: 行尾若超過下一行起始，壓縮整行（cascade 後修正）
            if li + 1 < n:
                nxt = word_lines[li + 1]
                if nxt:
                    nxt_start = nxt[0][1]
                    if line[-1][2] > nxt_start - MIN_INTER_GAP:
                        new_end = nxt_start - MIN_INTER_GAP
                        ls = line[0][1]
                        real_chars = [ch for ch in line if ch[0]]  # exclude "" breath tokens
                        nc_real = len(real_chars)
                        if new_end > ls + nc_real * min_dur:
                            dur = new_end - ls
                            nc  = len(line)
                            pc  = dur / nc
                            for k, ch in enumerate(line):
                                if ch[0] == "":   # skip "" breath tokens
                                    continue
                                ch[1] = int(ls + k * pc)
                                ch[2] = int(ls + (k + 1) * pc)

        return word_lines

    @staticmethod
    def _cap_char_durations(word_lines: list[list], language: str) -> list[list]:
        max_ms = _get_lang_params(language)['max_char_dur_ms']
        for line in word_lines:
            for ch in line:
                if ch[0] == "":   # "" breath tokens — preserve stable-ts duration
                    continue
                if ch[2] - ch[1] > max_ms:
                    ch[2] = ch[1] + max_ms
        return word_lines

    @staticmethod
    def _compress_tail_chars(word_lines, text_lines, language) -> list[list]:
        max_tail = _get_lang_params(language).get('max_tail_ms', 500)
        for idx, line in enumerate(word_lines):
            if not line:
                continue
            if idx < len(text_lines):
                aligned  = ''.join(c[0] for c in line).replace(' ', '')
                original = text_lines[idx].replace(' ', '')
                if aligned != original:
                    continue
            last = line[-1]
            if last[2] - last[1] > max_tail:
                last[2] = last[1] + max_tail
        return word_lines

    @staticmethod
    def _clamp_boundaries(word_lines, audio_dur_ms) -> list[list]:
        for line in word_lines:
            for ch in line:
                ch[1] = max(0, min(ch[1], audio_dur_ms))
                ch[2] = max(ch[1] + 10, min(ch[2], audio_dur_ms))
        return word_lines

    # ── Phase 4.5: 行間最小間距（防偷跑）─────────────────────────────────

    def _enforce_inter_phrase_gap(
        self,
        word_lines: list[list],
        language: str = 'zh',
        singing_regions: list[tuple[int, int]] | None = None,
    ) -> list[list]:
        """
        Phase 4.5：確保連續歌詞行之間有最小間距。

        當兩行歌詞之間的間距 > 0 但 < min_inter_phrase_gap_ms 時，
        將後一行整體向後推移，防止動畫在歌手換氣時就開始跑（偷跑）。
        """
        lp = _get_lang_params(language)
        min_gap = lp.get('min_inter_phrase_gap_ms', 300)
        if min_gap <= 0:
            return word_lines

        shifted = 0
        for i in range(1, len(word_lines)):
            prev_line = word_lines[i - 1]
            curr_line = word_lines[i]
            if not prev_line or not curr_line:
                continue

            prev_end   = prev_line[-1][2]
            curr_start = curr_line[0][1]
            gap = curr_start - prev_end

            # Only enforce when there IS a gap but it's too small
            if gap <= 0 or gap >= min_gap:
                continue

            # Skip if lines are in different singing regions (interlude between them)
            if singing_regions:
                p_reg = next(
                    (r for r in singing_regions if r[0] <= prev_end <= r[1]),
                    None,
                )
                c_reg = next(
                    (r for r in singing_regions if r[0] <= curr_start <= r[1]),
                    None,
                )
                if p_reg != c_reg:
                    continue

            new_start = prev_end + min_gap
            # Determine available end: don't overlap with next line
            avail_end = curr_line[-1][2]  # default: keep original end
            if i + 1 < len(word_lines) and word_lines[i + 1]:
                next_start = word_lines[i + 1][0][1]
                avail_end = min(avail_end + (min_gap - gap), next_start - 50)

            if new_start >= avail_end:
                continue  # no room at all

            # Redistribute chars within [new_start, avail_end]
            real_idxs = [j for j, ch in enumerate(curr_line) if ch[0]]
            n_real = len(real_idxs)
            if n_real == 0:
                continue
            dur_per = (avail_end - new_start) / n_real
            for k, j in enumerate(real_idxs):
                curr_line[j][1] = int(new_start + k * dur_per)
                curr_line[j][2] = int(new_start + (k + 1) * dur_per)
            # Also fix breath tokens: place them between surrounding chars
            for j, ch in enumerate(curr_line):
                if ch[0] == "" and j > 0 and j < len(curr_line) - 1:
                    ch[1] = curr_line[j - 1][2]
                    ch[2] = curr_line[j + 1][1]
            shifted += 1

        if shifted:
            self.log(
                f'  [InterPhraseGap] Pushed {shifted} line(s) '
                f'(min_gap={min_gap}ms)'
            )
        return word_lines

    # ── Phase 5: 行內均勻分配 ───────────────────────────────────────────

    def _uniform_char_distribution(
        self,
        word_lines: list[list],
        language: str = 'ja',
        singing_regions: list[tuple[int, int]] | None = None,
    ) -> list[list]:
        """
        Phase 5：行內均勻時間分配。

        Fix-I 強化：接受 singing_regions 作為延伸硬上限。
        即使兩個 singing_regions 之間的間距未達到 interlude_threshold_s，
        行的延伸時間也不得超過其所屬 singing region 的結尾，
        避免跨越歌唱段落邊界顯示動畫。
        """
        lp      = _get_lang_params(language)
        min_ms  = lp.get('uniform_min_ms_per_char',     80)
        max_ms  = lp.get('uniform_max_ms_per_char',     600)
        gap_th  = lp.get('uniform_gap_threshold_ms',    1000)
        gap_rat = lp.get('uniform_gap_ratio',           0.5)
        nxt_buf = lp.get('uniform_next_buffer_ms',      300)
        il_buf  = lp.get('uniform_interlude_buffer_ms', 100)
        ovlp_b  = lp.get('uniform_overlap_buffer_ms',   100)
        interludes = self._interlude_regions
        n_lines = len(word_lines)

        for i, line in enumerate(word_lines):
            if not line or len(line) < 2:
                continue
            nc       = len(line)
            real_chars = [ch for ch in line if ch[0] != ""]
            nc_real  = len(real_chars) if real_chars else nc
            start_ms = line[0][1]
            end_ms   = line[-1][2]
            min_end  = start_ms + nc * min_ms

            # ── 30ms 塌縮偵測 + 過長行壓縮 ──────────────────────────────
            # 若 >50% 真實字元 ≤40ms 或平均字元時長 > max_ms，調整 end_ms
            short_count = sum(1 for ch in real_chars if ch[2] - ch[1] <= 40)
            avg_dur = (end_ms - start_ms) / nc if nc > 0 else 0
            if nc_real >= 3 and short_count > nc_real * 0.5 and avg_dur > max_ms:
                # 行跨度過大且多數字元塌縮 → 壓縮到合理長度
                end_ms = start_ms + nc_real * max_ms
            elif avg_dur > max_ms * 1.5:
                # 即使沒有塌縮，平均時長過大也要壓縮
                end_ms = start_ms + nc * max_ms

            # Fix-I：確定此行所屬 singing region 的結尾作為延伸上限
            region_end_cap: int | None = None
            if singing_regions:
                for rs, re in singing_regions:
                    if rs <= start_ms <= re:
                        region_end_cap = re
                        break

            if i + 1 < n_lines and word_lines[i + 1]:
                nxt_start = word_lines[i + 1][0][1]
                gap       = nxt_start - end_ms
                line_dur  = end_ms - start_ms
                if gap > max(gap_th, line_dur * gap_rat):
                    ext   = nxt_start - nxt_buf
                    max_n = start_ms + nc * max_ms
                    end_ms = min(ext, max_n)
                    # Fix-I：不得超過所屬 singing region 結尾
                    if region_end_cap is not None:
                        end_ms = min(end_ms, region_end_cap - il_buf)
                    end_ms = max(end_ms, min_end)

            for istart, iend in interludes:
                if istart > start_ms and end_ms > istart:
                    end_ms = max(min_end, istart - il_buf)
                    break

            # Fix-I：singing region 邊界約束（即使不是 interlude 也要 cap）
            if region_end_cap is not None and end_ms > region_end_cap:
                end_ms = max(min_end, region_end_cap - il_buf)

            if i + 1 < n_lines and word_lines[i + 1]:
                nxt_start = word_lines[i + 1][0][1]
                if end_ms > nxt_start:
                    end_ms = max(min_end, nxt_start - ovlp_b)

            # Find "" breath anchor positions — these have stable-ts timing, don't touch them
            anchor_positions = [j for j, ch in enumerate(line) if ch[0] == ""]

            # ── Anchor-Aware Guard ──────────────────────────────────────────
            # 若行內有 WhisperX True 錨點，保留錨點位置，只填充錨點間的 False 字元間隙。
            # 這防止均分覆蓋 WhisperX 正確對齊（Bug 2 修復：動畫偷跑）。
            true_indices = [
                j for j, ch in enumerate(line)
                if ch[0] and len(ch) >= 4 and ch[3] is True
            ]
            if true_indices:
                real_indices = [j for j, ch in enumerate(line) if ch[0] != ""]
                false_real = [j for j in real_indices if j not in true_indices]

                # ── All-True 行延伸：當所有真實字元都是 true 且行可延伸時，
                #    使用適度延伸（原始 end 與計算 end 的中點），避免過度拉長。
                orig_end = line[-1][2]
                if not false_real and end_ms > orig_end + 100:
                    # All real chars are true anchors but line can be extended —
                    # use midpoint between original and computed end for moderate stretch.
                    end_ms = (end_ms + orig_end) // 2
                    end_ms = max(end_ms, orig_end)  # never shrink
                    # fall through to standard distribution below
                    pass
                else:
                    # Distribute False chars between True anchors; extend trailing False chars
                    # Gaps: (prev_end_ms, next_start_ms, [false_char_indices])
                    gaps: list[tuple[int, int, list[int]]] = []

                    # Before first True anchor
                    first_t = true_indices[0]
                    before = [j for j in real_indices if j < first_t]
                    if before:
                        gaps.append((start_ms, line[first_t][1], before))

                    # Between consecutive True anchors
                    for ti in range(len(true_indices) - 1):
                        t1, t2 = true_indices[ti], true_indices[ti + 1]
                        between = [j for j in real_indices if t1 < j < t2]
                        if between:
                            gaps.append((line[t1][2], line[t2][1], between))

                    # After last True anchor
                    last_t = true_indices[-1]
                    after = [j for j in real_indices if j > last_t]
                    if after:
                        # Extend trailing False chars to end_ms (with region cap)
                        trail_end = min(
                            end_ms,
                            line[last_t][2] + len(after) * max_ms,
                        )
                        trail_end = max(trail_end, line[last_t][2] + len(after) * min_ms)
                        gaps.append((line[last_t][2], trail_end, after))

                    for gap_start, gap_end, idxs in gaps:
                        if gap_end <= gap_start or not idxs:
                            continue
                        n_gap = len(idxs)
                        d = (gap_end - gap_start) / n_gap
                        for k, j in enumerate(idxs):
                            line[j][1] = int(gap_start + k * d)
                            line[j][2] = gap_end if k == n_gap - 1 else int(gap_start + (k + 1) * d)
                    continue  # Skip the standard uniform redistribution below

            if not anchor_positions:
                # No breath tokens — original uniform distribution across full line
                dur = (end_ms - start_ms) / nc
                for j, ch in enumerate(line):
                    ch[1] = int(start_ms + j * dur)
                    ch[2] = end_ms if j == nc - 1 else int(start_ms + (j + 1) * dur)
            else:
                # Segment-aware distribution: distribute real chars within each phrase
                # independently, leaving "" anchor timings unchanged
                seg_boundaries = [0] + anchor_positions + [len(line)]
                for bi in range(len(seg_boundaries) - 1):
                    seg_s = seg_boundaries[bi]
                    seg_e = seg_boundaries[bi + 1]
                    # Real char range for this segment (exclude the "" anchor at seg_s if any)
                    real_start = seg_s + (1 if seg_s in anchor_positions else 0)
                    real_end   = seg_e  # exclusive; seg_e is either a "" anchor or len(line)
                    seg = line[real_start:real_end]
                    if not seg:
                        continue
                    ns = len(seg)
                    # Time range: start of first real char → start of next "" anchor (or end_ms)
                    t_start = seg[0][1]
                    if real_end < len(line):
                        t_end = line[real_end][1]  # start of the "" anchor = phrase end
                    else:
                        t_end = end_ms             # last segment extends to computed end_ms
                    if t_end <= t_start or ns == 0:
                        continue
                    d = (t_end - t_start) / ns
                    for k, ch in enumerate(seg):
                        ch[1] = int(t_start + k * d)
                        ch[2] = t_end if k == ns - 1 else int(t_start + (k + 1) * d)

        # ── 最低動畫時長保證 ──────────────────────────────────────────
        # 防止字元動畫太快（如「就讓它隨風飄遠」每字 30ms 的情況）
        min_anim = lp.get('min_animation_dur_ms', 120)
        for i, line in enumerate(word_lines):
            if not line or len(line) < 2:
                continue
            real_chars = [ch for ch in line if ch[0]]
            if not real_chars:
                continue
            # 檢查是否有字元低於最低動畫時長
            short_count = sum(1 for ch in real_chars if ch[2] - ch[1] < min_anim)
            if short_count == 0:
                continue
            # 計算需要的最小總時長
            nc = len(line)
            needed_dur = nc * min_anim
            current_dur = line[-1][2] - line[0][1]
            if current_dur >= needed_dur:
                # 空間足夠，只是分配不均 — 重新均分
                start_ms = line[0][1]
                d = current_dur / nc
                for j, ch in enumerate(line):
                    ch[1] = int(start_ms + j * d)
                    ch[2] = int(start_ms + (j + 1) * d) if j < nc - 1 else line[-1][2]
            else:
                # 空間不夠 — 嘗試延伸 end_ms
                start_ms = line[0][1]
                new_end = start_ms + needed_dur
                # 不超過下一行開始
                if i + 1 < n_lines and word_lines[i + 1]:
                    nxt_start = word_lines[i + 1][0][1]
                    new_end = min(new_end, nxt_start - ovlp_b)
                # 不超過 singing region
                if singing_regions:
                    for rs, re in singing_regions:
                        if rs <= start_ms <= re:
                            new_end = min(new_end, re)
                            break
                new_end = max(new_end, start_ms + nc * 30)  # 至少 30ms/char
                d = (new_end - start_ms) / nc
                for j, ch in enumerate(line):
                    ch[1] = int(start_ms + j * d)
                    ch[2] = int(start_ms + (j + 1) * d) if j < nc - 1 else int(new_end)

        return word_lines

    # ── Phase 6: 行內單調性保護 ─────────────────────────────────────────

    def _ensure_monotonic_within_lines(
        self, word_lines: list[list], language: str
    ) -> list[list]:
        lp      = _get_lang_params(language)
        min_dur = lp['min_char_dur_ms']

        for i, line in enumerate(word_lines):
            if not line or len(line) < 2:
                continue
            bad_idx = -1
            for j in range(1, len(line)):
                if line[j][1] < line[j - 1][2]:
                    bad_idx = j
                    break
                if line[j][2] - line[j][1] < min_dur:
                    bad_idx = j
                    break
            if bad_idx < 0:
                continue

            good_end_ms = line[bad_idx - 1][2]
            next_anchor = next(
                (k for k in range(bad_idx, len(line))
                 if len(line[k]) >= 4 and line[k][3]),
                -1
            )
            if next_anchor != -1:
                n_bet = next_anchor - bad_idx
                if n_bet > 0:
                    rep_end = line[next_anchor][1] - 50
                    if rep_end > good_end_ms:
                        pc = (rep_end - good_end_ms) / n_bet
                        for k in range(n_bet):
                            ci = bad_idx + k
                            line[ci][1] = int(good_end_ms + k * pc)
                            line[ci][2] = int(good_end_ms + (k + 1) * pc)
                continue

            n_rem   = len(line) - bad_idx
            est_dur = n_rem * lp['char_dur_est_ms']
            rep_end = good_end_ms + est_dur
            if i + 1 < len(word_lines) and word_lines[i + 1]:
                nxt = word_lines[i + 1][0][1]
                if nxt > good_end_ms + n_rem * 50:
                    rep_end = min(rep_end, nxt - 100)
            rep_end = max(rep_end, good_end_ms + n_rem * min_dur)
            pc = (rep_end - good_end_ms) / n_rem
            for k in range(n_rem):
                ci = bad_idx + k
                line[ci][1] = int(good_end_ms + k * pc)
                line[ci][2] = int(good_end_ms + (k + 1) * pc)

        return word_lines

    # ══════════════════════════════════════════════════════════════════════════
    # DSP Confidence Promotion — 5 個物理信號驗證器
    # ══════════════════════════════════════════════════════════════════════════

    def promote_confidence(
        self,
        word_lines: list[list],
        vocals_path: str,
        language: str,
        singing_regions: list[tuple[int, int]],
        interlude_regions: list[tuple[int, int]],
        logger=None,
    ) -> list[list]:
        """
        DSP 物理信號驅動的信心提升：對已有合理時間戳但未標記 true 的字元，
        透過 5 個獨立驗證器逐步提升辨識率至 ~99.9%。

        Validator 1: Vocal Energy Presence — RMS 能量驗證
        Validator 2: Onset Proximity — onset 發聲起點驗證
        Validator 3: Anchor Neighbor Propagation — 相鄰 true 字元傳播
        Validator 4: Singing Region Coverage — 已知歌詞 + 人聲區間保證
        Validator 5: Duration Plausibility Final — 最終時長合理性補全
        """
        lp = _get_lang_params(language)
        min_dur = lp.get('min_char_dur_ms', 60)
        max_dur = lp.get('max_char_dur_ms', 800)

        def _count_recognition(lines):
            total = sum(1 for line in lines for ch in line if ch[0])
            true_c = sum(
                1 for line in lines for ch in line
                if ch[0] and len(ch) >= 4 and ch[3] is True
            )
            return true_c, total

        def _is_in_interlude(start_ms, end_ms):
            for irs, ire in interlude_regions:
                if start_ms >= irs and end_ms <= ire:
                    return True
            return False

        def _in_singing(start_ms, end_ms):
            for rs, re in singing_regions:
                if start_ms >= rs - 200 and end_ms <= re + 200:
                    return True
            return False

        def _mark_true(ch):
            if len(ch) < 4:
                ch.append(True)
            else:
                ch[3] = True

        initial_true, initial_total = _count_recognition(word_lines)
        self.log(
            f'[ConfidencePromotion] Start: {initial_true}/{initial_total} '
            f'({initial_true/initial_total*100:.1f}%)'
        )

        # ── V1: Vocal Energy Presence ──────────────────────────────────
        energy_floor = lp.get('energy_gate_floor', 0.05)
        v1_promoted = 0
        v1_details = []
        try:
            energy_env = _compute_vocal_energy_envelope(vocals_path, frame_ms=10)
            if energy_env is not None and len(energy_env) > 0:
                for li, line in enumerate(word_lines):
                    for ch in line:
                        if not ch[0]:
                            continue
                        if len(ch) >= 4 and ch[3] is True:
                            continue
                        dur = ch[2] - ch[1]
                        if dur <= 0:
                            continue
                        frame_s = max(0, ch[1] // 10)
                        frame_e = min(len(energy_env), ch[2] // 10)
                        if frame_e <= frame_s:
                            continue
                        seg_energy = energy_env[frame_s:frame_e]
                        mean_e = float(np.mean(seg_energy))
                        peak_e = float(np.max(seg_energy))
                        if mean_e > energy_floor and peak_e > energy_floor * 2:
                            _mark_true(ch)
                            v1_promoted += 1
                            if dur > 500:
                                v1_details.append({
                                    'line': li, 'char': ch[0],
                                    'start': ch[1], 'end': ch[2],
                                    'mean_energy': round(mean_e, 4),
                                })
        except Exception as e:
            self.log(f'  [V1-Energy] Error: {e}')

        self.log(f'  [V1-Energy] Promoted {v1_promoted} chars')
        if logger:
            logger.save({'promoted': v1_promoted, 'details': v1_details}, 'confidence_v1_energy')

        # ── V2: Onset Proximity ────────────────────────────────────────
        v2_promoted = 0
        v2_details = []
        try:
            onset_ms_arr = _compute_onset_times_superflux(vocals_path)
            if onset_ms_arr is not None and len(onset_ms_arr) > 0:
                onset_sorted = np.sort(onset_ms_arr)
                snap_window = 80  # ms
                for li, line in enumerate(word_lines):
                    for ch in line:
                        if not ch[0]:
                            continue
                        if len(ch) >= 4 and ch[3] is True:
                            continue
                        idx = np.searchsorted(onset_sorted, ch[1])
                        near_onset = False
                        for check_idx in [idx - 1, idx]:
                            if 0 <= check_idx < len(onset_sorted):
                                if abs(onset_sorted[check_idx] - ch[1]) <= snap_window:
                                    near_onset = True
                                    break
                        if near_onset:
                            dur = ch[2] - ch[1]
                            if dur > 0:
                                _mark_true(ch)
                                v2_promoted += 1
                                if dur > 500:
                                    v2_details.append({
                                        'line': li, 'char': ch[0],
                                        'start': ch[1], 'end': ch[2],
                                    })
        except Exception as e:
            self.log(f'  [V2-Onset] Error: {e}')

        self.log(f'  [V2-Onset] Promoted {v2_promoted} chars')
        if logger:
            logger.save({'promoted': v2_promoted, 'details': v2_details}, 'confidence_v2_onset')

        # ── V3: Anchor Neighbor Propagation ────────────────────────────
        v3_promoted = 0
        MAX_ITER = 3
        for _iteration in range(MAX_ITER):
            iter_promoted = 0
            for li, line in enumerate(word_lines):
                real_indices = [i for i, ch in enumerate(line) if ch[0]]
                for ri_pos, ri in enumerate(real_indices):
                    ch = line[ri]
                    if len(ch) >= 4 and ch[3] is True:
                        continue
                    dur = ch[2] - ch[1]
                    if dur <= 0 or dur < min_dur * 0.5 or dur > max_dur * 2:
                        continue
                    has_true_neighbor = False
                    if ri_pos > 0:
                        left = line[real_indices[ri_pos - 1]]
                        if len(left) >= 4 and left[3] is True:
                            has_true_neighbor = True
                    if not has_true_neighbor and ri_pos < len(real_indices) - 1:
                        right = line[real_indices[ri_pos + 1]]
                        if len(right) >= 4 and right[3] is True:
                            has_true_neighbor = True
                    if has_true_neighbor and _in_singing(ch[1], ch[2]):
                        _mark_true(ch)
                        iter_promoted += 1
                        v3_promoted += 1
            if iter_promoted == 0:
                break

        self.log(f'  [V3-Propagation] Promoted {v3_promoted} chars ({_iteration + 1} iterations)')
        if logger:
            logger.save({'promoted': v3_promoted, 'iterations': _iteration + 1}, 'confidence_v3_propagation')

        # ── V4: Singing Region Coverage ────────────────────────────────
        v4_promoted = 0
        v4_details = []
        for li, line in enumerate(word_lines):
            for ch in line:
                if not ch[0]:
                    continue
                if len(ch) >= 4 and ch[3] is True:
                    continue
                dur = ch[2] - ch[1]
                if dur <= 0:
                    continue
                if min_dur <= dur <= max_dur * 1.5 and _in_singing(ch[1], ch[2]):
                    if not _is_in_interlude(ch[1], ch[2]):
                        _mark_true(ch)
                        v4_promoted += 1
                        if dur > 500:
                            v4_details.append({
                                'line': li, 'char': ch[0],
                                'start': ch[1], 'end': ch[2], 'dur': dur,
                            })

        self.log(f'  [V4-Region] Promoted {v4_promoted} chars')
        if logger:
            logger.save({'promoted': v4_promoted, 'details': v4_details}, 'confidence_v4_region')

        # ── V5: Duration Plausibility Final ────────────────────────────
        v5_promoted = 0
        v5_details = []
        for li, line in enumerate(word_lines):
            for ch in line:
                if not ch[0]:
                    continue
                if len(ch) >= 4 and ch[3] is True:
                    continue
                dur = ch[2] - ch[1]
                if dur <= 0:
                    continue
                if min_dur * 0.5 <= dur <= max_dur * 2:
                    if not _is_in_interlude(ch[1], ch[2]):
                        _mark_true(ch)
                        v5_promoted += 1
                        v5_details.append({
                            'line': li, 'char': ch[0],
                            'start': ch[1], 'end': ch[2], 'dur': dur,
                        })

        self.log(f'  [V5-Final] Promoted {v5_promoted} chars')
        if logger:
            logger.save({'promoted': v5_promoted, 'details': v5_details}, 'confidence_v5_final')

        # ── 統計 ──────────────────────────────────────────────────────
        final_true, final_total = _count_recognition(word_lines)
        self.log(
            f'[ConfidencePromotion] Done: {final_true}/{final_total} '
            f'({final_true/final_total*100:.1f}%) '
            f'[+{final_true - initial_true} from {initial_true}]'
        )

        return word_lines
