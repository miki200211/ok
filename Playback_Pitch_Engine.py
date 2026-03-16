"""即時音高偵測與 JOYSOUND 風格評分系統 — PitchDetector、ScoringEngine、Vibrato/Kobushi 技巧分析。"""

import json
import math
import os
import statistics
import wave
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from PyQt6.QtCore import QObject, QThread, pyqtSignal

from Core_Backend import get_cache_path, get_text, load_config


# ══════════════════════════════════════════════════════════════════════════════
# JOYSOUND Scoring Constants
# 採点基準: 音程(40%) 安定感(30%) 抑揚(15%) ロングトーン(10%) テクニック(5%)
# ══════════════════════════════════════════════════════════════════════════════

# 音程ゲージのティア (semitone tolerance → score, tier name)
_JOYSOUND_TIERS = [
    (0.25, 100.0, "rainbow"),  # 完璧 ≤0.25 st
    (0.50,  85.0, "gold"),     # 優良 ≤0.50 st
    (1.00,  60.0, "silver"),   # 良好 ≤1.00 st
    (2.00,  25.0, "white"),    # 可   ≤2.00 st
]

# 採点ウェイト
_W_PITCH      = 0.40  # 音程
_W_STABILITY  = 0.30  # 安定感
_W_EXPRESSION = 0.15  # 抑揚
_W_LONG_TONE  = 0.10  # ロングトーン
_W_TECHNIQUE  = 0.05  # テクニック


def _classify_tier(diff: float) -> tuple[float, str]:
    """Return (score, tier_name) for a given semitone deviation."""
    for threshold, score, name in _JOYSOUND_TIERS:
        if diff <= threshold:
            return score, name
    return 0.0, "miss"


# ══════════════════════════════════════════════════════════════════════════════
# Technique Detector
# (merged from technique_detector.py)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class VibratoEvent:
    start_idx: int
    end_idx: int
    rate_hz: float
    extent_semitones: float


@dataclass
class KobushiEvent:
    idx: int
    extent_semitones: float


@dataclass
class TechniqueResult:
    vibrato_events: list[VibratoEvent] = field(default_factory=list)
    kobushi_events: list[KobushiEvent] = field(default_factory=list)
    stability_score: float = 0.0
    vibrato_score: float = 0.0
    expression_score: float = 0.0


# ── Vibrato detection ─────────────────────────────────────────

def detect_vibrato(
    midi_values: list[float],
    frame_interval_ms: float = 50.0,
    min_cycles: int = 3,
    min_rate_hz: float = 4.0,
    max_rate_hz: float = 8.0,
    min_extent_st: float = 0.3,
    max_extent_st: float = 2.0,
) -> list[VibratoEvent]:
    n = len(midi_values)
    if n < 6:
        return []

    # 計算導數，略過靜音 (0)
    deriv = []
    for i in range(n - 1):
        a, b = midi_values[i], midi_values[i + 1]
        if a <= 0 or b <= 0:
            deriv.append(0.0)
        else:
            deriv.append(b - a)

    # 找出導數的過零點 (zero crossings)
    crossings: list[int] = []
    for i in range(len(deriv) - 1):
        if deriv[i] == 0 or deriv[i + 1] == 0:
            continue
        if (deriv[i] > 0 and deriv[i + 1] < 0) or (deriv[i] < 0 and deriv[i + 1] > 0):
            crossings.append(i)

    if len(crossings) < min_cycles * 2:
        return []

    # 將具有一致震盪頻率的連續過零點分組
    events: list[VibratoEvent] = []
    run_start = 0

    for i in range(1, len(crossings)):
        half_period_frames = crossings[i] - crossings[i - 1]
        if half_period_frames <= 0:
            continue
        full_period_ms = 2 * half_period_frames * frame_interval_ms
        rate_hz = 1000.0 / full_period_ms

        in_range = min_rate_hz <= rate_hz <= max_rate_hz

        if not in_range:
            # 檢查我們是否累積了足夠的過零點來構成抖音
            run_len = i - run_start
            if run_len >= min_cycles * 2:
                _try_add_vibrato(
                    events, midi_values, crossings, run_start, i,
                    frame_interval_ms, min_extent_st, max_extent_st,
                    min_rate_hz, max_rate_hz,
                )
            run_start = i

    # 檢查最後一個連續段落
    run_len = len(crossings) - run_start
    if run_len >= min_cycles * 2:
        _try_add_vibrato(
            events, midi_values, crossings, run_start, len(crossings),
            frame_interval_ms, min_extent_st, max_extent_st,
            min_rate_hz, max_rate_hz,
        )

    return events


def _try_add_vibrato(
    events, midi_values, crossings, run_start, run_end,
    frame_interval_ms, min_extent_st, max_extent_st,
    min_rate_hz, max_rate_hz,
):
    start_idx = crossings[run_start]
    end_idx = crossings[run_end - 1]

    # 計算抖音幅度 (extent)
    segment = [v for v in midi_values[start_idx:end_idx + 1] if v > 0]
    if not segment:
        return
    extent = max(segment) - min(segment)

    if extent < min_extent_st or extent > max_extent_st:
        return

    # 計算平均頻率 (rate)
    rates = []
    for i in range(run_start + 1, run_end):
        hp = crossings[i] - crossings[i - 1]
        if hp > 0:
            rates.append(1000.0 / (2 * hp * frame_interval_ms))
    if not rates:
        return
    avg_rate = sum(rates) / len(rates)

    if min_rate_hz <= avg_rate <= max_rate_hz:
        events.append(VibratoEvent(start_idx, end_idx, round(avg_rate, 1), round(extent, 2)))


# ── Kobushi / Glissando detection ─────────────────────────────

def detect_kobushi(
    midi_values: list[float],
    frame_interval_ms: float = 50.0,
    min_extent_st: float = 2.0,
    max_duration_frames: int = 6,
) -> list[KobushiEvent]:
    n = len(midi_values)
    events: list[KobushiEvent] = []
    i = 0
    while i <= n - max_duration_frames:
        window = midi_values[i: i + max_duration_frames]

        # 如果視窗內有任何靜音則略過
        if any(v <= 0 for v in window):
            i += 1
            continue

        baseline = (window[0] + window[-1]) / 2.0
        peak_dev = max(abs(v - baseline) for v in window)

        # 檢查回歸條件：音高回到接近起始點的位置
        if peak_dev >= min_extent_st and abs(window[-1] - window[0]) < 0.5:
            center = i + max_duration_frames // 2
            events.append(KobushiEvent(center, round(peak_dev, 2)))
            i += max_duration_frames  # 在這次偵測後跳過對應的幀數
        else:
            i += 1

    return events


# ── Stability assessment ──────────────────────────────────────

def compute_stability(
    user_midi: list[float],
    ref_midi: list[float],
    tolerance_st: float = 1.5,
) -> float:
    """
    安定感 (Stability): measures how steady the pitch is when the user is on-pitch.
    Only frames within tolerance are included; then we penalize variance of those frames.
    Stricter threshold (1.5 st) and harsher std penalty match JOYSOUND's standards.
    """
    in_tune: list[float] = []
    for i in range(min(len(user_midi), len(ref_midi))):
        u, r = user_midi[i], ref_midi[i]
        if u <= 0 or r <= 0:
            continue
        diff = abs(u - r)
        if diff <= tolerance_st:
            in_tune.append(u)  # collect raw user pitch (not the error)

    if len(in_tune) < 10:
        return 50.0

    mean_u = sum(in_tune) / len(in_tune)
    variance = sum((v - mean_u) ** 2 for v in in_tune) / len(in_tune)
    stdev = math.sqrt(variance)

    # JOYSOUND-style: std > 0.8 st → score drops sharply
    return max(0.0, min(100.0, 100.0 * (1.0 - stdev / 0.8)))


# ── Aggregate ─────────────────────────────────────────────────

def analyze_techniques(
    user_midi_buffer: list[float],
    ref_midi_buffer: list[float],
    frame_interval_ms: float = 50.0,
) -> TechniqueResult:
    vib_events = detect_vibrato(user_midi_buffer, frame_interval_ms)
    kob_events = detect_kobushi(user_midi_buffer, frame_interval_ms)
    stability = compute_stability(user_midi_buffer, ref_midi_buffer)

    # テクニック: vibrato quality score
    # JOYSOUND rewards rate 5-7Hz, extent 0.5-1.5 st, duration
    vib_score = 0.0
    for v in vib_events:
        duration_s = (v.end_idx - v.start_idx) * frame_interval_ms / 1000.0
        rate_q = max(0.0, 1.0 - abs(v.rate_hz - 6.0) / 3.0)
        extent_q = (
            min(1.0, v.extent_semitones / 0.5) if v.extent_semitones < 1.0
            else max(0.0, 1.0 - (v.extent_semitones - 1.0))
        )
        dur_q = min(1.0, duration_s / 2.5)
        vib_score += 30.0 * rate_q * extent_q * dur_q
    vib_score = min(100.0, vib_score)

    # 抑揚 (Expression/Dynamics): kobushi ornaments + melodic dynamic range
    # JOYSOUND 抑揚 rewards singing with variation in pitch contour movement
    expr_score = min(50.0, len(kob_events) * 12.0)
    voiced = [v for v in user_midi_buffer if v > 0]
    if len(voiced) > 10:
        dynamic_range = max(voiced) - min(voiced)
        # Melodic range: reward variation up to ~12 st (one octave)
        range_bonus = min(50.0, dynamic_range * 3.0)
        expr_score = min(100.0, expr_score + range_bonus)

    return TechniqueResult(
        vibrato_events=vib_events,
        kobushi_events=kob_events,
        stability_score=round(stability, 1),
        vibrato_score=round(vib_score, 1),
        expression_score=round(expr_score, 1),
    )


# ══════════════════════════════════════════════════════════════════════════════
# Pitch Analyzer (offline)
# (merged from pitch_analyzer.py)
# ══════════════════════════════════════════════════════════════════════════════



# ══════════════════════════════════════════════════════════════════════════════
# Real-time Pitch Detector (microphone via Qt)
# (merged from pitch_detector.py)
# ══════════════════════════════════════════════════════════════════════════════

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def _freq_to_note(freq: float) -> str:
    """將頻率 (Hz) 轉換為如 'A4' 的音符名稱。"""
    if freq <= 0:
        return ""
    midi_note = round(12 * np.log2(freq / 440.0) + 69)
    note_name = NOTE_NAMES[midi_note % 12]
    octave = (midi_note // 12) - 1
    return f"{note_name}{octave}"


def _detect_pitch(audio_chunk: np.ndarray, sample_rate: int) -> tuple[float, str]:
    """
    使用自相關 (autocorrelation) 從單聲道音訊區塊中偵測音高。

    返回 (頻率_hz, 音符名稱_note_name)。若未偵測到音高則返回 (0.0, "")。

    強化了動態閾值，可過濾雜訊和微弱訊號。
    """
    # 套用平滑窗 (Windowing)
    windowed = audio_chunk * np.hanning(len(audio_chunk))

    # 檢查能量基準 — 如果 RMS 過低則拒絕處理 (背景底噪)
    rms = np.sqrt(np.mean(windowed ** 2))
    if rms < 0.015:
        return (0.0, "")

    # 自相關 (Autocorrelation)
    corr = np.correlate(windowed, windowed, mode='full')
    corr = corr[len(corr) // 2:]
    corr = corr / (corr[0] + 1e-10)

    # 在人類歌唱音域 (80Hz ~ 800Hz) 尋找峰值
    min_lag = sample_rate // 800   # 頻率上限對應的最小延遲
    max_lag = sample_rate // 80    # 頻率下限對應的最大延遲
    max_lag = min(max_lag, len(corr) - 1)

    if min_lag >= max_lag:
        return (0.0, "")

    search_region = corr[min_lag:max_lag + 1]
    if len(search_region) == 0:
        return (0.0, "")

    peak_idx = np.argmax(search_region) + min_lag

    # 動態信心閾值：較弱的訊號需要更高的自相關係數
    # 這樣可以防止在使用者未唱歌時產生虛假音高 (ghost pitches)
    min_confidence = 0.35 + max(0.0, (0.03 - rms) * 5.0)  # 音量越小閾值越高
    min_confidence = min(min_confidence, 0.6)

    if corr[peak_idx] < min_confidence:
        return (0.0, "")

    frequency = sample_rate / peak_idx
    note_name = _freq_to_note(frequency)
    return (frequency, note_name)


class _MicWorker(QObject):
    """運行於 QThread，讀取麥克風輸入並發送音高資料。

    使用中位數濾波緩衝區（長度 3-5）來平滑八度音跳躍，
    並過濾自相關音高偵測器產生的異常尖峰。
    """
    pitch_detected = pyqtSignal(float, str)
    error_occurred = pyqtSignal(str)
    finished = pyqtSignal()

    # 中位數濾波緩衝區大小 (3 = 延遲最小, 5 = 更平滑)
    MEDIAN_BUF_SIZE = 3

    def __init__(self, sample_rate=44100, buffer_size=2048, device_id=None):
        super().__init__()
        self.sample_rate = sample_rate
        self.buffer_size = buffer_size
        self.device_id = device_id
        self._running = False

        # 用於中位數濾波的固定大小緩衝區 (儲存 MIDI 音符值)
        self._midi_buf: deque = deque(maxlen=self.MEDIAN_BUF_SIZE)

    def _median_filter(self, freq: float) -> tuple[float, str]:
        """套用中位數濾波器以減少八度音跳躍與異常尖峰。

        將頻率轉換為 MIDI 數值進行濾波，接著轉回頻率。
        遇到靜音 (0.0) 時會清空緩衝區，以避免新音符開始時產生延遲。
        """
        if freq <= 0:
            # Silence: clear buffer so the next real note isn't delayed
            self._midi_buf.clear()
            return (0.0, "")

        midi = 69.0 + 12.0 * math.log2(freq / 440.0)
        self._midi_buf.append(midi)

        if len(self._midi_buf) < 2:
            # 樣本數尚未足夠 — 直接發送原始數值
            smoothed_midi = midi
        else:
            smoothed_midi = statistics.median(self._midi_buf)

        smoothed_freq = 440.0 * (2.0 ** ((smoothed_midi - 69.0) / 12.0))
        note_name = _freq_to_note(smoothed_freq)
        return (smoothed_freq, note_name)

    def run(self):
        try:
            import sounddevice as sd
        except ImportError:
            self.error_occurred.emit("sounddevice not installed")
            self.finished.emit()
            return

        self._running = True
        self._midi_buf.clear()

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype='float32',
                blocksize=self.buffer_size,
                device=self.device_id
            ) as stream:
                while self._running:
                    data, _ = stream.read(self.buffer_size)
                    chunk = data[:, 0]  # 單聲道 (mono)
                    raw_freq, _ = _detect_pitch(chunk, self.sample_rate)

                    # 套用中位數濾波器來平滑八度音跳躍
                    smoothed_freq, smoothed_note = self._median_filter(raw_freq)
                    self.pitch_detected.emit(smoothed_freq, smoothed_note)
        except Exception as e:
            self.error_occurred.emit(str(e))

        self.finished.emit()

    def stop(self):
        self._running = False


class PitchDetector(QObject):
    """透過麥克風輸入進行即時音高偵測。"""
    pitch_detected = pyqtSignal(float, str)  # (frequency_hz, note_name)
    error_occurred = pyqtSignal(str)

    def __init__(self, sample_rate=44100, buffer_size=2048, device_id=None, parent=None):
        super().__init__(parent)
        self._thread = None
        self._worker = None
        self._sample_rate = sample_rate
        self._buffer_size = buffer_size
        self._device_id = device_id

    def start(self):
        if self._thread and self._thread.isRunning():
            return

        self._thread = QThread()
        self._worker = _MicWorker(self._sample_rate, self._buffer_size, self._device_id)
        self._worker.moveToThread(self._thread)

        # 訊號連接
        self._thread.started.connect(self._worker.run)
        self._worker.pitch_detected.connect(self.pitch_detected.emit)
        self._worker.error_occurred.connect(self.error_occurred.emit)
        self._worker.finished.connect(self._thread.quit)

        self._thread.start()

    def stop(self):
        if self._worker:
            self._worker.stop()
        if self._thread and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(2000)

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()


# ══════════════════════════════════════════════════════════════════════════════
# Scoring Engine
# (merged from scoring_engine.py)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ScoreResult:
    # ── JOYSOUND 5 categories ──────────────────────────────────
    pitch_score: float = 0.0        # 音程       40%
    stability_score: float = 0.0   # 安定感     30%
    expression_score: float = 0.0  # 抑揚       15%
    rhythm_score: float = 0.0      # ロングトーン 10%  (field reused)
    vibrato_score: float = 0.0     # テクニック   5%  (field reused)
    overall_score: float = 0.0
    rank: str = "E"
    technique_result: TechniqueResult | None = None
    # 音程ゲージの内訳 (rainbow/gold/silver/white/miss frame counts)
    tier_counts: dict = field(default_factory=lambda: {
        "rainbow": 0, "gold": 0, "silver": 0, "white": 0, "miss": 0
    })

    @property
    def perfect_ratio(self) -> float:
        """Rainbow + gold frames as a fraction of total reference frames."""
        total = sum(self.tier_counts.values())
        if total == 0:
            return 0.0
        return (self.tier_counts["rainbow"] + self.tier_counts["gold"]) / total

    def radar_values(self, lang: str | None = None) -> list[tuple[str, float]]:
        if lang is None:
            lang = load_config().get("language", "en")
        return [
            (get_text("radar_pitch", lang), self.pitch_score),
            (get_text("radar_stability", lang), self.stability_score),
            (get_text("radar_expression", lang), self.expression_score),
            (get_text("radar_long_tone", lang), self.rhythm_score),
            (get_text("radar_technique", lang), self.vibrato_score),
        ]


class ScoringEngine:
    """
    用法：
        engine = ScoringEngine()
        engine.set_reference(pitches)        # [[ms, midi], ...] (參考音高)
        engine.feed_user_pitch(ms, freq_hz)  # 播放期間輸入使用者音高
        result = engine.finalize()           # 歌曲結束時結算成績
    """

    FRAME_MS = 50
    KEY_SHIFT_LIMIT_MS = 5000

    def __init__(self):
        self._reference: list[list] = []
        self._user_pitches: list[tuple[int, float]] = []  # (ms, raw_midi)
        self._ref_lookup: dict[int, float] = {}
        self._lyric_intervals: list[tuple[int, int]] = []

        # 移調偵測 (Key Shift Detection)
        self._key_shift = 0.0
        self._shift_candidates = []
        self._has_detected_key_shift = False

        # 即時偏差 (用於視覺反饋)
        self.last_deviation = 0.0

        # Logger (可透過 set_logger() 在歌曲確定後設置)
        self._logger = None

    def set_logger(self, logger) -> None:
        """設置 StepLogger（Playback/scoring.json），在播放開始時呼叫。"""
        self._logger = logger

    def set_reference(self, pitches: list[list], word_lines: list[list] = None):
        """
        設置標準答案與歌詞區間。
        """
        self._reference = pitches
        self._ref_lookup.clear()
        for ms, midi in pitches:
            if midi > 0:
                idx = ms // self.FRAME_MS
                self._ref_lookup[idx] = midi

        if word_lines:
            self._lyric_intervals = []
            for line in word_lines:
                if not line: continue
                # line 為 [ [char, start, end], ... ]
                start = line[0][1]
                end = line[-1][2]
                self._lyric_intervals.append((start, end))
            self._lyric_intervals.sort()

    def _is_in_lyric(self, ms):
        if not self._lyric_intervals:
            # 若無歌詞資料，判斷參考音軌是否有音高
            return self._ref_lookup.get(ms // self.FRAME_MS, 0.0) > 0
        
        # 二分搜尋或簡單遍歷
        for start, end in self._lyric_intervals:
            if start <= ms <= end:
                return True
            if start > ms: break
        return False

    def feed_user_pitch(self, position_ms: int, frequency: float):
        if frequency <= 0:
            self.last_deviation = 0.0
            return

        # 1. 觸發規則：僅在歌詞或有參考音高的區間內計分
        if not self._is_in_lyric(position_ms):
            self.last_deviation = 0.0
            return

        midi = 69.0 + 12.0 * math.log2(frequency / 440.0)
        
        # 2. Key Shift 偵測 (前 5 秒)
        ref_midi = self._ref_lookup.get(position_ms // self.FRAME_MS, 0.0)
        if position_ms < self.KEY_SHIFT_LIMIT_MS:
            if ref_midi > 0:
                diff = midi - ref_midi
                self._shift_candidates.append(diff)
        elif not self._has_detected_key_shift and self._shift_candidates:
            # 結算移調：取中位數並四捨五入至半音
            self._key_shift = round(statistics.median(self._shift_candidates))
            self._has_detected_key_shift = True

        # 3. 計算即時偏差 (視覺軌跡轉換)
        if ref_midi > 0:
            # 考量移調後的補償
            self.last_deviation = midi - self._key_shift - ref_midi
        else:
            self.last_deviation = 0.0

        self._user_pitches.append((position_ms, midi))

    def finalize(self) -> ScoreResult:
        """
        JOYSOUND 分析採點結算。
        権重: 音程40% / 安定感30% / 抑揚15% / ロングトーン10% / テクニック5%
        """
        pitch_score, tier_counts = self._calc_pitch_score()
        long_tone_score = self._calc_long_tone_score()

        user_buf, ref_buf = self._build_aligned_buffers()
        comp_user_buf = [(v - self._key_shift if v > 0 else 0.0) for v in user_buf]
        tech = analyze_techniques(comp_user_buf, ref_buf, self.FRAME_MS)

        overall = (
            pitch_score      * _W_PITCH       # 音程       40%
            + tech.stability_score * _W_STABILITY  # 安定感     30%
            + tech.expression_score * _W_EXPRESSION # 抑揚       15%
            + long_tone_score * _W_LONG_TONE   # ロングトーン 10%
            + tech.vibrato_score * _W_TECHNIQUE # テクニック   5%
        )

        result = ScoreResult(
            pitch_score=round(pitch_score, 1),
            stability_score=round(tech.stability_score, 1),
            expression_score=round(tech.expression_score, 1),
            rhythm_score=round(long_tone_score, 1),   # フィールド流用
            vibrato_score=round(tech.vibrato_score, 1),
            overall_score=round(overall, 1),
            rank=self._score_to_rank(overall),
            technique_result=tech,
            tier_counts=tier_counts,
        )
        if self._logger:
            try:
                self._logger.save({
                    "overall": result.overall_score,
                    "rank": result.rank,
                    "breakdown": {
                        "pitch": result.pitch_score,
                        "stability": result.stability_score,
                        "expression": result.expression_score,
                        "long_tone": result.rhythm_score,
                        "vibrato": result.vibrato_score,
                    },
                    "tier_counts": result.tier_counts,
                    "key_shift": round(self._key_shift, 2),
                }, "scoring")
            except Exception:
                pass
        return result

    # ── internal ──────────────────────────────────────────────

    def _calc_pitch_score(self) -> tuple[float, dict]:
        """
        音程 (Pitch/Intonation) — JOYSOUND 方式。

        評估每一個參考音軌幀（而非每一個使用者發音幀）：
        - 使用者有唱 → 取附近 ±1 幀的最佳偏差，套用 JOYSOUND 分層評分。
        - 使用者沒唱 → miss (0 分)。
        這樣「唱錯位置不唱」與「唱了但音準差」都會扣分，符合 JOYSOUND 邏輯。
        """
        tier_counts = {"rainbow": 0, "gold": 0, "silver": 0, "white": 0, "miss": 0}
        if not self._ref_lookup:
            return 0.0, tier_counts

        # 建立使用者音高索引 (移調補償後)
        user_map: dict[int, list[float]] = {}
        for ms, midi in self._user_pitches:
            comp = midi - self._key_shift
            user_map.setdefault(ms // self.FRAME_MS, []).append(comp)

        total_score = 0.0
        n_frames = len(self._ref_lookup)

        for ref_idx, ref_midi in self._ref_lookup.items():
            # 在 ±1 幀內尋找與參考最接近的使用者音高
            best_diff: float | None = None
            for offset in (-1, 0, 1):
                candidates = user_map.get(ref_idx + offset)
                if candidates:
                    local_best = min(abs(c - ref_midi) for c in candidates)
                    if best_diff is None or local_best < best_diff:
                        best_diff = local_best

            if best_diff is None:
                tier_counts["miss"] += 1
            else:
                tier_score, tier_name = _classify_tier(best_diff)
                tier_counts[tier_name] += 1
                total_score += tier_score

        return total_score / max(n_frames, 1), tier_counts

    def _calc_long_tone_score(self) -> float:
        """
        ロングトーン (Long Tone): quality of sustained held notes.

        找出參考音軌中連續 ≥4 幀、音高變化 ≤0.4 半音的「長音區段」，
        評估使用者在這些區段的：
          1. 音準精確度 (accuracy) — 平均偏差
          2. 穩定度 (steadiness) — 音高標準差
        符合 JOYSOUND 對長音持續力的評核邏輯。
        """
        if not self._ref_lookup or not self._user_pitches:
            return 0.0

        MIN_RUN = 4  # ≥ 4 frames = ≥200 ms

        # 依幀序排列參考音高
        ref_sorted = sorted(self._ref_lookup.items())  # [(frame_idx, midi), ...]

        # 找出連續長音區段
        sustained: list[tuple[int, int, float]] = []  # (start_idx, end_idx, target_midi)
        i = 0
        while i < len(ref_sorted):
            j = i + 1
            while j < len(ref_sorted):
                prev_idx, prev_midi = ref_sorted[j - 1]
                curr_idx, curr_midi = ref_sorted[j]
                if curr_idx - prev_idx <= 2 and abs(curr_midi - prev_midi) <= 0.4:
                    j += 1
                else:
                    break
            run_len = j - i
            if run_len >= MIN_RUN:
                s_idx = ref_sorted[i][0]
                e_idx = ref_sorted[j - 1][0]
                target = sum(ref_sorted[k][1] for k in range(i, j)) / run_len
                sustained.append((s_idx, e_idx, target))
            i = j

        if not sustained:
            return 70.0  # 歌曲沒有明顯長音 → 給予中立分數

        # 建立使用者音高索引
        user_map: dict[int, list[float]] = {}
        for ms, midi in self._user_pitches:
            comp = midi - self._key_shift
            user_map.setdefault(ms // self.FRAME_MS, []).append(comp)

        region_scores: list[float] = []
        for s_idx, e_idx, target in sustained:
            notes: list[float] = []
            for fi in range(s_idx, e_idx + 1):
                for offset in (-1, 0, 1):
                    vals = user_map.get(fi + offset)
                    if vals:
                        best = min(vals, key=lambda v: abs(v - target))
                        if abs(best - target) < 2.5:
                            notes.append(best)
                        break

            if len(notes) < 2:
                region_scores.append(20.0)  # 長音沒唱 → 重扣
                continue

            mean_p = sum(notes) / len(notes)
            std_p = math.sqrt(sum((n - mean_p) ** 2 for n in notes) / len(notes))
            avg_dev = abs(mean_p - target)

            # 穩定度 + 音準各佔50%
            steadiness = max(0.0, 100.0 - std_p * 70.0)
            accuracy = max(0.0, 100.0 - avg_dev * 25.0)
            region_scores.append(steadiness * 0.5 + accuracy * 0.5)

        return min(100.0, sum(region_scores) / len(region_scores))

    def _build_aligned_buffers(self) -> tuple[list[float], list[float]]:
        if not self._reference:
            return [], []
        max_frame = len(self._reference)
        user_buf = [0.0] * max_frame
        ref_buf = [0.0] * max_frame

        for ms, midi in self._reference:
            idx = ms // self.FRAME_MS
            if 0 <= idx < max_frame:
                ref_buf[idx] = midi

        frame_accum: dict[int, list[float]] = {}
        for ms, midi in self._user_pitches:
            idx = ms // self.FRAME_MS
            if 0 <= idx < max_frame:
                frame_accum.setdefault(idx, []).append(midi)

        for idx, values in frame_accum.items():
            user_buf[idx] = sum(values) / len(values)

        return user_buf, ref_buf

    @staticmethod
    def _score_to_rank(score: float) -> str:
        """JOYSOUND-style rank: SS→S→A→B→C→D→E"""
        if score >= 95:
            return "SS"
        if score >= 90:
            return "S"
        if score >= 80:
            return "A"
        if score >= 70:
            return "B"
        if score >= 60:
            return "C"
        if score >= 50:
            return "D"
        return "E"
