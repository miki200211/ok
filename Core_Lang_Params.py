"""
共享語言參數與常數 (Shared Language Parameters & Constants)
================================================================
供 vad_engine / alignment_engine / postprocess_engine 共同使用。
"""

# ══════════════════════════════════════════════════════════════════════════════
# Per-language Parameters
# ══════════════════════════════════════════════════════════════════════════════

LANG_PARAMS: dict[str, dict] = {
    # ──────────────────────────────────────────────────────────────────────────
    # ja — 日文（v6 基準調教版）
    # ──────────────────────────────────────────────────────────────────────────
    'ja': {
        'vad_threshold':            0.35,   # 提高閾值：排除間奏樂器/殘響（原 0.20 太低）
        'min_silence_ms':           1000,   # >= 1s 靜音才切斷（舊版 hardcode 2000ms）
        'interlude_threshold_s':    6.0,
        'char_dur_est_ms':          150,
        'collapse_ms_per_char':     30,
        'max_char_dur_ms':          500,
        'min_char_dur_ms':          60,
        'whisper_lang':             'ja',
        'wav2vec2_lang':            'ja',
        # _uniform_char_distribution 動畫流暢參數
        'uniform_min_ms_per_char':      80,
        'uniform_max_ms_per_char':      600,
        'uniform_overlap_buffer_ms':    100,
        # beat-aware alignment 參數
        'beat_snap_window_ms':          60,   # ≤60ms 才吸附到 beat grid
        'beat_snap_enabled':            True,
        # breath gap detection (log-only)
        'breath_gap_min_ms':            300,
        'breath_gap_max_ms':            1500,
        # DSP 物理校正參數
        'energy_gate_floor':            0.05,   # RMS 能量閾值（歸一化 0~1）
        'energy_gate_min_frames':       3,      # 連續靜默幀數（30ms）
        'spectral_centroid_shift':      0.4,    # centroid 相對下降閾值
        'forced_realign_threshold':     0.4,    # True 比率低於此值觸發重對齊（降低以觸發更多 CTC 重對齊）
        'offset_snap_window_ms':        60,     # offset 吸附窗口
        # Forced alignment 信心閾值（已知歌詞場景，降低以提高辨識率）
        'whisperx_score_threshold':     0.05,   # WhisperX score >= 此值標記 true（原 0.2）
        'ctc_prob_threshold':           -5.0,   # CTC log-prob > 此值標記 true（原 -2.0）
        'min_animation_dur_ms':         100,    # 動畫最低字元時長（防止太快）
        'min_inter_phrase_gap_ms':      200,    # 行間最小間距（防偷跑）
        'breath_trim_min_dur_ms':      1200,    # 行首呼吸修剪觸發門檻
    },
    # ──────────────────────────────────────────────────────────────────────────
    # zh — 中文（初始值同 ja，可獨立調教）
    # ──────────────────────────────────────────────────────────────────────────
    'zh': {
        'vad_threshold':            0.38,   # 提高閾值：排除間奏鋼琴/殘響（原 0.20 太低）
        'min_silence_ms':           1000,   # >= 1s 靜音才切斷（舊版 hardcode 2000ms）
        'interlude_threshold_s':    6.0,
        'char_dur_est_ms':          150,
        'collapse_ms_per_char':     30,
        'max_char_dur_ms':          800,
        'min_char_dur_ms':          60,
        'whisper_lang':             'zh',
        'wav2vec2_lang':            'zh',
        'uniform_min_ms_per_char':      200,
        'uniform_max_ms_per_char':      1500,
        'uniform_overlap_buffer_ms':    100,
        'beat_snap_window_ms':          80,
        'beat_snap_enabled':            True,
        # breath gap detection (log-only)
        'breath_gap_min_ms':            400,
        'breath_gap_max_ms':            2000,
        # DSP 物理校正參數
        'energy_gate_floor':            0.05,
        'energy_gate_min_frames':       3,
        'spectral_centroid_shift':      0.4,
        'forced_realign_threshold':     0.4,    # 降低以觸發更多 CTC 重對齊
        'offset_snap_window_ms':        60,
        # Forced alignment 信心閾值
        'whisperx_score_threshold':     0.05,
        'ctc_prob_threshold':           -5.0,
        'min_animation_dur_ms':         120,    # 中文字動畫最低時長
        'min_inter_phrase_gap_ms':      300,    # 行間最小間距（防偷跑）
        'breath_trim_min_dur_ms':      1200,    # 行首呼吸修剪觸發門檻
    },
    # ──────────────────────────────────────────────────────────────────────────
    # nan — 台語 / 閩南語（Whisper / Wav2Vec2 fallback 用中文模型）
    # ──────────────────────────────────────────────────────────────────────────
    'nan': {
        'vad_threshold':            0.38,   # 同 zh：排除間奏殘響
        'min_silence_ms':           1000,
        'interlude_threshold_s':    6.0,
        'char_dur_est_ms':          180,
        'collapse_ms_per_char':     30,
        'max_char_dur_ms':          800,
        'min_char_dur_ms':          60,
        'whisper_lang':             'zh',
        'wav2vec2_lang':            'zh',
        'uniform_min_ms_per_char':      200,
        'uniform_max_ms_per_char':      1500,
        'uniform_overlap_buffer_ms':    100,
        'beat_snap_window_ms':          80,
        'beat_snap_enabled':            True,
        # breath gap detection (log-only)
        'breath_gap_min_ms':            400,
        'breath_gap_max_ms':            2000,
        # DSP 物理校正參數
        'energy_gate_floor':            0.05,
        'energy_gate_min_frames':       3,
        'spectral_centroid_shift':      0.4,
        'forced_realign_threshold':     0.4,
        'offset_snap_window_ms':        60,
        # Forced alignment 信心閾值
        'whisperx_score_threshold':     0.05,
        'ctc_prob_threshold':           -5.0,
        'min_animation_dur_ms':         120,
        'min_inter_phrase_gap_ms':      300,    # 行間最小間距（防偷跑）
        'breath_trim_min_dur_ms':      1200,    # 行首呼吸修剪觸發門檻
    },
    # ──────────────────────────────────────────────────────────────────────────
    # ko — 韓文
    # ──────────────────────────────────────────────────────────────────────────
    'ko': {
        'vad_threshold':            0.35,   # 提高閾值：排除間奏殘響
        'min_silence_ms':           1000,
        'interlude_threshold_s':    6.0,
        'char_dur_est_ms':          150,
        'collapse_ms_per_char':     30,
        'max_char_dur_ms':          500,
        'min_char_dur_ms':          60,
        'whisper_lang':             'ko',
        'wav2vec2_lang':            'ko',
        'uniform_min_ms_per_char':      80,
        'uniform_max_ms_per_char':      600,
        'uniform_overlap_buffer_ms':    100,
        'beat_snap_window_ms':          60,
        'beat_snap_enabled':            True,
        # breath gap detection (log-only)
        'breath_gap_min_ms':            350,
        'breath_gap_max_ms':            1800,
        # DSP 物理校正參數
        'energy_gate_floor':            0.05,
        'energy_gate_min_frames':       3,
        'spectral_centroid_shift':      0.4,
        'forced_realign_threshold':     0.4,
        'offset_snap_window_ms':        60,
        # Forced alignment 信心閾值
        'whisperx_score_threshold':     0.05,
        'ctc_prob_threshold':           -5.0,
        'min_animation_dur_ms':         100,
        'min_inter_phrase_gap_ms':      200,    # 행간 최소 간격
        'breath_trim_min_dur_ms':      1200,    # 행 시작 호흡 트림 임계값
    },
    # ──────────────────────────────────────────────────────────────────────────
    # en — 英文
    # ──────────────────────────────────────────────────────────────────────────
    'en': {
        'vad_threshold':            0.30,
        'min_silence_ms':           1500,   # 英語歌手換氣較長
        'interlude_threshold_s':    8.0,
        'char_dur_est_ms':          100,
        'collapse_ms_per_char':     25,
        'max_char_dur_ms':          700,
        'min_char_dur_ms':          40,
        'whisper_lang':             'en',
        'wav2vec2_lang':            'en',
        'uniform_min_ms_per_char':      80,
        'uniform_max_ms_per_char':      700,
        'uniform_overlap_buffer_ms':    100,
        'beat_snap_window_ms':          50,
        'beat_snap_enabled':            False,  # 英文字/詞邊界複雜，暫不啟用
        # breath gap detection (log-only)
        'breath_gap_min_ms':            350,
        'breath_gap_max_ms':            1800,
        # DSP 物理校正參數
        'energy_gate_floor':            0.05,
        'energy_gate_min_frames':       3,
        'spectral_centroid_shift':      0.4,
        'forced_realign_threshold':     0.4,
        'offset_snap_window_ms':        60,
        # Forced alignment 信心閾值
        'whisperx_score_threshold':     0.1,    # 英文略高於 CJK
        'ctc_prob_threshold':           -5.0,
        'min_animation_dur_ms':         80,
        'min_inter_phrase_gap_ms':      150,    # 行間最小間距（防偷跑）
        'breath_trim_min_dur_ms':      1500,    # Line-start breath trim threshold
    },
}

# CJK 語言集合（字元逐字拆分用）
_CJK_LANGS: set[str] = {'zh', 'ja', 'ko', 'nan'}

# Wav2Vec2 模型對照表（jonatasgrosman 高精度系列）
_WAV2VEC2_MODELS: dict[str, str] = {
    'ja': 'jonatasgrosman/wav2vec2-large-xlsr-53-japanese',
    'zh': 'jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn',
    'en': 'jonatasgrosman/wav2vec2-large-xlsr-53-english',
    # ko: whisperx 已內建 kresnik/wav2vec2-large-xlsr-korean，不需覆寫
}


def _get_lang_params(language: str) -> dict:
    """取得語言對應參數字典；未知語言 fallback 至英文。"""
    return LANG_PARAMS.get(language, LANG_PARAMS['en'])
