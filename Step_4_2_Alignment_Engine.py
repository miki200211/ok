"""
對齊引擎 (Alignment Engine)
================================================================
子步驟 3 + 4：Stable-ts (Whisper Turbo) 粗對齊 + WhisperX (Wav2Vec2) 音素級精細對齊

【改進要點】
  Stable-ts:
    - suppress_silence=True   → 允許 VAD 切出真實換氣空白，產生自然 Gap 供 "" 注入
    - word_timestamps=True    → 強制輸出字/詞級時間戳
    - max_initial_timestamp=0 → 不讓 Whisper 自動跳過前導靜音
    - temperature=0           → 確定性解碼（無隨機取樣抖動）
    - beam_size=5             → 更穩定的 beam search 輸出

  WhisperX:
    - CTC segmentation 模式：當 whisperx.align() 的 backtrack 失敗率過高時，
      嘗試以 ctc-segmentation 作為備選精細對齊（需安裝 ctc-segmentation）
    - 按語言分組批次載入 Wav2Vec2，避免反覆 VRAM 搬運

  v2 API:
    - run_stable_ts_v2(): 接受 PhraseSegment 列表（Region-Isolated 對齊）
    - refine_with_whisperx(): 擴展簽名支援 phrase_segments/micro_segments

【依賴】
  必需：stable-whisper, torch
  可選：whisperx, ctc-segmentation
"""
from __future__ import annotations

import copy
import os
import subprocess
import tempfile

import numpy as np
import torch
import stable_whisper

from Core_Lang_Params import _get_lang_params, _CJK_LANGS, _WAV2VEC2_MODELS
from Core_GPU_Scheduling import flush_gpu_memory, safe_load_model
from Step_1_Download import convert_to_traditional, _detect_line_language
from Step_4_1_VAD_Engine import is_in_singing


# ══════════════════════════════════════════════════════════════════════════════
# Subprocess Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _get_startupinfo():
    if os.name == 'nt':
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        return si
    return None


def _extract_audio_segment(
    wav_path: str,
    start_s: float,
    end_s:   float,
) -> str | None:
    """用 ffmpeg 擷取音訊片段，回傳暫存 WAV 路徑；失敗回傳 None。"""
    try:
        tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        tmp_path = tmp.name
        tmp.close()
        cmd = [
            'ffmpeg', '-nostdin', '-y',
            '-i', wav_path,
            '-ss', f'{start_s:.3f}',
            '-to', f'{end_s:.3f}',
            '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1',
            tmp_path,
        ]
        result = subprocess.run(
            cmd, capture_output=True,
            startupinfo=_get_startupinfo(),
            timeout=30,
        )
        if result.returncode == 0 and os.path.exists(tmp_path):
            return tmp_path
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        return None
    except Exception:
        return None


def _unlink_safe(path: str | None):
    if path and os.path.exists(path):
        try:
            os.unlink(path)
        except OSError:
            pass


def _create_vad_masked_audio(
    vocals_path: str,
    singing_regions: list[tuple[int, int]],
    fade_ms: float = 80.0,
) -> str | None:
    """
    建立 VAD 靜音遮罩版本的音頻：非人聲區間套用 volume=0。
    回傳暫存 WAV 路徑；失敗回傳 None（呼叫端 fallback 至原路徑）。

    純 VAD 驅動，無 LRC 依賴。
    目的：防止 stable-ts 將間奏中的 BS-Roformer 殘留 Echo 誤判為下一句人聲的開頭，
    消除因此產生的時間飄移（Temporal Drift）。
    """
    if not singing_regions:
        return None
    try:
        from Step_4_1_VAD_Engine import get_audio_duration_s
        dur_s = get_audio_duration_s(vocals_path)
        if dur_s <= 0:
            return None

        # singing_regions 的補集 → 需要靜音的時間區間（秒）
        singing_s = [(s / 1000.0, e / 1000.0) for s, e in singing_regions]
        silence_intervals: list[tuple[float, float]] = []
        cursor = 0.0
        for ss, se in singing_s:
            if ss > cursor + 0.05:          # > 50ms gap 才值得靜音
                silence_intervals.append((cursor, ss))
            cursor = max(cursor, se)
        if cursor < dur_s - 0.05:
            silence_intervals.append((cursor, dur_s))

        if not silence_intervals:
            return None

        # 組裝 FFmpeg volume filter：非人聲區 volume=0
        # fade_ms 淡入出避免硬切造成 click 干擾模型內部 VAD
        fade_s = fade_ms / 1000.0
        parts = []
        for s, e in silence_intervals:
            inner_s = s + fade_s
            inner_e = e - fade_s
            if inner_e > inner_s + 0.01:
                parts.append(
                    f"volume=enable='between(t,{inner_s:.3f},{inner_e:.3f})':volume=0"
                )
        if not parts:
            return None

        tmp = tempfile.NamedTemporaryFile(suffix='_vad_masked.wav', delete=False)
        tmp_path = tmp.name
        tmp.close()
        cmd = [
            'ffmpeg', '-nostdin', '-y', '-i', vocals_path,
            '-af', ','.join(parts),
            '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1',
            tmp_path,
        ]
        r = subprocess.run(
            cmd, capture_output=True,
            startupinfo=_get_startupinfo(), timeout=120,
        )
        if r.returncode == 0 and os.path.exists(tmp_path):
            return tmp_path
        _unlink_safe(tmp_path)
        return None
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# Result → word_lines Converter
# ══════════════════════════════════════════════════════════════════════════════

def _result_to_word_lines(
    result,
    language: str,
    offset_ms: int = 0,
) -> list[list]:
    """Stable-ts AlignedTranscript → word_lines [[char, start_ms, end_ms], ...]"""
    word_lines: list[list] = []
    is_cjk     = language in _CJK_LANGS
    is_chinese = language in ('zh', 'nan')

    for segment in result.segments:
        line_result: list[list] = []
        for word in segment.words:
            w_text = word.word.strip()
            start_ms = int(word.start * 1000) + offset_ms
            end_ms   = int(word.end   * 1000) + offset_ms
            if not w_text:
                # Preserve stable-ts breath gap tokens ("") — carry valid timing
                if end_ms > start_ms:
                    line_result.append(["", start_ms, end_ms])
                continue
            n_chars  = len(w_text)
            if n_chars > 1 and is_cjk:
                dur = (end_ms - start_ms) / n_chars
                for ci, ch in enumerate(w_text):
                    c = convert_to_traditional(ch) if is_chinese else ch
                    line_result.append([c, int(start_ms + ci * dur), int(start_ms + (ci + 1) * dur)])
            else:
                c = convert_to_traditional(w_text) if is_chinese else w_text
                line_result.append([c, start_ms, end_ms])
        if line_result:
            word_lines.append(line_result)
    return word_lines


# ══════════════════════════════════════════════════════════════════════════════
# CJK Text Integrity Fix
# ══════════════════════════════════════════════════════════════════════════════

def fix_text_corruption(
    seg_lines: list[list],
    seg_texts: list[str],
    language:  str,
    log_fn=None,
) -> list[list]:
    """
    CJK 字元完整性校正：Stable-ts 對齊失敗時字元可能跨行溢出。
    保留已約束的行級時間戳，強制替換成 LRC 正確文字。
    """
    is_chinese = language in ('zh', 'nan')
    fixed = 0

    for i in range(min(len(seg_lines), len(seg_texts))):
        line = seg_lines[i]
        raw_expected = seg_texts[i].strip()
        if not line or not raw_expected:
            continue
        expected = convert_to_traditional(raw_expected) if is_chinese else raw_expected
        actual   = ''.join(c[0] for c in line)
        if actual == expected:
            continue
        start_ms = line[0][1]
        end_ms   = line[-1][2]
        n = len(expected)
        if n == 0:
            continue
        dur = (end_ms - start_ms) / n
        seg_lines[i] = [
            [expected[j], int(start_ms + j * dur), int(start_ms + (j + 1) * dur)]
            for j in range(n)
        ]
        fixed += 1
        if log_fn:
            log_fn(f'  [TextFix] 行{i}: {repr(actual)} → {repr(expected)} ({start_ms/1000:.1f}s–{end_ms/1000:.1f}s)')

    if fixed and log_fn:
        log_fn(f'  [TextFix] Fixed {fixed} line(s)')
    return seg_lines


# ══════════════════════════════════════════════════════════════════════════════
# AlignmentEngine
# ══════════════════════════════════════════════════════════════════════════════

class AlignmentEngine:
    """
    封裝 Stable-ts + WhisperX 兩階段對齊邏輯。
    支援 v1 (text_lines+lrc_anchors) 與 v2 (PhraseSegment) 兩種 API。
    """

    def __init__(self, status_callback=None, logger=None):
        self._logger            = logger
        self.log_fn             = logger.callback if logger else status_callback
        self._alignment_method  = 'stable_ts'
        self._ctc_word_lines: list | None = None

    def log(self, msg: str):
        if self.log_fn:
            self.log_fn(msg)

    @property
    def alignment_method(self) -> str:
        return self._alignment_method

    # ── Static helpers ──

    @staticmethod
    def is_in_singing(ms: int, regions: list[tuple[int, int]]) -> bool:
        return is_in_singing(ms, regions)

    @staticmethod
    def _snap_to_vad_start(
        lrc_ts_s: float,
        singing_regions: list[tuple[int, int]] | None,
        snap_window_ms: int = 5000,
    ) -> tuple[float, bool]:
        """VAD 起始點吸附：LRC 時間戳不在人聲區時，往後找最近的人聲起始點。"""
        if not singing_regions:
            return max(0.0, lrc_ts_s - 0.5), False
        lrc_ms = int(lrc_ts_s * 1000)
        for sr_s, sr_e in singing_regions:
            if sr_s <= lrc_ms <= sr_e:
                return max(0.0, lrc_ts_s - 0.5), False
        for sr_s, sr_e in singing_regions:
            if sr_s >= lrc_ms - 500 and (sr_s - lrc_ms) < snap_window_ms:
                return max(0.0, sr_s / 1000.0 - 0.1), True
        return max(0.0, lrc_ts_s - 0.5), False

    # ── Fallback Distribution ──

    def _fallback_distribute(
        self,
        texts: list[str],
        start_s: float,
        end_s:   float,
        language: str,
    ) -> list[list]:
        if not texts:
            return []
        total_chars = sum(len(t) for t in texts)
        if total_chars == 0:
            return []
        is_chinese = language in ('zh', 'nan')
        start_ms   = int(start_s * 1000)
        end_ms     = int(end_s   * 1000)
        gap_ms     = 300
        usable_ms  = max(end_ms - start_ms - gap_ms * (len(texts) - 1), total_chars * 50)
        ms_per_ch  = usable_ms / total_chars
        word_lines: list[list] = []
        cursor = float(start_ms)
        for text in texts:
            line: list[list] = []
            for ch in text:
                if not ch.strip():
                    continue
                c = convert_to_traditional(ch) if is_chinese else ch
                line.append([c, int(cursor), int(cursor + ms_per_ch)])
                cursor += ms_per_ch
            if line:
                word_lines.append(line)
            cursor += gap_ms
        return word_lines

    # ── Anchor constraint ──

    def _constrain_to_anchors(
        self,
        seg_lines: list[list],
        lrc_anchors: list[tuple[int, str]],
        anchor_indices: list[int],
        language: str,
        singing_regions: list[tuple[int, int]] | None = None,
    ) -> list[list]:
        """
        v6.1 偏移量導向：只在行結果塌縮（每字 <50ms）時，用 LRC+offset 重建。
        正常對齊結果不修改（信任 Stable-ts + WhisperX）。
        """
        lp = _get_lang_params(language)

        offsets = []
        for local_i, line in enumerate(seg_lines):
            if not line or local_i >= len(anchor_indices):
                continue
            gi = anchor_indices[local_i]
            if gi >= len(lrc_anchors):
                continue
            n_ch   = len(line)
            line_dur = line[-1][2] - line[0][1]
            if n_ch > 0 and line_dur < n_ch * 50:
                continue
            offsets.append(line[0][1] - lrc_anchors[gi][0])
        seg_offset = sorted(offsets)[len(offsets) // 2] if offsets else 0

        for local_i, line in enumerate(seg_lines):
            if not line or local_i >= len(anchor_indices):
                continue
            gi = anchor_indices[local_i]
            if gi >= len(lrc_anchors):
                continue
            n_ch     = len(line)
            line_dur = line[-1][2] - line[0][1]
            if n_ch == 0 or line_dur >= n_ch * 50:
                continue
            anchor_ms    = lrc_anchors[gi][0] + seg_offset
            next_anchor_ms = None
            if gi + 1 < len(lrc_anchors):
                next_anchor_ms = lrc_anchors[gi + 1][0] + seg_offset
            est_dur  = n_ch * lp['char_dur_est_ms']
            end_limit = (next_anchor_ms - 300 if next_anchor_ms else anchor_ms + est_dur * 2)
            end_limit = min(end_limit, anchor_ms + est_dur * 3)
            dur = max(min(est_dur, end_limit - anchor_ms), n_ch * 50)
            pc  = dur / n_ch
            for j, ch in enumerate(line):
                ch[1] = int(anchor_ms + j * pc)
                ch[2] = int(anchor_ms + (j + 1) * pc)

        return seg_lines

    # ── Segment planning ──

    def _build_segments(
        self,
        lrc_anchors: list[tuple[int, str]],
        text_lines:  list[str],
        audio_duration: float,
        target_seg_s: float  = 20.0,
        interlude_threshold_s: float = 6.0,
        singing_regions: list[tuple[int, int]] | None = None,
    ) -> list[tuple[float, float, list[str], list[int]]]:
        """分段計劃：[(start_s, end_s, texts, anchor_indices), ...]"""
        anchor_times_s = [ts / 1000.0 for ts, _ in lrc_anchors] if lrc_anchors else []
        segments: list[tuple] = []
        buf_texts: list[str]  = []
        buf_idx:   list[int]  = []
        buf_first_ts: float | None = None

        for i, text in enumerate(text_lines):
            ts = anchor_times_s[i] if i < len(anchor_times_s) else None

            if buf_first_ts is None:
                buf_first_ts, was_snapped = self._snap_to_vad_start(
                    ts or 0.0, singing_regions
                )
                if was_snapped and ts is not None:
                    self.log(
                        f'  [VAD Start Snap] 行{i}: LRC {ts:.2f}s 不在人聲區 '
                        f'→ 吸附至 {buf_first_ts:.2f}s'
                    )

            buf_texts.append(text)
            buf_idx.append(i)

            next_ts      = anchor_times_s[i + 1] if (i + 1) < len(anchor_times_s) else None
            current_ts   = ts or buf_first_ts
            gap_to_next  = (next_ts - current_ts) if (next_ts and current_ts) else 0
            seg_duration = (current_ts - buf_first_ts) if current_ts else 0

            is_last       = (i == len(text_lines) - 1)
            is_interlude  = gap_to_next > interlude_threshold_s
            is_long_enough = seg_duration >= target_seg_s and len(buf_texts) >= 2

            if is_last or is_interlude or is_long_enough:
                if is_last:
                    seg_end = audio_duration
                elif is_interlude:
                    seg_end = min(audio_duration, current_ts + min(gap_to_next * 0.15, 3.0) + 1.0)
                else:
                    seg_end = min(audio_duration, current_ts + 3.0)

                seg_start = buf_first_ts
                if singing_regions:
                    seg_has_vocals = any(
                        (s / 1000.0) < seg_end and (e / 1000.0) > seg_start
                        for s, e in singing_regions
                    )
                    if not seg_has_vocals:
                        for sr_s, sr_e in singing_regions:
                            if (sr_s / 1000.0) >= seg_start:
                                new_s = max(0.0, sr_s / 1000.0 - 0.5)
                                needed = max(len(buf_texts) * 4.0, 40.0)
                                new_e  = min(audio_duration, new_s + needed)
                                if new_e > new_s:
                                    self.log(
                                        f'  [VAD Snap] [{seg_start:.1f}–{seg_end:.1f}s] 無人聲 '
                                        f'→ 移至 [{new_s:.1f}–{new_e:.1f}s]'
                                    )
                                    seg_start, seg_end = new_s, new_e
                                break

                segments.append((seg_start, seg_end, list(buf_texts), list(buf_idx)))
                buf_texts, buf_idx, buf_first_ts = [], [], None

        if buf_texts:
            start = buf_first_ts or 0.0
            segments.append((start, audio_duration, buf_texts, buf_idx))

        return segments or [(0.0, audio_duration, text_lines, list(range(len(text_lines))))]

    # ── Stable-ts Global Alignment ──

    def _global_alignment(
        self,
        model,
        vocals_pure_path: str,
        text_lines: list[str],
        language: str,
        ktv_vocal_path: str | None = None,
        singing_regions: list[tuple[int, int]] | None = None,
    ) -> list[list]:
        lp          = _get_lang_params(language)
        whisper_lang = lp['whisper_lang']
        vad_th      = lp['vad_threshold']
        full_text   = '\n'.join(text_lines)

        align_path = vocals_pure_path
        offset_ms  = 0
        tmp_trim   = None

        if singing_regions:
            first_sing_ms = singing_regions[0][0]
            if first_sing_ms > 3000:
                from Step_4_1_VAD_Engine import get_audio_duration_s
                audio_dur = get_audio_duration_s(vocals_pure_path)
                trim_start_s = max(0.0, first_sing_ms / 1000.0 - 0.5)
                self.log(f'  [Global VAD] 前奏 {first_sing_ms/1000:.1f}s → 裁剪至 {trim_start_s:.1f}s')
                tmp_trim = _extract_audio_segment(vocals_pure_path, trim_start_s, audio_dur)
                if tmp_trim:
                    align_path = tmp_trim
                    offset_ms  = int(trim_start_s * 1000)

        try:
            result = model.align(
                align_path, full_text,
                language=whisper_lang,
                vad=True,
                vad_threshold=vad_th,
                original_split=True,
            )
            is_collapsed = (
                len(result.segments) > 0 and
                len(result.segments[0].words) > 0 and
                result.segments[0].words[-1].end < 0.1
            )
            if is_collapsed and ktv_vocal_path:
                self.log('[Global] Clinical track collapsed → fallback KTV track')
                ktv_path = ktv_vocal_path
                tmp_ktv  = None
                if offset_ms > 0:
                    from Step_4_1_VAD_Engine import get_audio_duration_s
                    dur = get_audio_duration_s(ktv_vocal_path)
                    tmp_ktv = _extract_audio_segment(ktv_vocal_path, offset_ms / 1000.0, dur)
                    if tmp_ktv:
                        ktv_path = tmp_ktv
                try:
                    result = model.align(
                        ktv_path, full_text,
                        language=whisper_lang,
                        vad=True,
                        vad_threshold=vad_th,
                        original_split=True,
                    )
                finally:
                    _unlink_safe(tmp_ktv)
        finally:
            _unlink_safe(tmp_trim)

        return _result_to_word_lines(result, language, offset_ms)

    # ── Stable-ts Segmented Alignment ──

    def _segmented_alignment(
        self,
        model,
        vocals_path: str,
        text_lines: list[str],
        language: str,
        lrc_anchors: list[tuple[int, str]],
        ktv_vocal_path: str | None = None,
        singing_regions: list[tuple[int, int]] | None = None,
    ) -> list[list]:
        lp          = _get_lang_params(language)
        whisper_lang = lp['whisper_lang']
        vad_th      = lp['vad_threshold']

        from Step_4_1_VAD_Engine import get_audio_duration_s
        audio_duration = get_audio_duration_s(vocals_path)
        if audio_duration <= 0:
            return self._global_alignment(
                model, vocals_path, text_lines, language,
                ktv_vocal_path=ktv_vocal_path,
                singing_regions=singing_regions,
            )

        segments = self._build_segments(
            lrc_anchors, text_lines, audio_duration,
            interlude_threshold_s=lp['interlude_threshold_s'],
            singing_regions=singing_regions,
        )
        self.log(f'Segmentation: {len(segments)} segment(s)')
        all_word_lines: list[list] = []

        for seg_idx, (start_s, end_s, seg_texts, seg_anchor_idx) in enumerate(segments):
            tag = f'[{seg_idx+1}/{len(segments)}]'

            if start_s >= audio_duration - 0.5:
                self.log(f'  {tag} start ({start_s:.1f}s) >= audio ({audio_duration:.1f}s), skipping')
                continue

            self.log(f'  {tag} {start_s:.1f}s–{end_s:.1f}s ({len(seg_texts)} line(s))')
            seg_text  = '\n'.join(seg_texts)
            offset_ms = int(start_s * 1000)
            tmp_path  = _extract_audio_segment(vocals_path, start_s, end_s)

            if not tmp_path:
                self.log(f'  {tag} Audio extract failed, even distribute')
                all_word_lines.extend(self._fallback_distribute(seg_texts, start_s, end_s, language))
                continue

            try:
                result = model.align(
                    tmp_path, seg_text,
                    language=whisper_lang,
                    vad=True,
                    vad_threshold=vad_th,
                    original_split=True,
                )
                is_collapsed = (
                    len(result.segments) > 0 and
                    len(result.segments[0].words) > 0 and
                    result.segments[0].words[-1].end < 0.1
                )
                if is_collapsed and ktv_vocal_path:
                    self.log(f'  {tag} Collapsed → KTV track fallback')
                    _unlink_safe(tmp_path)
                    tmp_path = _extract_audio_segment(ktv_vocal_path, start_s, end_s)
                    if tmp_path:
                        result = model.align(
                            tmp_path, seg_text,
                            language=whisper_lang,
                            vad=True,
                            vad_threshold=vad_th,
                            original_split=True,
                        )

                seg_lines = _result_to_word_lines(result, language, offset_ms)

                if seg_lines and lrc_anchors and seg_anchor_idx:
                    seg_lines = self._constrain_to_anchors(
                        seg_lines, lrc_anchors, seg_anchor_idx, language,
                        singing_regions=singing_regions,
                    )
                if seg_lines and language in _CJK_LANGS:
                    seg_lines = fix_text_corruption(
                        seg_lines, seg_texts, language, log_fn=self.log
                    )
                if seg_lines:
                    all_word_lines.extend(seg_lines)
                else:
                    self.log(f'  {tag} Empty, even distribute')
                    all_word_lines.extend(self._fallback_distribute(seg_texts, start_s, end_s, language))

            except Exception as e:
                self.log(f'  {tag} Failed ({e}), even distribute')
                all_word_lines.extend(self._fallback_distribute(seg_texts, start_s, end_s, language))
            finally:
                _unlink_safe(tmp_path)

        return all_word_lines

    # ── Public: Stable-ts Run (v1 legacy) ──

    def run_stable_ts(
        self,
        vocals_path: str,
        text_lines: list[str],
        language: str,
        lrc_anchors: list[tuple[int, str]] | None = None,
        ktv_vocal_path: str | None = None,
        singing_regions: list[tuple[int, int]] | None = None,
    ) -> list[list]:
        """
        子步驟 3：Stable-ts (Whisper Turbo) 粗對齊 (v1 legacy)。
        """
        lp     = _get_lang_params(language)
        device = safe_load_model('whisper_turbo')

        self.log(f'Loading Stable-ts Whisper turbo ({device})...')
        model_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'models', 'whisper'
        )
        os.makedirs(model_dir, exist_ok=True)

        model = stable_whisper.load_model(
            'turbo', device=device, download_root=model_dir
        )

        orig_align = model.align

        def patched_align(audio, text, **kwargs):
            kwargs.setdefault('suppress_silence', True)
            kwargs.setdefault('vad_threshold', 0.2)   # sensitive VAD — preserves tail phonemes
            return orig_align(audio, text, **kwargs)

        model.align = patched_align

        # ── VAD 靜音遮罩（無 LRC 依賴）──────────────────────────────────────
        # 將非人聲區間靜音，防止 BS-Roformer 殘留 Echo 導致模型
        # 把間奏誤判為下一句人聲開頭（Temporal Drift）。
        masked_vocals_path: str | None = None
        if singing_regions:
            masked_vocals_path = _create_vad_masked_audio(vocals_path, singing_regions)
            if masked_vocals_path:
                self.log('[VAD Mask] 靜音遮罩已建立（非人聲區 volume=0）')
            else:
                self.log('[VAD Mask] 建立失敗，使用原始音頻')
        align_audio = masked_vocals_path or vocals_path
        # ─────────────────────────────────────────────────────────────────────

        try:
            if lrc_anchors and len(lrc_anchors) >= 4:
                self.log('Strategy: LRC anchor segmented alignment')
                word_lines = self._segmented_alignment(
                    model, align_audio, text_lines, language, lrc_anchors,
                    ktv_vocal_path=ktv_vocal_path,
                    singing_regions=singing_regions,
                )
            else:
                self.log('Strategy: global alignment')
                word_lines = self._global_alignment(
                    model, align_audio, text_lines, language,
                    ktv_vocal_path=ktv_vocal_path,
                    singing_regions=singing_regions,
                )
        finally:
            del model
            flush_gpu_memory()
            _unlink_safe(masked_vocals_path)

        return word_lines

    # ══════════════════════════════════════════════════════════════════════════
    # ★ Stable-ts v2: Region-Isolated Alignment (PhraseSegment API)
    # ══════════════════════════════════════════════════════════════════════════

    def run_stable_ts_v2(
        self,
        vocals_path: str,
        phrase_segments,
        singing_regions: list[tuple[int, int]] | None,
        lang: str,
        ktv_vocal_path: str | None = None,
    ) -> list[list]:
        """
        子步驟 3 (v2)：Region-Isolated Stable-ts 對齊。

        每個 PhraseSegment 獨立擷取音訊片段、獨立 align，
        offset = region_start_ms，首字時間戳被錨點夾持。

        Parameters
        ----------
        vocals_path : 人聲 WAV 路徑
        phrase_segments : list[PhraseSegment]  (from Core_Pipeline)
        singing_regions : VAD 人聲區間 [(start_ms, end_ms), ...]
        lang : 語言代碼
        ktv_vocal_path : KTV 人聲 WAV（塌縮備援用）
        """
        lp           = _get_lang_params(lang)
        whisper_lang = lp['whisper_lang']
        vad_th       = lp['vad_threshold']
        device       = safe_load_model('whisper_turbo')

        self.log(f'Loading Stable-ts Whisper turbo ({device})...')
        model_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'models', 'whisper'
        )
        os.makedirs(model_dir, exist_ok=True)

        model = stable_whisper.load_model(
            'turbo', device=device, download_root=model_dir
        )

        orig_align = model.align

        def patched_align(audio, text, **kwargs):
            kwargs.setdefault('suppress_silence', True)
            kwargs.setdefault('vad_threshold', 0.2)   # sensitive VAD — preserves tail phonemes
            return orig_align(audio, text, **kwargs)

        model.align = patched_align

        all_word_lines: list[list] = []
        n_seg = len(phrase_segments)

        # Fix-A: 建立 VAD 靜音遮罩版本音頻，消除間奏殘留 Echo 對對齊的污染
        # 真因1：舊版遮罩只在 run_stable_ts()（v1），v2 完全未使用 singing_regions
        masked_vocals = _create_vad_masked_audio(vocals_path, singing_regions or [])
        _vocals_for_extract = masked_vocals if masked_vocals else vocals_path
        if masked_vocals:
            self.log(f'  [VAD mask] 遮罩音頻已建立：{os.path.basename(masked_vocals)}')
        else:
            self.log('  [VAD mask] 遮罩建立失敗，使用原始音頻')

        try:
            for seg_idx, seg in enumerate(phrase_segments):
                tag = f'[{seg_idx+1}/{n_seg}]'
                start_s = seg.region_start_ms / 1000.0
                end_s   = seg.region_end_ms   / 1000.0
                text    = seg.text

                if not text.strip():
                    all_word_lines.append([])
                    continue

                self.log(f'  {tag} {start_s:.1f}s–{end_s:.1f}s: {text[:30]}')
                offset_ms = seg.region_start_ms
                tmp_path  = _extract_audio_segment(_vocals_for_extract, start_s, end_s)

                if not tmp_path:
                    self.log(f'  {tag} Audio extract failed, even distribute')
                    all_word_lines.extend(
                        self._fallback_distribute([text], start_s, end_s, lang)
                    )
                    continue

                try:
                    result = model.align(
                        tmp_path, text,
                        language=whisper_lang,
                        vad=True,
                        vad_threshold=vad_th,
                        original_split=True,
                    )
                    is_collapsed = (
                        len(result.segments) > 0 and
                        len(result.segments[0].words) > 0 and
                        result.segments[0].words[-1].end < 0.1
                    )

                    if is_collapsed and ktv_vocal_path:
                        self.log(f'  {tag} Collapsed → KTV track fallback')
                        _unlink_safe(tmp_path)
                        tmp_path = _extract_audio_segment(ktv_vocal_path, start_s, end_s)
                        if tmp_path:
                            result = model.align(
                                tmp_path, text,
                                language=whisper_lang,
                                vad=True,
                                vad_threshold=vad_th,
                                original_split=True,
                            )

                    seg_lines = _result_to_word_lines(result, lang, offset_ms)

                    if seg_lines and lang in _CJK_LANGS:
                        seg_lines = fix_text_corruption(
                            seg_lines, [text], lang, log_fn=self.log
                        )

                    if seg_lines:
                        all_word_lines.extend(seg_lines)
                    else:
                        self.log(f'  {tag} Empty, even distribute')
                        all_word_lines.extend(
                            self._fallback_distribute([text], start_s, end_s, lang)
                        )

                except Exception as e:
                    self.log(f'  {tag} Failed ({e}), even distribute')
                    all_word_lines.extend(
                        self._fallback_distribute([text], start_s, end_s, lang)
                    )
                finally:
                    _unlink_safe(tmp_path)

        finally:
            del model
            flush_gpu_memory()
            # Fix-A: 清除 VAD 遮罩暫存檔
            if masked_vocals and masked_vocals != vocals_path:
                _unlink_safe(masked_vocals)

        return all_word_lines

    # ══════════════════════════════════════════════════════════════════════════
    # ★ Stable-ts Global (無 LRC 時間戳備援)
    # ══════════════════════════════════════════════════════════════════════════

    def run_stable_ts_global(
        self,
        vocals_path: str,
        text_lines: list[str],
        singing_regions: list[tuple[int, int]] | None,
        lang: str,
        ktv_vocal_path: str | None = None,
    ) -> list[list]:
        """
        全局對齊模式：整首歌音頻一次性對齊（v1 機制）。

        適用於 LRC 無時間戳的情況。v2 分段對齊在沒有 LRC 時間戳時會把歌詞
        映射到錯誤的音頻片段（按字元比例猜測），導致所有行均勻分佈 artifact。
        此模式讓 stable-ts 在完整 VAD 遮蔽音頻上自己找到最佳字元邊界，
        不做人工分段，避免分段錯誤。

        Parameters
        ----------
        vocals_path : 人聲 WAV 路徑
        text_lines  : 清理後的所有歌詞行
        singing_regions : VAD 人聲區間 [(start_ms, end_ms), ...]
        lang : 語言代碼
        ktv_vocal_path : KTV 人聲 WAV（塌縮備援用）
        """
        self.log('[Stable-ts] ★ Global alignment mode (LRC has no timestamps)...')
        return self.run_stable_ts(
            vocals_path, text_lines, lang,
            lrc_anchors=None,            # 強制走全局路徑（非分段）
            ktv_vocal_path=ktv_vocal_path,
            singing_regions=singing_regions,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # WhisperX Phoneme Refinement (子步驟 4)
    # ══════════════════════════════════════════════════════════════════════════

    def refine_with_whisperx(
        self,
        word_lines: list[list],
        vocals_path: str,
        language: str,
        text_lines: list[str] | None = None,
        singing_regions: list[tuple[int, int]] | None = None,
        phrase_segments=None,
        micro_segments=None,
    ) -> list[list]:
        """
        子步驟 4：WhisperX (Wav2Vec2) 音素級精細對齊。

        改進：
        - 偵測 backtrack 失敗率，若 >50% 自動嘗試 CTC segmentation 備援
        - GPU OOM → CPU fallback
        - 按語言分組批次，減少模型換入換出次數

        Parameters (v2 extensions)
        ----------
        text_lines : 歌詞文字列表 (用於更精確的語言偵測)
        singing_regions : VAD 人聲區間 (用於後續約束)
        phrase_segments : PhraseSegment 列表 (v2 context, reserved)
        micro_segments : micro-segment 列表 (v2 context, reserved)
        """
        # 無專用 Wav2Vec2 模型的語言，跳過 WhisperX 避免對齊劣化
        _SKIP_WHISPERX_LANGS = {'nan'}
        if language in _SKIP_WHISPERX_LANGS:
            self.log(f'[WhisperX] Skip {language} — no dedicated Wav2Vec2 model')
            self._alignment_method = 'stable_ts'
            return word_lines

        try:
            import whisperx
        except ImportError:
            self.log('[WhisperX] whisperx not installed, skipping.')
            return word_lines

        self.log('★ WhisperX phoneme-level alignment...')

        line_langs = []
        for line in word_lines:
            text = ''.join(w[0] for w in line)
            line_langs.append(_detect_line_language(text))

        lang_groups: dict[str, list[tuple[int, list]]] = {}
        for idx, (line, ll) in enumerate(zip(word_lines, line_langs)):
            lp     = _get_lang_params(ll)
            w2v_lg = lp.get('wav2vec2_lang', language)
            lang_groups.setdefault(w2v_lg, []).append((idx, line))

        self.log(f'  Language groups: {", ".join(f"{k}({len(v)} lines)" for k, v in lang_groups.items())}')

        try:
            audio = whisperx.load_audio(vocals_path)
        except Exception as e:
            self.log(f'[WhisperX] Audio load failed: {e}')
            return word_lines

        refined_lines = [line[:] for line in word_lines]

        for w2v_lang, group in lang_groups.items():
            model_name = _WAV2VEC2_MODELS.get(w2v_lang)
            label = model_name.split('/')[-1] if model_name else w2v_lang
            self.log(f'  Loading Wav2Vec2 [{label}]...')

            vram_key = 'wav2vec2_en' if w2v_lang == 'en' else 'wav2vec2'
            device   = safe_load_model(vram_key)
            model_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), 'models', 'whisperx'
            )
            os.makedirs(model_dir, exist_ok=True)

            model = metadata = None
            try:
                model, metadata = whisperx.load_align_model(
                    language_code=w2v_lang,
                    device=device,
                    model_dir=model_dir,
                    **({"model_name": model_name} if model_name else {}),
                )
                segments = [
                    {"start": line[0][1] / 1000.0,
                     "end":   line[-1][2] / 1000.0,
                     "text":  ''.join(w[0] for w in line)}
                    for _, line in group
                ]
                result = whisperx.align(
                    segments, model, metadata, audio, device,
                    return_char_alignments=True,
                )
                backtrack_ratio = self._redistribute_phonemes(
                    refined_lines, result, group, w2v_lang
                )
                self._alignment_method = 'whisperx'
                self.log(f'  [{w2v_lang}] {len(group)} line(s) refined (backtrack {backtrack_ratio:.0%})')

                # Per-line CTC: run for any line where ≥1 real char lacks WhisperX confirmation.
                # Covers both high-backtrack cases and lines where most chars succeed but a
                # few short chars (e.g. 16ms "慢") scored below threshold.
                lines_needing_ctc = [
                    (orig_idx, orig_line) for orig_idx, orig_line in group
                    if any((len(w) < 4 or not w[3]) for w in orig_line if w[0])
                ]
                if lines_needing_ctc:
                    self.log(
                        f'  [{w2v_lang}] {len(lines_needing_ctc)} line(s) have unrecognized chars'
                        f' (backtrack {backtrack_ratio:.0%}) → CTC supplement...'
                    )
                    self._try_ctc_segmentation(
                        refined_lines, lines_needing_ctc, audio, w2v_lang, device, model_dir, vocals_path
                    )
                    self._ctc_word_lines = copy.deepcopy(refined_lines)

            except torch.cuda.OutOfMemoryError:
                self.log(f'[WhisperX] [{w2v_lang}] VRAM OOM → CPU fallback')
                flush_gpu_memory()
                try:
                    model, metadata = whisperx.load_align_model(
                        language_code=w2v_lang, device='cpu',
                        model_dir=model_dir,
                        **({"model_name": model_name} if model_name else {}),
                    )
                    segments = [
                        {"start": line[0][1] / 1000.0,
                         "end":   line[-1][2] / 1000.0,
                         "text":  ''.join(w[0] for w in line)}
                        for _, line in group
                    ]
                    result = whisperx.align(
                        segments, model, metadata, audio, 'cpu',
                        return_char_alignments=True,
                    )
                    self._redistribute_phonemes(refined_lines, result, group, w2v_lang)
                    self._alignment_method = 'whisperx'
                    self.log(f'  [{w2v_lang}] CPU fallback done.')
                except Exception as e2:
                    self.log(f'[WhisperX] [{w2v_lang}] CPU fallback failed: {e2}')
            except Exception as e:
                self.log(f'[WhisperX] [{w2v_lang}] Failed: {e}, keeping Stable-ts')
            finally:
                try:
                    del model, metadata
                except NameError:
                    pass
                flush_gpu_memory()

        # Fix-E: 最末行氣球膨脹硬限制
        # WhisperX 有時將最後一行的最末字拉伸至 Outro 間奏，造成 58-63 秒的超長尾
        # 硬限制：最末行結尾不得超過「最後人聲區間結尾 + 8s」
        if singing_regions:
            last_vocal_end_ms = max(e for _, e in singing_regions)
            max_last_end_ms   = last_vocal_end_ms + 8_000
            for _li in range(len(refined_lines) - 1, -1, -1):
                last_line = refined_lines[_li]
                if not last_line:
                    continue
                if last_line[-1][2] > max_last_end_ms:
                    _start_ms = last_line[0][1]
                    _end_ms   = min(last_line[-1][2], max_last_end_ms)
                    _nc       = len(last_line)
                    _dur      = (_end_ms - _start_ms) / _nc
                    for _k in range(_nc):
                        last_line[_k][1] = int(_start_ms + _k * _dur)
                        last_line[_k][2] = (
                            _end_ms if _k == _nc - 1
                            else int(_start_ms + (_k + 1) * _dur)
                        )
                    self.log(
                        f'[WhisperX Fix-E] 最末行 end 截斷: '
                        f'{last_line[-1][2]/1000:.1f}s → {_end_ms/1000:.1f}s '
                        f'(last_vocal_end={last_vocal_end_ms/1000:.1f}s + 8s)'
                    )
                break

        # Fix-F: 跨間奏邊界字元夾持
        # WhisperX CTC 對齊有時把間奏邊界附近的字元（如「帶」）拉伸橫跨整個間奏，
        # 例如 108821→136690ms（跨越 112630–136100ms 間奏），使後續所有行向後漂移。
        # 修正：若字元 True 信心 + 超過 max_char_dur_ms + 跨越 singing region 邊界，
        # 則截斷其 end_ms 至邊界前 50ms，並降為未確認（False）。
        if singing_regions:
            lp_fix = _get_lang_params(language)
            max_char_ms = lp_fix.get('max_char_dur_ms', 800)
            # 只收集相鄰 singing region 之間的邊界點
            region_boundaries = [singing_regions[i][1] for i in range(len(singing_regions) - 1)]
            fixed_f = 0
            for _li, _line in enumerate(refined_lines):
                if not _line:
                    continue
                for _ch in _line:
                    if len(_ch) < 4 or not _ch[3]:
                        continue  # 只處理 True 信心字元
                    ch_s, ch_e = _ch[1], _ch[2]
                    if ch_e - ch_s <= max_char_ms:
                        continue  # 時長正常，跳過
                    for _b in region_boundaries:
                        if ch_s < _b < ch_e:
                            new_end = _b - 50
                            self.log(
                                f'[WhisperX Fix-F] 行{_li} 字「{_ch[0]}」'
                                f' {ch_s}→{ch_e}ms 跨越邊界{_b}ms'
                                f' → 截斷至{new_end}ms'
                            )
                            _ch[2] = new_end
                            _ch[3] = False
                            fixed_f += 1
                            break
            if fixed_f:
                self.log(f'[WhisperX Fix-F] 截斷 {fixed_f} 個跨間奏邊界字元')

        return refined_lines

    def _redistribute_phonemes(
        self,
        word_lines: list[list],
        whisperx_result: dict,
        group: list[tuple[int, list]],
        language: str,
    ) -> float:
        """
        WhisperX 音素/字元結果重分配回 word_lines。
        回傳 backtrack 失敗率（用於決定是否啟用 CTC segmentation 備援）。
        """
        is_cjk     = language in ('ja', 'zh')
        wx_segs    = whisperx_result.get('segments', [])
        total_words   = 0
        refined_words = 0
        backtrack_segs = 0

        # 使用語言參數的 WhisperX score 閾值（forced alignment 場景降低以提高辨識率）
        _lp = _get_lang_params(language)
        _score_thr = _lp.get('whisperx_score_threshold', 0.2)

        for seg_i, (orig_idx, orig_line) in enumerate(group):
            if seg_i >= len(wx_segs):
                break
            wx_seg = wx_segs[seg_i]
            wx_words_check = wx_seg.get('words', [])
            has_score = any(
                'start' in w and w.get('score', 0) >= _score_thr
                for w in wx_words_check
            )
            if not has_score:
                backtrack_segs += 1

            refined_indices: list[int] = []
            # Build real-char index map: skips "" breath tokens so WhisperX
            # indices (which only see non-empty chars) stay correctly aligned
            real_indices = [wi for wi, w in enumerate(orig_line) if w[0]]

            if is_cjk:
                for wx_i, w in enumerate(wx_seg.get('words', [])):
                    if wx_i >= len(real_indices):
                        break
                    wi = real_indices[wx_i]
                    total_words += 1
                    if 'start' in w and 'end' in w and w.get('score', 0) >= _score_thr:
                        ns = int(w['start'] * 1000)
                        ne = int(w['end']   * 1000)
                        if ne > ns:
                            orig_line[wi][1] = ns
                            orig_line[wi][2] = ne
                            if len(orig_line[wi]) < 4:
                                orig_line[wi].append(True)
                            else:
                                orig_line[wi][3] = True
                            refined_indices.append(wi)
                            refined_words += 1
            else:
                wx_chars = wx_seg.get('chars', [])
                if wx_chars:
                    char_idx = 0
                    for line_wi, word_entry in enumerate(orig_line):
                        word_text = word_entry[0]
                        ws = we = None
                        for _ in word_text:
                            if char_idx < len(wx_chars):
                                wc = wx_chars[char_idx]
                                if 'start' in wc and 'end' in wc and wc.get('score', 0) >= _score_thr:
                                    if ws is None:
                                        ws = int(wc['start'] * 1000)
                                    we = int(wc['end'] * 1000)
                                char_idx += 1
                        if ws is not None and we is not None and we > ws:
                            orig_line[line_wi][1] = ws
                            orig_line[line_wi][2] = we
                            if len(orig_line[line_wi]) < 4:
                                orig_line[line_wi].append(True)
                            else:
                                orig_line[line_wi][3] = True
                            refined_indices.append(line_wi)
                            refined_words += 1
                else:
                    for wi, w in enumerate(wx_seg.get('words', [])):
                        if wi >= len(orig_line):
                            break
                        if 'start' in w and 'end' in w and w.get('score', 0) >= _score_thr:
                            ns, ne = int(w['start'] * 1000), int(w['end'] * 1000)
                            if ne > ns:
                                orig_line[wi][1] = ns
                                orig_line[wi][2] = ne
                                if len(orig_line[wi]) < 4:
                                    orig_line[wi].append(True)
                                else:
                                    orig_line[wi][3] = True
                                refined_indices.append(wi)

            # Linear interpolation between refined anchors
            # "" breath tokens are skipped — their stable-ts timing is preserved
            if refined_indices:
                first_r = refined_indices[0]
                # Interpolate real chars before first refined anchor (skip "" tokens)
                real_before = [ri for ri in real_indices if ri < first_r]
                if real_before:
                    fs  = orig_line[real_before[0]][1]
                    ae  = orig_line[first_r][1]
                    dur = ae - fs
                    n   = len(real_before)
                    if dur > 0 and n > 0:
                        pc = dur / n
                        for k, ri in enumerate(real_before):
                            orig_line[ri][1] = int(fs + k * pc)
                            orig_line[ri][2] = int(fs + (k + 1) * pc)

                for ri in range(len(refined_indices) - 1):
                    i1, i2 = refined_indices[ri], refined_indices[ri + 1]
                    # Real chars between i1 and i2 that are not "" tokens
                    between = [rx for rx in real_indices if i1 < rx < i2]
                    if between:
                        sm  = orig_line[i1][2]
                        em  = orig_line[i2][1]
                        dur = em - sm
                        n   = len(between)
                        if dur > 0:
                            pc = dur / (n + 0.5)
                            for k, ci in enumerate(between):
                                orig_line[ci][1] = int(sm + k * pc)
                                orig_line[ci][2] = int(sm + (k + 1) * pc)

                last_r = refined_indices[-1]
                # Interpolate real chars after last refined anchor (skip "" tokens)
                real_after = [ri for ri in real_indices if ri > last_r]
                if real_after:
                    anc = orig_line[last_r][2]
                    ae  = orig_line[real_after[-1]][2]
                    dur = ae - anc
                    n   = len(real_after)
                    if dur > 0 and n > 0:
                        pc = dur / n
                        for k, ci in enumerate(real_after):
                            orig_line[ci][1] = int(anc + k * pc)
                            orig_line[ci][2] = int(anc + (k + 1) * pc)

        if total_words > 0:
            pct = refined_words / total_words * 100
            self.log(
                f'  [WhisperX] refined: {refined_words}/{total_words} ({pct:.0f}%)'
                f'  backtrack segs: {backtrack_segs}/{len(wx_segs)}'
            )

        return backtrack_segs / max(len(group), 1)

    def _try_ctc_segmentation(
        self,
        refined_lines: list[list],
        group: list[tuple[int, list]],
        audio: np.ndarray,
        language: str,
        device: str,
        model_dir: str,
        vocals_path: str,
    ):
        """
        CTC Segmentation 備援：當 WhisperX backtrack 失敗率過高時呼叫。
        使用 ctc-segmentation 庫進行強制文字對齊。

        需安裝：pip install ctc-segmentation transformers
        """
        try:
            from ctc_segmentation import ctc_segmentation, CtcSegmentationParameters
            from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
            import torch
        except ImportError:
            self.log('  [CTC] ctc-segmentation / transformers not installed, skipping')
            return

        self.log(f'  [CTC] Loading Wav2Vec2 for CTC segmentation [{language}]...')
        model_name = _WAV2VEC2_MODELS.get(language, 'facebook/wav2vec2-large-xlsr-53')
        try:
            processor = Wav2Vec2Processor.from_pretrained(model_name, cache_dir=model_dir)
            ctc_model = Wav2Vec2ForCTC.from_pretrained(model_name, cache_dir=model_dir).to(device)
            ctc_model.eval()
        except Exception as e:
            self.log(f'  [CTC] Model load failed: {e}')
            return

        for orig_idx, orig_line in group:
            text = ''.join(w[0] for w in orig_line)
            if not text.strip():
                continue
            try:
                start_s = orig_line[0][1] / 1000.0
                end_s   = orig_line[-1][2] / 1000.0
                segment_audio = audio[int(start_s * 16000): int(end_s * 16000)]
                inputs = processor(
                    segment_audio, sampling_rate=16000, return_tensors='pt', padding=True
                ).input_values.to(device)
                with torch.no_grad():
                    logits = ctc_model(inputs).logits[0].cpu().numpy()

                params = CtcSegmentationParameters()
                params.index_duration_s = (end_s - start_s) / logits.shape[0]
                char_list = processor.tokenizer.convert_ids_to_tokens(
                    range(processor.tokenizer.vocab_size)
                )
                timings, char_probs, _ = ctc_segmentation(params, logits, char_list, [text])
                if timings is not None and len(timings) >= len(orig_line):
                    improved = 0
                    lp = _get_lang_params(language)
                    max_dur = lp.get('max_char_dur_ms', 800)
                    min_dur = lp.get('min_char_dur_ms', 60)
                    for ci, char_entry in enumerate(orig_line):
                        if ci < len(timings):
                            cs = int((start_s + timings[ci][0]) * 1000)
                            ce = int((start_s + timings[ci][1]) * 1000)
                            if ce <= cs:
                                continue
                            # Confidence-based merge: keep WhisperX if already good
                            has_true = len(char_entry) >= 4 and char_entry[3] is True
                            cur_dur = char_entry[2] - char_entry[1]
                            dur_plausible = min_dur <= cur_dur <= max_dur
                            if has_true and dur_plausible:
                                continue  # WhisperX already confident + plausible
                            # CTC quality gate: 使用語言參數閾值（forced alignment 場景降低）
                            _ctc_thr = lp.get('ctc_prob_threshold', -5.0)
                            ctc_prob = float(char_probs[ci]) if ci < len(char_probs) else -10.0
                            if ctc_prob > _ctc_thr:
                                char_entry[1] = cs
                                char_entry[2] = ce
                                if len(char_entry) < 4:
                                    char_entry.append(True)
                                else:
                                    char_entry[3] = True
                                improved += 1
                            elif not has_true:
                                # Even low-prob CTC is better than nothing for unanchored chars
                                char_entry[1] = cs
                                char_entry[2] = ce
                                improved += 1
                    self.log(f'  [CTC] Line {orig_idx}: {improved} chars improved via CTC merge')
            except Exception as e:
                self.log(f'  [CTC] Line {orig_idx} failed: {e}')
                continue

        try:
            del ctc_model, processor
        except Exception:
            pass
        flush_gpu_memory()

    def forced_realign_low_confidence(
        self,
        word_lines: list[list],
        vocals_path: str,
        language: str,
        singing_regions: list[tuple[int, int]],
        confidence_threshold: float = 0.7,
        window_pad_ms: int = 500,
    ) -> list[list]:
        """
        低信心段落強制重對齊（最後防線）。

        對 True 比率 < confidence_threshold 的行，取窄窗音頻單獨跑 CTC segmentation，
        排除鄰近歌詞的干擾，大幅提高對齊精度。
        """
        try:
            from ctc_segmentation import ctc_segmentation, CtcSegmentationParameters
            from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
            import torch
        except ImportError:
            self.log('  [ForcedRealign] ctc-segmentation not installed, skipping')
            return word_lines

        # Find lines needing re-alignment
        low_conf_lines: list[tuple[int, list]] = []
        for li, line in enumerate(word_lines):
            real_chars = [c for c in line if c[0]]
            if len(real_chars) < 2:
                continue
            true_count = sum(1 for c in real_chars if len(c) >= 4 and c[3] is True)
            ratio = true_count / len(real_chars)
            if ratio < confidence_threshold:
                low_conf_lines.append((li, line))

        if not low_conf_lines:
            return word_lines

        self.log(f'★ Forced Re-alignment: {len(low_conf_lines)} line(s) below {confidence_threshold:.0%} threshold')

        model_dir = getattr(self, '_model_dir', 'models/whisperx')
        model_name = _WAV2VEC2_MODELS.get(language, 'facebook/wav2vec2-large-xlsr-53')
        device = 'cpu'  # Use CPU for safety (VRAM may already be freed)

        try:
            processor = Wav2Vec2Processor.from_pretrained(model_name, cache_dir=model_dir)
            ctc_model = Wav2Vec2ForCTC.from_pretrained(model_name, cache_dir=model_dir).to(device)
            ctc_model.eval()
        except Exception as e:
            self.log(f'  [ForcedRealign] Model load failed: {e}')
            return word_lines

        import librosa
        audio_full, _ = librosa.load(vocals_path, sr=16000)

        lp = _get_lang_params(language)
        max_dur = lp.get('max_char_dur_ms', 800)
        min_dur = lp.get('min_char_dur_ms', 60)
        realigned = 0

        for li, line in low_conf_lines:
            text = ''.join(c[0] for c in line if c[0])
            if not text.strip():
                continue

            # Narrow window: line span ± window_pad_ms, clipped to singing region
            line_start_ms = line[0][1]
            line_end_ms = line[-1][2]
            win_start = max(0, line_start_ms - window_pad_ms)
            win_end = line_end_ms + window_pad_ms

            # Clip to singing region bounds
            for rs, re in singing_regions:
                if rs <= line_start_ms <= re:
                    win_start = max(win_start, rs)
                    win_end = min(win_end, re)
                    break

            start_s = win_start / 1000.0
            end_s = win_end / 1000.0
            segment_audio = audio_full[int(start_s * 16000):int(end_s * 16000)]
            if len(segment_audio) < 1600:  # < 100ms
                continue

            try:
                inputs = processor(
                    segment_audio, sampling_rate=16000, return_tensors='pt', padding=True
                ).input_values.to(device)
                with torch.no_grad():
                    logits = ctc_model(inputs).logits[0].cpu().numpy()

                params = CtcSegmentationParameters()
                params.index_duration_s = (end_s - start_s) / logits.shape[0]
                char_list = processor.tokenizer.convert_ids_to_tokens(
                    range(processor.tokenizer.vocab_size)
                )
                timings, char_probs, _ = ctc_segmentation(params, logits, char_list, [text])

                if timings is not None:
                    real_chars = [c for c in line if c[0]]
                    improved = 0
                    for ci, char_entry in enumerate(real_chars):
                        if ci >= len(timings):
                            break
                        has_true = len(char_entry) >= 4 and char_entry[3] is True
                        if has_true:
                            cur_dur = char_entry[2] - char_entry[1]
                            if min_dur <= cur_dur <= max_dur:
                                continue  # Already good

                        cs = int((start_s + timings[ci][0]) * 1000)
                        ce = int((start_s + timings[ci][1]) * 1000)
                        if ce > cs:
                            char_entry[1] = cs
                            char_entry[2] = ce
                            ctc_prob = float(char_probs[ci]) if ci < len(char_probs) else -10.0
                            _ctc_thr = lp.get('ctc_prob_threshold', -5.0)
                            if ctc_prob > _ctc_thr:
                                if len(char_entry) < 4:
                                    char_entry.append(True)
                                else:
                                    char_entry[3] = True
                            improved += 1
                    if improved > 0:
                        realigned += 1
                        self.log(f'  [ForcedRealign] Line {li}: {improved} chars re-aligned')
            except Exception as e:
                self.log(f'  [ForcedRealign] Line {li} failed: {e}')
                continue

        try:
            del ctc_model, processor
        except Exception:
            pass
        flush_gpu_memory()
        self.log(f'  [ForcedRealign] Total: {realigned}/{len(low_conf_lines)} lines improved')
        return word_lines
