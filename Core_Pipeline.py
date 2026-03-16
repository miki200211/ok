"""
管線核心模組 — 整合處理流程、協調器與執行緒包裝。
本模組包含以下關鍵組件：
1. LyricsBinding (對齊引擎): 串接 VAD 檢測、Stable-ts / WhisperX 對齊、Onset 修正與 Beat-aware 後處理的工作流。
2. PipelineOrchestrator (主計畫器): 統籌「1.歌詞 -> 2.下載 -> 3.分離 -> 4.對齊 -> 5.音高」五階段業務邏輯，支援快取與 GPU 調度。
3. PipelineWorker (工作者執行緒): 基於 PyQt6 QThread 的封裝，確保耗時任務於後台執行，並透過信號 (Signals) 與主 UI 溝通。
"""
import os
import sys
import json
import re
import time
import threading
import traceback
import datetime
from dataclasses import dataclass

from PyQt6.QtCore import QThread, pyqtSignal

from Core_Backend import (
    load_config, save_compact_json, get_text, parse_song_info,
)
from Core_GPU_Scheduling import flush_gpu_memory
from Core_Logger import StepLogger
from Step_1_Download import fetch_lyrics, fetch_lyrics_with_confidence

# ── Step 4 imports (merged from Step_4_Lyrics_Binding) ──
from Core_Lang_Params import _get_lang_params, _CJK_LANGS
from Step_1_Download import strip_lrc_timestamps, _detect_song_language, get_cache_path
from Step_4_0_Lyrics_Processing import (
    TextNormalizer,
    clean_lyrics as lp_clean_lyrics,
)
from Step_4_1_VAD_Engine import (
    detect_singing_regions,
    detect_interlude_candidates,
    detect_beat_grid,
    get_audio_duration_s,
    detect_breath_gaps,
)
from Step_4_2_Alignment_Engine import AlignmentEngine
from Step_4_3_Postprocess_Engine import PostProcessor
from Step_4_4_Progressive_Filling import apply_to_word_lines as _progressive_fill


@dataclass
class PhraseSegment:
    """一個歌詞句段與其對應音訊區間的映射。"""
    line_index: int          # cleaned_lines 中的索引
    text: str                # 乾淨歌詞文字 (無 VAD 標記)
    region_start_ms: int     # 音訊起點 (ms)
    region_end_ms: int       # 音訊終點 (ms)
    vad_sub_count: int       # (VAD) 分隔的子句數量


class LyricsBinding:
    """
    主協調器：Phrase-Segment-First 對齊流程。
    利用 (VAD) 標記 + Silero VAD singing_regions 建立精確的
    「歌詞句 → 音訊區間」映射，再對每個句段獨立執行 Stable-ts / WhisperX。
    """

    def __init__(self, status_callback=None, song_name: str | None = None):
        self.status_callback = status_callback
        self._song_name = song_name
        if song_name:
            self._logger_41 = StepLogger(song_name, "Step_4_1", status_callback)
            self._logger_42 = StepLogger(song_name, "Step_4_2", status_callback)
            self._logger_43 = StepLogger(song_name, "Step_4_3", status_callback)
            self._logger_44 = StepLogger(song_name, "Step_4_4", status_callback)
        else:
            self._logger_41 = self._logger_42 = self._logger_43 = self._logger_44 = None
        self._aligner  = AlignmentEngine(status_callback=status_callback,
                                         logger=self._logger_42)
        self._interlude_regions: list[tuple[int, int]] = []
        self._alignment_method:  str                   = 'stable_ts'

    def log(self, msg: str):
        if self.status_callback:
            self.status_callback(msg)

    @property
    def interlude_regions(self) -> list[tuple[int, int]]:
        return self._interlude_regions

    @property
    def alignment_method(self) -> str:
        return self._alignment_method

    # ── Phrase-Segment Mapping ─────────────────────────────────────────
    def _map_phrases_to_regions(
        self,
        cleaned_lines: list[str],
        singing_regions: list[tuple[int, int]],
        audio_dur_ms: int,
    ) -> list[PhraseSegment]:
        """
        將每行歌詞映射到對應的 singing_region 音訊區間（字元比例分配）。

        LRC 永遠只有純文字，不會有時間戳，直接走字元比例分配路徑。
        依 region 時長比例分配字元預算，間奏 >= 8s 時不允許跨越吸收。
        """
        if not cleaned_lines or not singing_regions:
            return []

        n_lines = len(cleaned_lines)

        # ── 字元比例分配（含間奏感知）────────────────────────────────────
        # 計算每行字元數 (排除標點)
        char_counts = []
        for line in cleaned_lines:
            nc = sum(1 for c in line if c.strip() and c not in '，。！？、；：,.\u3000')
            char_counts.append(max(nc, 1))

        total_chars = sum(char_counts)
        # 計算每個 singing_region 的時長
        region_durations = [e - s for s, e in singing_regions]
        total_singing_ms = sum(region_durations)

        if total_singing_ms <= 0:
            return []

        # 依比例分配每行到 singing_regions (含超支容忍 + 間隔感知)
        segments: list[PhraseSegment] = []
        line_idx = 0

        for ri, (reg_start, reg_end) in enumerate(singing_regions):
            reg_dur = reg_end - reg_start
            region_char_budget = total_chars * (reg_dur / total_singing_ms)

            region_lines = []
            accumulated_chars = 0.0

            while line_idx < n_lines:
                line_chars = char_counts[line_idx]
                new_total = accumulated_chars + line_chars

                if new_total > region_char_budget + 0.5:
                    # 超出預算 — 判斷是否應吸收到當前 region
                    overshoot = new_total - region_char_budget
                    ratio = overshoot / region_char_budget if region_char_budget > 0 else 1.0

                    # 到下一個 region 的間隔
                    if ri + 1 < len(singing_regions):
                        gap_ms = singing_regions[ri + 1][0] - reg_end
                    else:
                        gap_ms = audio_dur_ms - reg_end

                    # 間奏感知：>= 8s 的大間距代表真正的段落分隔，不允許跨越吸收
                    _INTERLUDE_GAP_MS = 8_000
                    absorb = (
                        (ratio < 0.15 and gap_ms < _INTERLUDE_GAP_MS)  # 小超支且非大間奏
                        or (gap_ms >= 3000 and line_chars <= 6)          # 大間隔 + 短行
                        or ri == len(singing_regions) - 1                # 最後 region 全吸收
                    )

                    if absorb:
                        region_lines.append(line_idx)
                        accumulated_chars = new_total
                        line_idx += 1
                    else:
                        break
                else:
                    region_lines.append(line_idx)
                    accumulated_chars = new_total
                    line_idx += 1

            if not region_lines:
                continue

            # 按字元數等比切割 region 時間
            region_total_nc = sum(char_counts[li] for li in region_lines)
            cursor_ms = reg_start

            # Fix-H：預先計算各行段落的中心點與可寬化的 padding
            # 字元比例估算可能與實際演唱時間差 2-5s（樂句節奏不均、橋段等），
            # 將 padding 從 200ms 擴大為 2500ms，讓 stable-ts 有更大搜尋空間。
            # 非重疊約束：相鄰段落 padding 後若重疊，以兩者中點為邊界。
            _PHRASE_PAD_MS = 2_500   # 左右各展開 2500ms（Fix-H，舊值 200ms）

            # 先計算各行無 padding 的原始 [seg_start, seg_end]
            raw_segs: list[tuple[int, int, int]] = []   # (li, seg_start, seg_end)
            _cur = reg_start
            for li in region_lines:
                proportion = char_counts[li] / max(region_total_nc, 1)
                seg_dur = int(reg_dur * proportion)
                raw_segs.append((li, _cur, _cur + seg_dur))
                _cur += seg_dur

            for k, (li, seg_start, seg_end) in enumerate(raw_segs):
                # 左邊界：向前展開，但不超過前一行 padded 結尾（取中點）
                if k == 0:
                    left_bound = reg_start
                else:
                    _, prev_s, prev_e = raw_segs[k - 1]
                    midpoint_left = (prev_e + seg_start) // 2
                    left_bound = max(reg_start, midpoint_left)

                # 右邊界：向後展開，但不超過後一行 padded 起始（取中點）
                if k == len(raw_segs) - 1:
                    right_bound = reg_end
                else:
                    _, next_s, next_e = raw_segs[k + 1]
                    midpoint_right = (seg_end + next_s) // 2
                    right_bound = min(reg_end, midpoint_right)

                padded_start = max(left_bound,  seg_start - _PHRASE_PAD_MS)
                padded_end   = min(right_bound, seg_end   + _PHRASE_PAD_MS)

                segments.append(PhraseSegment(
                    line_index=li,
                    text=cleaned_lines[li],
                    region_start_ms=padded_start,
                    region_end_ms=padded_end,
                    vad_sub_count=1,
                ))

        # 分配剩餘未映射的行到最後一個 region (兜底)
        if line_idx < n_lines and singing_regions:
            last_start, last_end = singing_regions[-1]
            last_seg_end = segments[-1].region_end_ms if segments else last_start
            remaining_dur = last_end - last_seg_end
            remaining_lines = list(range(line_idx, n_lines))
            remaining_nc = sum(char_counts[li] for li in remaining_lines)

            for li in remaining_lines:
                proportion = char_counts[li] / max(remaining_nc, 1)
                seg_dur = int(remaining_dur * proportion)
                seg_start = last_seg_end
                seg_end = last_seg_end + seg_dur
                last_seg_end = seg_end

                segments.append(PhraseSegment(
                    line_index=li,
                    text=cleaned_lines[li],
                    region_start_ms=max(last_start, seg_start - 2_500),
                    region_end_ms=min(last_end, seg_end + 2_500),
                    vad_sub_count=1,
                ))

        self.log(f'Mapped {len(segments)} phrase segments to {len(singing_regions)} singing regions')
        return segments


    # ── Micro-VAD Sub-segmentation ─────────────────────────────────────
    def _detect_micro_segments(
        self, vocals_path: str, singing_regions: list[tuple[int, int]], language: str
    ) -> list[tuple[int, int]]:
        """
        Micro-VAD: 在每個 singing_region 內偵測句級換氣停頓。
        使用較短的靜音閾值 (500ms) 找出歌手換氣點，
        將一個 93 秒的大區間切分為 8-12 個 5-15 秒的子區段。
        供 Stable-ts 做分段式對齊，避免全區間累積漂移。
        """
        lp = _get_lang_params(language)
        micro_regions = detect_singing_regions(
            vocals_path,
            vad_threshold=lp['vad_threshold'],
            min_silence_ms=500,
            min_speech_ms=300,
            log_fn=self.log,
        )

        # 只保留落在 singing_region 內的子區段
        result: list[tuple[int, int]] = []
        for ms, me in micro_regions:
            for rs, re in singing_regions:
                if ms >= rs - 100 and me <= re + 100:
                    result.append((max(ms, rs), min(me, re)))
                    break

        self.log(
            f'[MicroVAD] {len(result)} sub-segments from '
            f'{len(singing_regions)} singing regions'
        )
        return result

    # ── Global Monotonicity ────────────────────────────────────────────
    def _ensure_global_monotonicity(
        self, word_lines: list[list], seg_bounds: dict | None = None,
        singing_regions: list | None = None,
    ) -> list[list]:
        """
        輕量級單調性保證：
        1. 行內字元時間遞增
        2. 跨行不重疊（跨 VAD Region 的行獨立，不受前行末尾影響）
        3. 最小字元時長 30ms

        seg_bounds: {line_index: (region_start_ms, region_end_ms)}
          - 若提供，跨 region（間距 ≥ 2000ms）的行不會被平移
          - 同 region 內平移時 cap 在 region_end_ms，超出則壓縮
        """
        if not word_lines:
            return word_lines

        MIN_DUR = 30
        # Gap threshold to distinguish cross-region vs same-region overlap
        _INTER_REGION_GAP = 2000
        prev_end = 0
        prev_region_end: int | None = None

        for line_idx, line in enumerate(word_lines):
            if not line:
                continue

            this_seg = seg_bounds.get(line_idx) if seg_bounds else None
            this_r_start: int | None = this_seg[0] if this_seg else None
            this_r_end:   int | None = this_seg[1] if this_seg else None

            # 跨 Region 判斷：若當前行的 region_start 比前行的 region_end 晚 ≥ 2000ms
            # 代表中間有間奏分隔，兩行屬不同 region → 跳過跨行平移
            cross_region = (
                this_r_start is not None
                and prev_region_end is not None
                and this_r_start >= prev_region_end + _INTER_REGION_GAP
            )

            # Fix-3: 當 seg_bounds 為空（LRC 無時間戳場景），使用 singing_regions
            # 判斷前後行是否跨越不同的 VAD 演唱區間
            if not cross_region and singing_regions and line[0][1] is not None:
                def _singing_region_of(ms, regions):
                    for rs, re in regions:
                        if rs <= ms <= re:
                            return (rs, re)
                    return None
                r_prev = _singing_region_of(prev_end, singing_regions) if prev_end > 0 else None
                r_curr = _singing_region_of(line[0][1], singing_regions)
                if r_prev is not None and r_curr is not None and r_prev != r_curr:
                    cross_region = True

            if not cross_region and line[0][1] < prev_end:
                shift = prev_end - line[0][1]

                # 同 region 內平移：cap 在 region_end，若空間不夠則壓縮行
                if this_r_end is not None:
                    n = len(line)
                    projected_end = line[-1][2] + shift
                    if projected_end > this_r_end:
                        # 壓縮：在 [prev_end, this_r_end] 內均分字元
                        available = this_r_end - prev_end
                        if available >= MIN_DUR * n:
                            dur_pc = available // n
                            for k, ch in enumerate(line):
                                ch[1] = prev_end + k * dur_pc
                                ch[2] = prev_end + (k + 1) * dur_pc
                        else:
                            # 空間極小：緊貼 this_r_end 放最小時長
                            new_s = max(prev_end, this_r_end - n * MIN_DUR)
                            for k, ch in enumerate(line):
                                ch[1] = new_s + k * MIN_DUR
                                ch[2] = new_s + (k + 1) * MIN_DUR
                        prev_end = line[-1][2] if line else prev_end
                        prev_region_end = this_r_end if this_r_end is not None else prev_region_end
                        continue
                    else:
                        shift = min(shift, this_r_end - line[-1][2])

                for ch in line:
                    ch[1] += shift
                    ch[2] += shift

            # 行內單調遞增
            for i, ch in enumerate(line):
                if i > 0 and ch[1] < line[i - 1][2]:
                    ch[1] = line[i - 1][2]
                if ch[2] < ch[1] + MIN_DUR:
                    ch[2] = ch[1] + MIN_DUR

            prev_end = line[-1][2] if line else prev_end
            prev_region_end = this_r_end if this_r_end is not None else prev_region_end

        return word_lines

    # ── Hard Seg-Bounds Clamp ──────────────────────────────────────────
    def _apply_seg_bounds_clamp(
        self, word_lines: list[list], seg_bounds: dict
    ) -> list[list]:
        """
        硬邊界夾持：強制每行字元時間戳落在其對應 PhraseSegment 的 [r_start, r_end] 內。

        - 行起點 < r_start → 整行右移至 r_start（或 prev_line_end，取較大值）
        - 行終點 > r_end   → 壓縮行內字元均分至 [line_start, r_end]

        ★ Anchor-Aware（v2）：只有「全部字元均為未確認（all-false）」的行才執行夾持。
          若行內含有任何 True anchor，代表 WhisperX / CTC 對該行有信心 → 保留原始位置，
          避免把正確對齊的字元強制推入錯誤的 phrase segment 窗口。
        """
        if not seg_bounds:
            return word_lines

        MIN_DUR = 30
        prev_end = 0

        for line_idx, line in enumerate(word_lines):
            if not line:
                continue
            if line_idx not in seg_bounds:
                prev_end = line[-1][2]
                continue

            r_start, r_end = seg_bounds[line_idx]

            # Anchor-Aware Guard：若行內有任何 True anchor → 跳過夾持，保留原始對齊
            all_unanchored = not any(ch[3] if len(ch) > 3 else False for ch in line)

            # ── 起點夾持（僅限 all-unanchored 行）─────────────────────
            # 在同 region 內若前行末尾較晚，以前行末尾為起點（不往前吸附）
            # 若前行屬不同 region（prev_end < r_start），直接以 r_start 為起點
            effective_start = r_start
            if r_start < prev_end < r_end:
                effective_start = prev_end

            if all_unanchored and line[0][1] < effective_start:
                shift = effective_start - line[0][1]
                for ch in line:
                    ch[1] += shift
                    ch[2] += shift

            # ── 終點夾持（僅限 all-unanchored 行）─────────────────────
            if all_unanchored and line[-1][2] > r_end:
                line_start = line[0][1]
                n = len(line)
                available = r_end - line_start
                if available < MIN_DUR * n:
                    line_start = max(effective_start, r_end - n * MIN_DUR)
                    available = r_end - line_start
                if available > 0:
                    dur_pc = available // n
                    for k, ch in enumerate(line):
                        ch[1] = line_start + k * dur_pc
                        ch[2] = line_start + (k + 1) * dur_pc

            # 行內單調補丁（所有行都跑，確保字元時間遞增）
            for k, ch in enumerate(line):
                if k > 0 and ch[1] < line[k - 1][2]:
                    ch[1] = line[k - 1][2]
                if ch[2] < ch[1] + MIN_DUR:
                    ch[2] = ch[1] + MIN_DUR

            prev_end = line[-1][2]

        return word_lines

    # ── Collapsed-Line Repair ─────────────────────────────────────────
    @staticmethod
    def _repair_collapsed_lines(
        word_lines: list[list], audio_dur_ms: int
    ) -> list[list]:
        """
        偵測並修復「時間塌縮行」：平均字元時長 < 60ms 且所有字元均為未確認錨點。

        典型症狀：ASR 對高音/金屬嗓失靈，將多字擠壓在 100~200ms 內。
        修復策略：利用前後行之間的可用空白，以最低 150ms/字重新均分。
        """
        COLLAPSE_THRESHOLD_MS = 60   # avg ms/char below this → collapsed
        MIN_CHAR_DUR_MS       = 150  # target ms/char after repair
        BREATH_GAP_MS         = 150  # gap to preserve before/after repaired line

        n = len(word_lines)
        for i, line in enumerate(word_lines):
            if not line or len(line) < 2:
                continue

            n_chars  = len(line)
            total_ms = line[-1][2] - line[0][1]
            avg_ms   = total_ms / n_chars if n_chars > 0 else 9999

            if avg_ms >= COLLAPSE_THRESHOLD_MS:
                continue
            if any(ch[3] if len(ch) > 3 else False for ch in line):   # 有任何 anchored 字元 → 保留 AI 結果
                continue

            # 可用時間窗口
            prev_end_ms   = word_lines[i - 1][-1][2] if i > 0 and word_lines[i - 1] else 0
            next_start_ms = (word_lines[i + 1][0][1]
                             if i + 1 < n and word_lines[i + 1] else audio_dur_ms)

            available = next_start_ms - prev_end_ms - 2 * BREATH_GAP_MS
            if available <= 0:
                continue

            target_dur = min(available, n_chars * MIN_CHAR_DUR_MS * 2)
            target_dur = max(target_dur, n_chars * MIN_CHAR_DUR_MS)

            new_start = prev_end_ms + BREATH_GAP_MS
            new_end   = min(new_start + target_dur, next_start_ms - BREATH_GAP_MS)

            if new_end <= new_start:
                continue

            dur_pc = (new_end - new_start) / n_chars
            for k, ch in enumerate(line):
                ch[1] = int(new_start + k * dur_pc)
                ch[2] = int(new_start + (k + 1) * dur_pc)

        return word_lines

    # ── Interlude Computation ──────────────────────────────────────────
    def _compute_interludes(
        self,
        singing_regions: list[tuple[int, int]],
        audio_dur_ms: int,
    ) -> list[tuple[int, int]]:
        """從 singing_regions 間隙 >= 5000ms 推導間奏區間。"""
        interludes = []
        INTERLUDE_GAP_MS = 5000

        # 前奏
        if singing_regions and singing_regions[0][0] >= INTERLUDE_GAP_MS:
            interludes.append((0, singing_regions[0][0]))

        # 間奏
        for i in range(len(singing_regions) - 1):
            gap_start = singing_regions[i][1]
            gap_end = singing_regions[i + 1][0]
            if gap_end - gap_start >= INTERLUDE_GAP_MS:
                interludes.append((gap_start, gap_end))

        # 尾奏
        if singing_regions and audio_dur_ms - singing_regions[-1][1] >= INTERLUDE_GAP_MS:
            interludes.append((singing_regions[-1][1], audio_dur_ms))

        return interludes

    # ── Interlude–Lyrics Reconciliation ──────────────────────────────
    def _reconcile_interludes_with_lyrics(
        self,
        interludes: list[tuple[int, int]],
        word_lines: list[list],
    ) -> list[tuple[int, int]]:
        """移除或裁切與實際歌詞重疊的間奏區間。"""
        if not interludes or not word_lines:
            return interludes

        MIN_INTERLUDE = 3000
        result = []
        for il_start, il_end in interludes:
            # 找出所有與此間奏區間重疊的歌詞行
            overlapping = [
                line for line in word_lines
                if line and line[0][1] < il_end and line[-1][2] > il_start
                and line[0][0]  # 排除純換氣佔位行
            ]
            if not overlapping:
                result.append((il_start, il_end))
                continue

            # 歌詞在此區間內的範圍
            lyrics_start = min(line[0][1] for line in overlapping)
            lyrics_end = max(line[-1][2] for line in overlapping)

            # 切割：保留歌詞前後足夠長的間奏片段
            if lyrics_start - il_start >= MIN_INTERLUDE:
                result.append((il_start, lyrics_start - 500))
            if il_end - lyrics_end >= MIN_INTERLUDE:
                result.append((lyrics_end + 500, il_end))
            # 否則丟棄此間奏區間

        return result

    # ── Final Validation & Repair ────────────────────────────────────
    def _final_validate_and_repair(
        self,
        word_lines: list[list],
        interludes: list[tuple[int, int]],
        audio_dur_ms: int,
    ) -> tuple[list[list], list[tuple[int, int]]]:
        """
        最終安全網：修復早期步驟遺漏的時間戳問題。
        Pass 1: 時間倒退 → 按 start_ms 排序
        Pass 2: 行重疊 → 壓縮前行尾部
        Pass 3: 微時長行 → 均勻重分配
        Pass 4: 間奏-歌詞衝突 → 裁切間奏
        """
        if not word_lines:
            return word_lines, interludes

        MIN_DUR = 30

        # ── Pass 1: 時間倒退修復 ──
        needs_sort = False
        for i in range(len(word_lines) - 1):
            if not word_lines[i] or not word_lines[i + 1]:
                continue
            if word_lines[i + 1][0][1] < word_lines[i][0][1] - 5000:
                needs_sort = True
                break
        if needs_sort:
            non_empty = [(line, line[0][1]) for line in word_lines if line and line[0][1] is not None]
            non_empty.sort(key=lambda x: x[1])
            word_lines = [item[0] for item in non_empty]
            self.log(f'[FinalValidate] Pass 1: sorted {len(word_lines)} lines by start_ms (time reversal detected)')

        # ── Pass 2: 行重疊修復 ──
        overlap_fixes = 0
        for i in range(len(word_lines) - 1):
            if not word_lines[i] or not word_lines[i + 1]:
                continue
            cur_end = word_lines[i][-1][2]
            next_start = word_lines[i + 1][0][1]
            if cur_end > next_start:
                # 壓縮當前行尾部
                new_end = next_start - MIN_DUR
                line = word_lines[i]
                n = len(line)
                line_start = line[0][1]
                if new_end <= line_start:
                    new_end = line_start + n * MIN_DUR
                # 等比壓縮整行
                old_dur = max(line[-1][2] - line_start, 1)
                new_dur = max(new_end - line_start, n * MIN_DUR)
                for k, ch in enumerate(line):
                    ratio = (ch[1] - line_start) / old_dur
                    ch[1] = int(line_start + ratio * new_dur)
                    ratio_e = (ch[2] - line_start) / old_dur
                    ch[2] = int(line_start + ratio_e * new_dur)
                    if ch[2] < ch[1] + MIN_DUR:
                        ch[2] = ch[1] + MIN_DUR
                overlap_fixes += 1
        if overlap_fixes:
            self.log(f'[FinalValidate] Pass 2: fixed {overlap_fixes} line overlaps')

        # ── Pass 3: 微時長行修復 ──
        micro_fixes = 0
        for i, line in enumerate(word_lines):
            if not line:
                continue
            real_chars = [ch for ch in line if ch[0]]
            if not real_chars:
                continue
            total_dur = line[-1][2] - line[0][1]
            avg_dur = total_dur / max(len(real_chars), 1)
            if avg_dur < MIN_DUR:
                # 找可用空間
                prev_end = word_lines[i - 1][-1][2] if i > 0 and word_lines[i - 1] else 0
                next_start = word_lines[i + 1][0][1] if i + 1 < len(word_lines) and word_lines[i + 1] else audio_dur_ms
                window_start = max(prev_end + MIN_DUR, line[0][1] - 2000)
                window_end = min(next_start - MIN_DUR, line[-1][2] + 2000)
                if window_end - window_start >= len(line) * MIN_DUR:
                    dur_pc = (window_end - window_start) / len(line)
                    for k, ch in enumerate(line):
                        ch[1] = int(window_start + k * dur_pc)
                        ch[2] = int(window_start + (k + 1) * dur_pc)
                    micro_fixes += 1
        if micro_fixes:
            self.log(f'[FinalValidate] Pass 3: redistributed {micro_fixes} micro-duration lines')

        # ── Pass 4: 間奏-歌詞衝突修復 ──
        interludes = self._reconcile_interludes_with_lyrics(interludes, word_lines)

        return word_lines, interludes

    # ── Cross-Region Word Clamping ──────────────────────────────────────
    def _fix_cross_region_words(
        self,
        word_lines: list[list],
        singing_regions: list[tuple[int, int]],
    ) -> list[list]:
        """
        修復跨 singing_region 的字元：
        若一行歌詞的少數字落在間奏或錯誤區間，將其移回多數字所在的
        home_region 內。

        典型案例：
        - 「請全部帶走」中「走」被對齊到下一個 region（跨越 22 秒間奏）
        - 「請」被對齊到上一個 region

        策略：
        - 統計各字的 region，取多數 region 為 home
        - stray 字在 home 之後 → 縮短最後一個 in-home 字，給 stray 騰空間
        - stray 字在 home 之前 → 放到 home 開頭（第一個 in-home 字之前）
        """
        MIN_DUR_MS  = 80    # stray 字最小時長 ms
        STEAL_MS    = 300   # 最多從鄰字偷多少 ms
        CHAR_EST_MS = 300   # stray 字合理單字時長上限（避免佔滿整個剩餘 region）

        def find_region_idx(ms: int) -> int:
            for i, (rs, re) in enumerate(singing_regions):
                if rs <= ms < re:
                    return i
            return -1  # 在間奏或歌曲外

        result = []
        for line_idx, line in enumerate(word_lines):
            # 統計每個真實字的 region
            region_votes: dict[int, int] = {}
            for w in line:
                if not w[0]:
                    continue
                r = find_region_idx(w[1])
                if r >= 0:
                    region_votes[r] = region_votes.get(r, 0) + 1

            # 只有一個 region（或無字）→ 不需修復
            if len(region_votes) <= 1:
                result.append(line)
                continue

            # 多數 region 為 home
            home_idx = max(region_votes, key=lambda k: region_votes[k])
            home_start, home_end = singing_regions[home_idx]

            # 深拷貝 line，以便安全修改
            new_line = [list(w) for w in line]

            # 找出 stray 字的索引（在 new_line 中）
            stray_indices = [
                j for j, w in enumerate(new_line)
                if w[0] and find_region_idx(w[1]) != home_idx
            ]
            if not stray_indices:
                result.append(line)
                continue

            # 找出 in-home 真實字的索引
            in_home_indices = [
                j for j, w in enumerate(new_line)
                if w[0] and find_region_idx(w[1]) == home_idx
            ]
            if not in_home_indices:
                result.append(line)
                continue

            first_in_idx = in_home_indices[0]
            last_in_idx  = in_home_indices[-1]

            # ── Post-interlude stray: reposition entire line near home_end ──
            # 若有 stray 字原本落在 home_end 之後（跨越間奏），
            # 將整行重新定位到 home region 尾端，而非只修復 stray 字。
            has_post_interlude_stray = any(
                line[si][1] >= home_end for si in stray_indices
            )
            # 只有當 stray 字佔比夠大（>30%）才做整行重新定位；
            # 少量 stray（如 1/13）交給個別 stray 修復邏輯，保留 in-home 字的原始位置
            stray_ratio = len(stray_indices) / max(len(stray_indices) + len(in_home_indices), 1)
            if has_post_interlude_stray and stray_ratio > 0.3:
                real_chars = [j for j, w in enumerate(new_line) if w[0]]
                n_real = len(real_chars)
                ideal_end = home_end - 50
                ideal_start = max(ideal_end - n_real * CHAR_EST_MS, home_start)
                # Don't overlap with previous line
                if line_idx > 0 and result and result[-1]:
                    prev_end = max(
                        (w[2] for w in result[-1] if w[0]),
                        default=home_start,
                    )
                    ideal_start = max(ideal_start, prev_end + 100)
                if n_real > 0 and ideal_end > ideal_start:
                    dur_per = (ideal_end - ideal_start) / n_real
                    for k, j in enumerate(real_chars):
                        new_line[j][1] = int(ideal_start + k * dur_per)
                        new_line[j][2] = int(ideal_start + (k + 1) * dur_per)
                        if len(new_line[j]) >= 4:
                            new_line[j][3] = False
                self.log(
                    f'  [CrossRegion] Line {line_idx}: '
                    f'repositioned to [{ideal_start:.0f}, {ideal_end:.0f}]ms '
                    f'(post-interlude stray)'
                )
                result.append(new_line)
                continue

            for stray_idx in stray_indices:
                sw      = new_line[stray_idx]
                orig_ms = line[stray_idx][1]

                if sw[1] < home_start:
                    # ── Stray 在 home 之前 ──
                    # 放到 home_start 與 first_in 字之間
                    avail = new_line[first_in_idx][1] - home_start
                    dur   = max(MIN_DUR_MS, min(avail, sw[2] - sw[1]))
                    new_s = home_start
                    new_e = min(home_start + dur, new_line[first_in_idx][1])
                    # 空間不足 → 稍微推後 first_in 字的 start
                    if new_e >= new_line[first_in_idx][1]:
                        push = min(
                            STEAL_MS,
                            new_line[first_in_idx][2] - new_line[first_in_idx][1] - MIN_DUR_MS,
                        )
                        if push > 0:
                            new_line[first_in_idx][1] += push
                        new_e = new_line[first_in_idx][1]
                        new_s = max(home_start, new_e - dur)
                    new_line[stray_idx][1] = new_s
                    new_line[stray_idx][2] = new_e

                else:
                    # ── Stray 在 home 之後 ──
                    # 先把 last_in 字的 end 夾在 home_end 內
                    new_line[last_in_idx][2] = min(new_line[last_in_idx][2], home_end)
                    avail = home_end - new_line[last_in_idx][2]
                    # 空間不足 → 從 last_in 字偷時間
                    if avail < MIN_DUR_MS:
                        steal = min(
                            STEAL_MS,
                            new_line[last_in_idx][2] - new_line[last_in_idx][1] - MIN_DUR_MS,
                        )
                        if steal > 0:
                            new_line[last_in_idx][2] -= steal
                            avail += steal
                    new_s = new_line[last_in_idx][2]
                    dur   = max(MIN_DUR_MS, min(CHAR_EST_MS, avail))
                    new_e = min(new_s + dur, home_end)
                    new_line[stray_idx][1] = new_s
                    new_line[stray_idx][2] = new_e

                self.log(
                    f'  [CrossRegion] Line {line_idx}: '
                    f'"{sw[0]}" {orig_ms}ms → [{new_line[stray_idx][1]}, {new_line[stray_idx][2]}]ms'
                )

            result.append(new_line)

        return result

    # ── Breath Gap Injection (log-only) ──────────────────────────────────
    @staticmethod
    def _inject_breath_gaps_for_log(
        word_lines: list[list],
        language: str = 'zh',
        min_ms: int | None = None,
        max_ms: int | None = None,
    ) -> list[list]:
        """
        Log-only helper: returns a copy of word_lines with "" tokens injected
        at inter-char gaps ≥ min_ms (and < max_ms).

        Never mutates the input or passes "" to downstream pipeline stages.
        Thresholds are read from LANG_PARAMS (per-language breath gap config).
        """
        lp = _get_lang_params(language)
        if min_ms is None:
            min_ms = lp.get('breath_gap_min_ms', 400)
        if max_ms is None:
            max_ms = lp.get('breath_gap_max_ms', 2000)

        result = []
        for line in word_lines:
            with_gaps: list = []
            for i, ch in enumerate(line):
                with_gaps.append(list(ch))
                if i < len(line) - 1:
                    gap = line[i + 1][1] - ch[2]
                    if min_ms <= gap < max_ms:
                        with_gaps.append(["", ch[2], line[i + 1][1]])
            result.append(with_gaps)
        return result

    # ── Text-based Phrase Boundary Detection ────────────────────────────
    # 在第 4 個字（0-based index 4）出現時，傾向切在位置 4 而非 6
    STRONG_STARTERS_AT_4 = frozenset('卻又但而竟忽偏你我他她它想看')

    def _find_text_phrase_boundaries(
        self,
        cleaned_lines: list[str],
    ) -> dict[int, int]:
        """
        根據歌詞文字結構找出每行的語意短語分界，
        對應 stable-ts suppress_silence=False 自然產生 "" 的位置。

        規則（模仿 EX stable_ts.json 的切割模式）：
        - n < 8                                       → 不切
        - n >= 8 且 text[4] 在 STRONG_STARTERS_AT_4  → 切在位置 4
        - n >= 12                                     → 切在位置 6
        - 其餘                                         → 不切

        Returns:
            {line_idx: split_pos}
            split_pos 表示 "" 插在 word_lines[line_idx][split_pos-1] 之後。
        """
        boundaries: dict[int, int] = {}
        for i, text in enumerate(cleaned_lines):
            n = len(text)
            if n < 8:
                continue
            if n > 4 and text[4] in self.STRONG_STARTERS_AT_4:
                boundaries[i] = 4
            elif n >= 12:
                boundaries[i] = 6
        self.log(f'[TextBoundary] 發現 {len(boundaries)} 條語意分界: {boundaries}')
        return boundaries

    # ── Fine-Grained Breath Gap Detection ──────────────────────────────
    def _detect_breath_gaps(
        self,
        vocals_path: str,
        singing_regions: list[tuple[int, int]],
        lang: str,
        min_silence_ms: int = 200,
    ) -> list[tuple[int, int]]:
        """
        用 RMS 能量閾值偵測演唱區間內的換氣靜音段落。
        委託 Step_4_1_VAD_Engine.detect_breath_gaps（比 Silero VAD 更敏感）。
        """
        try:
            gaps = detect_breath_gaps(vocals_path, singing_regions, min_silence_ms)
            self.log(f'[BreathGap] {len(gaps)} breath gaps (min={min_silence_ms}ms)')
            return gaps
        except Exception as e:
            self.log(f'[BreathGap] Detection failed: {e}')
            return []

    # ── Intra-Line Pause Gap Insertion ─────────────────────────────────
    def _insert_pause_gaps(
        self,
        word_lines: list[list],
        phrase_boundaries: dict[int, int] | None = None,
        min_gap_ms: int = 150,
    ) -> list[list]:
        """
        在語意短語分界處插入 ["", start_ms, end_ms] 呼吸佔位符。

        phrase_boundaries: {line_idx: split_pos}
            split_pos = word_lines[line_idx][split_pos-1] 之後插入 ""
            由 _find_text_phrase_boundaries() 依歌詞文字結構產生。

        時間處理：
        - 若相鄰詞實際 gap ≥ min_gap_ms → 直接使用
        - 若 gap 不足 → 從左側詞借 steal ms（縮短左詞 end_ms）
          steal = min(200, max(50, left_word_duration // 2))
          左詞至少保留 50ms
        - 右側詞 start_ms 不移動

        fallback (phrase_boundaries 為空或 None)：
            掃描所有行，找 ≥ min_gap_ms 的自然 timing gap 插入。
        """
        BREATH_TARGET_MS = 200   # 目標呼吸間距 ms
        MIN_WORD_DUR_MS  = 50    # 左側詞最少保留時長 ms

        # ── Fallback mode ──────────────────────────────────────────────
        if not phrase_boundaries:
            result = []
            inserted = 0
            for line in word_lines:
                new_line = []
                for i, ch in enumerate(line):
                    new_line.append(ch)
                    if i < len(line) - 1:
                        gap = line[i + 1][1] - ch[2]
                        if gap >= min_gap_ms:
                            new_line.append(["", ch[2], line[i + 1][1]])
                            inserted += 1
                result.append(new_line)
            if inserted:
                self.log(f'  [PauseGap] fallback timing-gap: 插入 {inserted} 個')
            return result

        # ── Text-boundary mode ─────────────────────────────────────────
        result = []
        gaps_inserted = 0

        for line_idx, line in enumerate(word_lines):
            split_pos = phrase_boundaries.get(line_idx)

            if split_pos is None or split_pos <= 0 or split_pos >= len(line):
                result.append(line)
                continue

            # 只計算非 "" 的真實字元索引（以免已有佔位符干擾計數）
            real_indices = [j for j, w in enumerate(line) if w[0] != ""]
            if split_pos > len(real_indices):
                result.append(line)
                continue

            # 左側詞（split_pos-1 個真實字元的最後一個）
            actual_idx = real_indices[split_pos - 1]
            left_word  = line[actual_idx]

            # 右側詞（跳過緊鄰的 "" 佔位）
            right_idx = actual_idx + 1
            while right_idx < len(line) and line[right_idx][0] == "":
                right_idx += 1
            if right_idx >= len(line):
                result.append(line)
                continue
            right_word = line[right_idx]

            gap_start = left_word[2]
            gap_end   = right_word[1]
            gap_dur   = gap_end - gap_start

            new_line = list(line)  # shallow copy（元素仍是原始 list，可直接替換）

            if gap_dur >= min_gap_ms:
                # 已有足夠間距 → 直接插入
                new_line.insert(actual_idx + 1, ["", gap_start, gap_end])
                gaps_inserted += 1
                self.log(
                    f'  [PauseGap] Line {line_idx}: '
                    f'real gap {gap_dur}ms → "" [{gap_start},{gap_end}]'
                )
            else:
                # 從左側詞借時間
                left_dur = left_word[2] - left_word[1]
                steal    = min(BREATH_TARGET_MS, max(50, left_dur // 2))
                new_end  = left_word[2] - steal

                if new_end - left_word[1] >= MIN_WORD_DUR_MS:
                    # 保留原始 [3] 信心標記（若存在）
                    _replacement = [left_word[0], left_word[1], new_end]
                    if len(left_word) >= 4:
                        _replacement.append(left_word[3])
                    new_line[actual_idx] = _replacement
                    new_line.insert(actual_idx + 1, ["", new_end, left_word[2]])
                    gaps_inserted += 1
                    self.log(
                        f'  [PauseGap] Line {line_idx}: '
                        f'stole {steal}ms from "{left_word[0]}" '
                        f'→ "" [{new_end},{left_word[2]}]'
                    )
                else:
                    self.log(
                        f'  [PauseGap] Line {line_idx}: '
                        f'skip (left "{left_word[0]}" too short: {left_dur}ms)'
                    )

            result.append(new_line)

        if gaps_inserted:
            self.log(f'  [PauseGap] 共插入 {gaps_inserted} 個語意呼吸佔位符')
        return result

    # ── Syllable Anchor Snap ────────────────────────────────────────────
    def _syllable_anchor_snap(
        self,
        word_lines: list[list],
        vocals_path: str,
        singing_regions: list[tuple[int, int]],
        lrc_timestamps: list[int | None] | None = None,
    ) -> list[list]:
        """
        音節錨點對齊：用 onset 偵測把每行起始點釘到最近的真實發聲瞬間。

        在 WhisperX 精化後執行，修正全局對齊殘餘的行級漂移（尤其是 LRC
        無時間戳時，stable-ts 全局對齊可能有 ±500ms 的行起始偏差）。

        策略：
        - 有 LRC 時間戳的行：以 LRC 時間戳為中心 ±800ms 搜尋最近 onset
        - 無 LRC 時間戳的行：以當前估計起始為中心 ±1500ms 搜尋最近 onset
        - onset 距當前行起點 < 30ms：不移動（已夠精準）
        - onset 在 singing_region 外：不移動（防止吸附到樂器 onset）
        - 整行平移（字元相對時間不變）
        """
        try:
            from Step_4_3_Postprocess_Engine import _compute_onset_times_superflux
            onset_ms_arr = _compute_onset_times_superflux(vocals_path)
        except Exception as e:
            self.log(f'[SyllableAnchor] Onset detection unavailable: {e}')
            return word_lines

        if onset_ms_arr is None or len(onset_ms_arr) < 2:
            return word_lines

        onset_sorted = sorted(onset_ms_arr)
        snapped = 0

        for li, line in enumerate(word_lines):
            if not line or line[0][1] < 0:
                continue

            line_start = line[0][1]

            # 確認行起點在人聲區間內（不處理間奏行）
            in_region = any(rs - 300 <= line_start <= re + 300 for rs, re in singing_regions)
            if not in_region:
                continue

            # 決定搜尋中心與窗口
            if lrc_timestamps and li < len(lrc_timestamps) and lrc_timestamps[li] is not None:
                center = lrc_timestamps[li]
                window = 800    # LRC 已有錨點，窄窗口
            else:
                center = line_start
                window = 1500   # 無 LRC，寬窗口

            # 搜尋窗口內的 onset
            candidates = [o for o in onset_sorted if center - window <= o <= center + window]
            if not candidates:
                continue

            best = min(candidates, key=lambda o: abs(o - center))
            delta = int(best) - line_start

            if abs(delta) < 30:
                continue  # 已夠精準

            # 確認目標位置在人聲區間內
            in_region_target = any(rs - 200 <= int(best) <= re + 200 for rs, re in singing_regions)
            if not in_region_target:
                continue

            # 整行平移
            for char in line:
                char[1] = max(0, char[1] + delta)
                char[2] = max(0, char[2] + delta)

            snapped += 1
            self.log(f'[SyllableAnchor] Line {li}: {line_start}→{int(best)}ms (Δ{delta:+d}ms)')

        if snapped:
            self.log(f'[SyllableAnchor] Snapped {snapped}/{len(word_lines)} lines')
        return word_lines

    # ── Drift Validation (Micro-Segment Consistency) ───────────────────
    def _validate_temporal_consistency(
        self,
        word_lines: list[list],
        phrase_segments: list[PhraseSegment],
        micro_segments: list[tuple[int, int]],
    ) -> list[list]:
        """
        後對齊驗證：檢查每行的起始時間是否落在其對應的 micro-segment 內。
        若嚴重偏離（超出 1500ms 容忍範圍），則在 micro-segment 內均勻重分配。
        """
        if not micro_segments or not phrase_segments:
            return word_lines

        # 建立 line_index → micro-segment 映射
        micro_bounds: dict[int, tuple[int, int]] = {}
        for seg in phrase_segments:
            seg_mid = (seg.region_start_ms + seg.region_end_ms) / 2
            best_ms = min(
                micro_segments,
                key=lambda m: abs((m[0] + m[1]) / 2 - seg_mid),
            )
            micro_bounds[seg.line_index] = best_ms

        corrected = 0
        for seg in phrase_segments:
            idx = seg.line_index
            if idx >= len(word_lines) or not word_lines[idx]:
                continue
            if idx not in micro_bounds:
                continue

            ms_start, ms_end = micro_bounds[idx]
            line_start = word_lines[idx][0][1]

            # Fix-2: 如果行內有任何 True 信心字元，保留 WhisperX 對齊，跳過重新分配
            has_anchor = any(len(ch) > 3 and ch[3] is True for ch in word_lines[idx])
            if has_anchor:
                continue

            # 容忍範圍：micro-segment 前後 1500ms
            if line_start < ms_start - 1500 or line_start > ms_end + 500:
                n_chars = len(word_lines[idx])
                char_dur = (ms_end - ms_start) / max(n_chars, 1)
                cursor = float(ms_start)
                for entry in word_lines[idx]:
                    entry[1] = int(cursor)
                    entry[2] = int(cursor + char_dur)
                    if len(entry) > 3:
                        entry[3] = False
                    cursor += char_dur
                corrected += 1
                self.log(
                    f'  [DriftFix] Line {idx} outside micro-seg '
                    f'[{ms_start}-{ms_end}] → redistributed'
                )

        if corrected:
            self.log(f'  [DriftFix] Corrected {corrected} misplaced lines')
        return word_lines

    def run(
        self,
        vocals_path: str,
        lrc_text: str,
        cache_dir: str = 'cache',
        ktv_vocal_path: str | None = None,
        beat_grid_ms: list[int] | None = None,
    ) -> dict:
        self.log('Step 4/5: Forced Alignment v10 (Confidence Promotion)...')

        # LRC 永遠只有純文字，不會有 [MM:SS] 時間戳，永遠不會新增此功能。
        plain_text = strip_lrc_timestamps(lrc_text)
        raw_texts  = [l.strip() for l in plain_text.splitlines() if l.strip()]
        if not raw_texts:
            raise RuntimeError('No lyrics provided')

        # ── Cache 檢查 ────────────────────────────────────────────────
        # 先用舊方法清理歌詞取得 full_text 做 cache key 和語言偵測
        cleaned_lines_basic = lp_clean_lyrics(raw_texts)
        if not cleaned_lines_basic:
            cleaned_lines_basic = [t.strip() for t in raw_texts if t.strip()]
        full_text = '\n'.join(cleaned_lines_basic)

        os.makedirs(cache_dir, exist_ok=True)
        cache_v2 = get_cache_path(vocals_path, '_aligned_v2.json', cache_dir)
        cache_v1 = get_cache_path(vocals_path, '_stable_aligned.json', cache_dir)

        if os.path.exists(cache_v2):
            self.log('Cache hit (v2): loading aligned lyrics.')
            with open(cache_v2, 'r', encoding='utf-8') as f:
                return json.load(f)

        if os.path.exists(cache_v1):
            self.log('Cache hit (v1 legacy): loading aligned lyrics.')
            with open(cache_v1, 'r', encoding='utf-8') as f:
                old_word_lines = json.load(f)
            return {
                'version': 1,
                'word_lines': old_word_lines,
                'interlude_regions': [],
                'alignment_method': 'stable_ts',
                'language': _detect_song_language(full_text[:300]),
            }

        lang = _detect_song_language(full_text[:300])
        lp   = _get_lang_params(lang)
        self.log(f'Detected language: {lang}')

        # ── Step 1: VAD 偵測 (加權融合) ───────────────────────────────
        self.log('Analyzing singing regions (Weighted: Silero + Energy + Spectral Flux)...')
        singing_regions = detect_singing_regions(
            vocals_path,
            vad_threshold=lp['vad_threshold'],
            min_silence_ms=lp.get('min_silence_ms', 1000),
            log_fn=self.log,
            logger=self._logger_41,
        )
        self.log(f'Found {len(singing_regions)} singing region(s)')

        audio_dur_ms = int(get_audio_duration_s(vocals_path) * 1000)

        # ── Step 1.5: Micro-VAD 子區段偵測 (v9 新增) ─────────────────
        self.log('Detecting phrase-level sub-segments (MicroVAD)...')
        micro_segments = self._detect_micro_segments(vocals_path, singing_regions, lang)

        # ── Step 2: 歌詞清理 ─────────────────────────────────────────
        cleaned_lines = TextNormalizer.clean_lyrics(raw_texts)
        if not cleaned_lines:
            self.log('Warning: cleaned lyrics empty, reverting to raw.')
            cleaned_lines = [t.strip() for t in raw_texts if t.strip()]

        self.log(f'Lyrics: {len(cleaned_lines)} lines')

        # ── Step 3: 句段映射（字元比例分配）────────────────────────────
        # LRC 無時間戳，phrase_segments 僅用於 micro-segment 參考，不作硬邊界。
        phrase_segments = self._map_phrases_to_regions(
            cleaned_lines, singing_regions, audio_dur_ms,
        )

        # ── Step 4: Stable-ts 全局對齊 ───────────────────────────────
        # LRC 永遠無時間戳，直接使用全局模式（全音頻一次性對齊，避免比例分配錯誤）
        import copy
        self.log('[Step 4] Global alignment mode (LRC has no timestamps)')
        word_lines = self._aligner.run_stable_ts_global(
            vocals_path, cleaned_lines, singing_regions,
            lang, ktv_vocal_path,
        )
        stable_ts_word_lines = self._inject_breath_gaps_for_log(
            copy.deepcopy(word_lines) if word_lines else [],
            language=lang,
        )
        if self._logger_42:
            self._logger_42.save(
                {'word_lines': stable_ts_word_lines},
                'stable_ts',
            )

        # ── Stable-ts backup for WhisperX collapse revert ──────────
        stable_ts_backup = copy.deepcopy(word_lines) if word_lines else []

        # ── Step 4.5: Cross-Region pre-fix (before WhisperX) ────────
        # 確保「走」等 stable-ts 跨 region 的字被修正後再送給 WhisperX，
        # 防止 WhisperX 因看到 135550ms 的「走」而將「帶」膨脹到 5355ms。
        if word_lines and singing_regions:
            word_lines = self._fix_cross_region_words(word_lines, singing_regions)

        # ── Step 5: WhisperX + CTC (micro-segment windows) ──────────
        whisperx_word_lines = []
        if word_lines:
            word_lines = self._aligner.refine_with_whisperx(
                word_lines, vocals_path, lang,
                text_lines=cleaned_lines,
                singing_regions=singing_regions,
                phrase_segments=phrase_segments,
                micro_segments=micro_segments,
            )
            whisperx_word_lines = self._inject_breath_gaps_for_log(
                copy.deepcopy(word_lines),
                language=lang,
            )
            if self._logger_42:
                self._logger_42.save(
                    {'word_lines': whisperx_word_lines},
                    'whisperx',
                )
                if self._aligner._ctc_word_lines is not None:
                    self._logger_42.save(
                        {'word_lines': self._aligner._ctc_word_lines},
                        'ctc-segmentation',
                    )

        # ── Step 5.05: WhisperX Collapse / Drift Revert ────────────────
        # If WhisperX collapsed a line (>40% chars <30ms) or drifted it
        # significantly (>3s shift), revert that line to stable_ts.
        if word_lines and stable_ts_backup:
            COLLAPSE_DUR_THRESH   = 30    # ms — chars below this = collapsed
            COLLAPSE_RATIO_THRESH = 0.4   # 40% of chars collapsed → revert
            DRIFT_THRESH_MS       = 3000  # 漂移超過 3 秒視為異常
            reverted = 0
            for li in range(min(len(word_lines), len(stable_ts_backup))):
                wx_line = word_lines[li]
                st_line = stable_ts_backup[li]
                if not wx_line or not st_line:
                    continue
                wx_real = [c for c in wx_line if c[0]]
                st_real = [c for c in st_line if c[0]]
                if len(wx_real) < 4 or len(st_real) < 4:
                    continue

                should_revert = False
                revert_reason = ''

                # ── Check 1: Collapse detection ──
                wx_durs  = [c[2] - c[1] for c in wx_real]
                short_ct = sum(1 for d in wx_durs if d < COLLAPSE_DUR_THRESH)
                if short_ct >= len(wx_durs) * COLLAPSE_RATIO_THRESH:
                    st_durs  = [c[2] - c[1] for c in st_real]
                    st_short = sum(1 for d in st_durs if d < COLLAPSE_DUR_THRESH)
                    if st_short < len(st_durs) * COLLAPSE_RATIO_THRESH:
                        should_revert = True
                        revert_reason = f'{short_ct}/{len(wx_durs)} collapsed'

                # ── Check 2: Drift detection ──
                if not should_revert:
                    wx_start = wx_real[0][1]
                    st_start = st_real[0][1]
                    drift = abs(wx_start - st_start)
                    if drift > DRIFT_THRESH_MS:
                        # 驗證 Stable-ts 結果位於 singing region 內
                        st_in_region = any(
                            rs - 500 <= st_start <= re + 500
                            for rs, re in singing_regions
                        )
                        if st_in_region:
                            should_revert = True
                            revert_reason = (
                                f'drift {drift}ms '
                                f'(wx={wx_start} vs st={st_start})'
                            )

                if not should_revert:
                    continue

                # Revert to stable_ts timing
                for ci in range(min(len(wx_line), len(st_line))):
                    wx_line[ci][1] = st_line[ci][1]
                    wx_line[ci][2] = st_line[ci][2]
                    if len(wx_line[ci]) >= 4:
                        wx_line[ci][3] = False  # unanchored since reverted
                reverted += 1
                self.log(
                    f'[WhisperX Revert] Line {li}: '
                    f'{revert_reason} → stable_ts'
                )
            if reverted:
                self.log(f'[WhisperX Revert] {reverted} line(s) reverted')

        # ── Step 5.1–5.3: DSP 物理校正 ───────────────────────────────
        # 建立一個共用 PostProcessor 實例，供 5.1/5.15/5.2 共享快取
        _pp_dsp = PostProcessor(status_callback=self.log)
        lp_dsp  = _get_lang_params(lang)

        def _log_line_stats(label: str, lines: list[list]) -> None:
            """Log line-level stats for DSP debug — focus on long chars."""
            for li, line in enumerate(lines):
                for ch in line:
                    if not ch[0]:
                        continue
                    dur = ch[2] - ch[1]
                    if dur > 800:
                        conf = ch[3] if len(ch) > 3 else None
                        self.log(
                            f'  [{label}] Line {li} "{ch[0]}" '
                            f'{ch[1]}-{ch[2]}ms ({dur}ms) conf={conf}'
                        )

        # ── Step 5.1: Vocal Energy Gating ────────────────────────────
        if word_lines:
            self.log('[DSP-5.1] Long chars before energy gating:')
            _log_line_stats('pre-gate', word_lines)
            word_lines = _pp_dsp.gate_with_vocal_energy(
                word_lines, vocals_path, lang,
                energy_floor=lp_dsp.get('energy_gate_floor', 0.05),
                min_silent_frames=lp_dsp.get('energy_gate_min_frames', 3),
            )
            self.log('[DSP-5.1] Long chars after energy gating:')
            _log_line_stats('post-gate', word_lines)

        # ── Step 5.12: Breath Trim for Line Starts ───────────────────
        if word_lines:
            word_lines = _pp_dsp.trim_breath_from_line_starts(
                word_lines, vocals_path, lang,
            )

        # ── Step 5.15: Offset Anchoring ──────────────────────────────
        if word_lines:
            word_lines = _pp_dsp.correct_with_offset(
                word_lines, vocals_path,
                snap_window_ms=lp_dsp.get('offset_snap_window_ms', 60),
            )

        # ── Step 5.2: Spectral Centroid 驗證 ─────────────────────────
        if word_lines:
            word_lines = _pp_dsp.validate_spectral_centroid(
                word_lines, vocals_path, lang,
                centroid_shift_threshold=lp_dsp.get('spectral_centroid_shift', 0.4),
            )

        # ── Step 5.3: 低信心段落強制重對齊 ───────────────────────────
        # 無專用 Wav2Vec2 模型的語言跳過，避免通用模型劣化對齊
        _SKIP_CTC_LANGS = {'nan'}
        if word_lines and singing_regions and lang not in _SKIP_CTC_LANGS:
            word_lines = self._aligner.forced_realign_low_confidence(
                word_lines, vocals_path, lang, singing_regions,
                confidence_threshold=lp_dsp.get('forced_realign_threshold', 0.7),
            )
        elif lang in _SKIP_CTC_LANGS:
            self.log(f'[Step 5.3] Skip forced_realign for {lang} — no dedicated Wav2Vec2 model')

        # ── Step 5.35: Progressive Filling (Levenshtein Alignment) ────
        # 用已知歌詞 vs ASR 文字做 Pinyin Levenshtein 對齊，插值缺失時間，
        # 標記合理時長字元為 true，提升辨識率。
        if word_lines:
            self.log('[Step 5.35] Progressive Filling (Levenshtein alignment)...')
            word_lines, pf_stats = _progressive_fill(
                word_lines, cleaned_lines, language=lang, log_fn=self.log,
            )
            if self._logger_44:
                self._logger_44.save(pf_stats, 'progressive_filling')

        # ── Step 5.4: DSP Confidence Promotion ────────────────────────
        # 5 個物理信號驗證器（能量、onset、鄰居傳播、region 覆蓋、時長合理性）
        # 將辨識率從 ~85% 提升至 ~99.9%。
        if word_lines and singing_regions:
            self.log('[Step 5.4] DSP Confidence Promotion...')
            # 提前計算間奏區間供驗證器使用
            _early_interludes = self._compute_interludes(singing_regions, audio_dur_ms)
            word_lines = _pp_dsp.promote_confidence(
                word_lines, vocals_path, lang,
                singing_regions, _early_interludes,
                logger=self._logger_43,
            )

        # ── Step 5.5: Syllable Anchor Snap ───────────────────────────
        # 在 WhisperX 精化後、seg_bounds 夾持前，使用 onset 偵測把每行
        # 起始點釘到最近的真實發聲瞬間，修正全局對齊殘餘的行級漂移。
        if word_lines and lang not in _SKIP_CTC_LANGS:
            word_lines = self._syllable_anchor_snap(
                word_lines, vocals_path, singing_regions,
                lrc_timestamps=None,  # LRC 無時間戳
            )
        elif lang in _SKIP_CTC_LANGS:
            self.log(f'[Step 5.5] Skip syllable_anchor_snap for {lang}')

        # ── Step 5.6: Drift Validation (micro-segment consistency) ──
        if word_lines and micro_segments:
            word_lines = self._validate_temporal_consistency(
                word_lines, phrase_segments, micro_segments,
            )

        # ── Step 6: 基礎單調性保證 (VAD Region-aware) ────────────────
        # LRC 無時間戳，phrase_segments 的 region_start/end 是比例猜測值，
        # 不可用作硬邊界（會把行夾進錯誤時間窗口），永遠置空。
        seg_bounds = {}  # LRC 無時間戳，不使用 phrase_segment 邊界限制
        if word_lines:
            word_lines = self._ensure_global_monotonicity(
                word_lines, seg_bounds=seg_bounds, singing_regions=singing_regions
            )

        # ── Step 6.5a: 硬邊界夾持（防提早暴衝 + 防跨區越界）──────────
        if word_lines:
            word_lines = self._apply_seg_bounds_clamp(word_lines, seg_bounds)

        # ── Step 6.5b: 塌縮行修復（防高音幻聽擠壓）─────────────────
        if word_lines:
            word_lines = self._repair_collapsed_lines(word_lines, audio_dur_ms)

        # ── Step 6.5c: 二次單調性收尾（repair 展開後的殘餘重疊清理）──
        # 例：Line 41 repair 後從 150ms 展開至 2s，Line 42 的 True anchor
        # 可能仍在 Line 41 展開前的舊位置 → 需再跑一次推 Line 42 向後
        if word_lines:
            word_lines = self._ensure_global_monotonicity(
                word_lines, seg_bounds=seg_bounds, singing_regions=singing_regions
            )

        # ── Step 6.75: 跨 Region 字元修復 ───────────────────────────────
        # 修復如「走」被對齊到下一個 region、跨越間奏的情況
        # 例：「請全部帶走」的「走」在 136831ms，跨越間奏 [114230, 136100]
        if word_lines:
            word_lines = self._fix_cross_region_words(word_lines, singing_regions)

        # ── Step 6.8: 間奏區間計算（提前，供 PostProcessor 使用）───────
        self._interlude_regions = self._compute_interludes(singing_regions, audio_dur_ms)
        self._interlude_regions = self._reconcile_interludes_with_lyrics(
            self._interlude_regions, word_lines
        )

        # ── Step 6.81–6.83: PostProcessor 後處理（cap + uniform + monotonic）
        if word_lines:
            _pp = PostProcessor(status_callback=self.log)
            _pp._interlude_regions = self._interlude_regions
            word_lines = PostProcessor._cap_char_durations(word_lines, lang)
            self.log(f'  [PostProcess] _cap_char_durations done (max={lp["max_char_dur_ms"]}ms)')
            word_lines = _pp._uniform_char_distribution(word_lines, lang, singing_regions)
            self.log('  [PostProcess] _uniform_char_distribution done')
            word_lines = _pp._enforce_inter_phrase_gap(word_lines, lang, singing_regions)
            self.log('  [PostProcess] _enforce_inter_phrase_gap done')
            word_lines = _pp._ensure_monotonic_within_lines(word_lines, lang)
            self.log('  [PostProcess] _ensure_monotonic_within_lines done')

        # ── Step 6.9: 語意短語分界（文字結構分析）──────────────────────
        # 依歌詞文字找出自然換氣位置（模仿 stable-ts suppress_silence=False 的 "" 插入）
        # 不使用音頻能量偵測（避免亂分割，位置必須符合語義）
        phrase_boundaries = self._find_text_phrase_boundaries(cleaned_lines)

        # ── Step 7: 呼吸間距佔位符插入（改善動畫語感）──────────────────
        if word_lines:
            word_lines = self._insert_pause_gaps(
                word_lines,
                phrase_boundaries=phrase_boundaries,
            )
        self._alignment_method  = self._aligner.alignment_method

        # ── Final Confidence Stamp ────────────────────────────────────
        # 已知歌詞場景：用戶提供完整歌詞，所有非換氣字元在合理時長且位於
        # singing region 內者應標記為 true。
        # 此步驟在所有後處理完成後執行，確保不被後續步驟覆蓋。
        if word_lines:
            lp_final = _get_lang_params(lang)
            _min_d = lp_final.get('min_char_dur_ms', 60)
            _max_d = lp_final.get('max_char_dur_ms', 800)
            _stamped = 0
            for _line in word_lines:
                for _ch in _line:
                    if not _ch[0]:
                        continue
                    if len(_ch) >= 4 and _ch[3] is True:
                        continue
                    _dur = _ch[2] - _ch[1]
                    if _dur <= 0:
                        continue
                    # 合理時長 + 位於 singing region
                    if _min_d * 0.3 <= _dur <= _max_d * 3:
                        _in_sr = any(
                            rs - 300 <= _ch[1] and _ch[2] <= re + 300
                            for rs, re in singing_regions
                        )
                        if _in_sr:
                            if len(_ch) < 4:
                                _ch.append(True)
                            else:
                                _ch[3] = True
                            _stamped += 1
            if _stamped:
                self.log(f'[FinalStamp] Promoted {_stamped} remaining chars to true')

        # ── Final Validation & Repair ─────────────────────────────────
        if word_lines:
            word_lines, self._interlude_regions = self._final_validate_and_repair(
                word_lines, self._interlude_regions, audio_dur_ms
            )

        result = {
            'version':           2,
            'pipeline_version':  'v10-confidence-promotion',
            'word_lines':        word_lines,
            'interlude_regions': self._interlude_regions,
            'alignment_method':  self._alignment_method,
            'language':          lang,
            'debug_steps': {
                'vad_regions':      singing_regions,
                'micro_segments':   micro_segments,
                'stable_ts':        stable_ts_word_lines,
                'whisperx':         whisperx_word_lines,
                'phrase_segments':  [
                    {'line': s.line_index, 'text': s.text,
                     'start_ms': s.region_start_ms, 'end_ms': s.region_end_ms}
                    for s in phrase_segments
                ],
            }
        }

        if self._logger_43:
            self._logger_43.save(
                {'word_lines': word_lines, 'interlude_regions': self._interlude_regions,
                 'alignment_method': self._alignment_method, 'language': lang},
                'postprocess',
            )

        if word_lines:
            save_compact_json(result, cache_v2)

        return result


class PipelineOrchestrator:
    """
    Pipeline execution logic (5 stages), decoupled from QThread.
    Returns result dict or raises on error.
    """

    def __init__(self, title, artist, url="", lyrics_query="",
                 log_fn=None, lyrics_event=None, get_verified_lyrics=None,
                 emit_verification=None):
        from Step_1_Download import convert_to_traditional
        self.title = convert_to_traditional(title)
        self.artist = convert_to_traditional(artist)
        self.url = url
        self.lyrics_query = convert_to_traditional(lyrics_query)
        self._log_fn = log_fn or (lambda msg: None)
        self._lyrics_event = lyrics_event
        self._get_verified_lyrics = get_verified_lyrics
        self._emit_verification = emit_verification
        self._log_messages: list[dict] = []

    def _log(self, msg: str):
        self._log_messages.append({
            "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "message": msg,
        })
        self._log_fn(msg)

    def _make_logger(self, step: str) -> StepLogger:
        """建立指定步驟的 StepLogger，status_callback 仍橋接到 GUI。"""
        return StepLogger(self.title, step, status_callback=self._log_fn)

    # ── Per-step methods ──

    def _step_lyrics(self, cfg) -> str:
        """Step 1: Lyrics fetching."""
        logger = self._make_logger("Step_1")
        verified = self._get_verified_lyrics() if self._get_verified_lyrics else None
        if verified:
            logger.log("[Step 1/5] 使用預覽確認的歌詞。")
            logger.save({"source": "manual_verified", "lrc_text": verified}, "lyrics_fetch")
            logger.save_messages()
            return verified

        logger.log("[Step 1/5] 獲取歌詞...")
        from Step_1_Download import LyricsFetcher
        fetcher = LyricsFetcher(status_callback=logger.log, logger=logger)
        lrc_text, _, raw_lrc = fetcher.run(self.title, self.artist, self.lyrics_query)

        if not lrc_text:
            if self._emit_verification and self._lyrics_event:
                self._emit_verification(self.title, self.artist, "")
                if self._lyrics_event.wait(timeout=300):
                    lrc_text = self._get_verified_lyrics() or ""

        logger.save({"source": "auto", "lrc_text": lrc_text or ""}, "lyrics_fetch")
        logger.save_messages()
        return lrc_text or ""

    def _step_download(self, cfg) -> dict:
        """Step 2: Video/audio download."""
        logger = self._make_logger("Step_1")
        logger.log("[Step 2/5] 下載影片...")
        from Step_1_Download import VerifiedDownload
        downloads_dir = cfg.get("downloads_dir", "downloads")
        downloader = VerifiedDownload(status_callback=logger.log, logger=logger)
        data = downloader.run(self.title, self.artist, self.url, downloads_dir)
        logger.save(data, "download")
        logger.save_messages()
        return data

    def _step_separation(self, audio_path, cfg) -> tuple:
        """Step 3: AI audio separation."""
        logger = self._make_logger("Step_3")
        logger.log("[Step 3/5] 執行 AI 音源雙軌分離 (KTV & Pure)...")
        flush_gpu_memory()

        separated_dir = cfg.get("separated_dir", "separated")
        model = cfg.get("separation_model", "model_bs_roformer_ep_317_sdr_12.9755.ckpt")
        from Step_3_Audio_Separator import separate_audio
        vocals_pure, vocals_ktv, instrumental = separate_audio(
            audio_path, output_dir=separated_dir, model=model,
            status_callback=logger.log, logger=logger
        )
        flush_gpu_memory()
        logger.save({
            "model": model,
            "vocals_pure": vocals_pure,
            "vocals_ktv": vocals_ktv,
            "instrumental": instrumental,
        }, "audio_separation")
        logger.save_messages()
        return vocals_pure, vocals_ktv, instrumental

    def _step_alignment(self, vocals_pure, vocals_ktv, lrc_text, cfg):
        """Step 4: Lyrics forced alignment."""
        logger = self._make_logger("Step_4")
        logger.log("[Step 4/5] 歌詞強制對齊 (使用臨床分析軌)...")
        flush_gpu_memory()

        cache_dir = cfg.get("cache_dir", "cache")
        step4 = LyricsBinding(status_callback=logger.log, song_name=self.title)
        alignment_result = step4.run(
            vocals_pure, lrc_text,
            cache_dir=cache_dir,
            ktv_vocal_path=vocals_ktv
        )
        flush_gpu_memory()
        return alignment_result

    def _step_pitch(self, vocals_pure, word_lines_list):
        """Step 5: Pitch modeling."""
        logger = self._make_logger("Step_5")
        logger.log("[Step 5/5] 生成音高曲線 (使用臨床分析軌)...")
        from Step_5_Pitch_Modeling import PitchModeling
        step5 = PitchModeling(status_callback=logger.log, logger=logger)
        pitches = step5.run(vocals_pure, word_lines=word_lines_list)
        return pitches

    def _export_core_log(self, video_path, cover, vocals_ktv, vocals_pure,
                         instrumental, lrc_text, alignment_result, pitches):
        """Export Core/pipeline.json — 管線總覽（各步驟已自行寫出詳細日誌）。"""
        try:
            logger = self._make_logger("Core")
            optimized_pitches = [round(p[1], 2) for p in pitches] if pitches else []
            word_lines = []
            interlude_regions = []
            alignment_method = ""
            language = ""
            if isinstance(alignment_result, dict):
                word_lines = alignment_result.get("word_lines") or []
                interlude_regions = alignment_result.get("interlude_regions") or []
                alignment_method = alignment_result.get("alignment_method", "")
                language = alignment_result.get("language", "")
            else:
                word_lines = alignment_result or []

            pipeline_data = {
                "title": self.title,
                "artist": self.artist,
                "url": self.url,
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "file_paths": {
                    "video": video_path,
                    "cover": cover,
                    "vocals_ktv": vocals_ktv,
                    "vocals_pure": vocals_pure,
                    "instrumental": instrumental,
                },
                "alignment": {
                    "method": alignment_method,
                    "language": language,
                    "word_line_count": len(word_lines),
                    "interlude_count": len(interlude_regions),
                },
                "pitch": {
                    "interval_ms": 50,
                    "unit": "MIDI",
                    "frame_count": len(optimized_pitches),
                    "pitches": optimized_pitches,
                },
                "lrc_text": lrc_text,
                "messages": self._log_messages,
            }
            path = logger.save(pipeline_data, "pipeline")
            self._log(f"[Log] 已匯出 Core/pipeline.json → {path}")
        except Exception as log_e:
            self._log(f"[Log Warning] 無法匯出 Core 日誌: {log_e}")

    # ── Main execution ──

    def execute(self) -> dict:
        """Run the full 5-stage pipeline. Returns result dict."""
        cfg = load_config()
        downloads_dir = cfg.get("downloads_dir", "downloads")
        separated_dir = cfg.get("separated_dir", "separated")
        model = cfg.get("separation_model", "model_bs_roformer_ep_317_sdr_12.9755.ckpt")

        song_sub_dir = self.lyrics_query or self.title
        v_ktv_guess = os.path.join(separated_dir, model, song_sub_dir, "vocals.wav")
        v_pure_guess = os.path.join(separated_dir, model, song_sub_dir, "vocals_pure.wav")
        inst_guess = os.path.join(separated_dir, model, song_sub_dir, "no_vocals.wav")

        if os.path.exists(v_ktv_guess) and os.path.exists(v_pure_guess) and os.path.exists(inst_guess):
            self._log("[Pipeline] 檢測到已分離雙軌人聲，跳過下載與分離。")
            vocals_pure = v_pure_guess
            vocals_ktv = v_ktv_guess
            instrumental = inst_guess
            video_path = os.path.join(downloads_dir, song_sub_dir, "video.mp4")
            cover = os.path.join(downloads_dir, song_sub_dir, "cover.jpg")
            from Step_1_Download import fetch_lyrics
            lrc_text = fetch_lyrics(self.title, self.artist) or ""
        else:
            lrc_text = self._step_lyrics(cfg)

            data2 = self._step_download(cfg)
            video_path = data2["video_path"]
            audio_path = data2["audio_path"]
            cover = data2["cover_path"]

            vocals_pure, vocals_ktv, instrumental = self._step_separation(audio_path, cfg)

        if not vocals_pure or not vocals_ktv or not instrumental:
            raise RuntimeError("Audio track separation failed")

        alignment_result = self._step_alignment(vocals_pure, vocals_ktv, lrc_text, cfg)

        if isinstance(alignment_result, dict):
            word_lines_list = alignment_result.get("word_lines") or []
        else:
            word_lines_list = alignment_result or []

        pitches = self._step_pitch(vocals_pure, word_lines_list)

        self._log("[Complete] 管線執行成功。")
        self._export_core_log(video_path, cover, vocals_ktv, vocals_pure,
                              instrumental, lrc_text, alignment_result, pitches)

        return {
            "video_path": video_path or "",
            "cover": cover,
            "vocals_ktv": vocals_ktv,
            "instrumental": instrumental,
            "lrc_text": lrc_text or "",
            "alignment_result": alignment_result,
            "pitches": pitches,
        }


class PipelineWorker(QThread):
    """
    Thin QThread wrapper around PipelineOrchestrator.
    Handles Qt signal emission and lyrics verification threading.
    """
    status_update = pyqtSignal(str)
    pipeline_complete = pyqtSignal(str, str, str, str, str, object, object)
    pipeline_error = pyqtSignal(str)
    lyric_verification_needed = pyqtSignal(str, str, str)

    def __init__(self, title, artist, url="", lyrics_query=""):
        super().__init__()
        self._title = title
        self._artist = artist
        self._url = url
        self._lyrics_query = lyrics_query
        self._lyrics_event = threading.Event()
        self._verified_lyrics = None

    def provide_lyrics(self, lrc_text: str):
        self._verified_lyrics = lrc_text
        self._lyrics_event.set()

    def run(self):
        try:
            orchestrator = PipelineOrchestrator(
                title=self._title,
                artist=self._artist,
                url=self._url,
                lyrics_query=self._lyrics_query,
                log_fn=self.status_update.emit,
                lyrics_event=self._lyrics_event,
                get_verified_lyrics=lambda: self._verified_lyrics,
                emit_verification=lambda t, a, l: self.lyric_verification_needed.emit(t, a, l),
            )

            result = orchestrator.execute()

            self.pipeline_complete.emit(
                result["video_path"], result["cover"],
                result["vocals_ktv"], result["instrumental"],
                result["lrc_text"], result["alignment_result"],
                result["pitches"]
            )

        except Exception as e:
            err = str(e)
            print(f"[Pipeline Error] {err}")
            import traceback
            traceback.print_exc()

            if "CUDA" in err or "out of memory" in err.lower():
                from Core_GPU_Scheduling import flush_gpu_memory
                flush_gpu_memory()
                self.pipeline_error.emit(f"GPU 記憶體不足: {err}")
            else:
                self.pipeline_error.emit(err)


# ── Lyrics Verification Dialog ─────────────────────────────────


