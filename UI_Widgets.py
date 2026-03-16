"""
UI_Widgets: 核心播放視覺效果與自定 UI 組件
================================================================
本模組包含用於播放介面的高度自訂化 PyQt6 組件，致力於極致的長效視覺動態與流感。

主要組件：
1. **卡拉OK歌詞 (KaraokeLyricsWidget)**:
   - 核心渲染器，支援「逐字填色」平滑動畫。
   - **Hard Gating**: 基於間奏區間自動隱藏/顯示歌詞，並提供 KTV 風格的預顯示 (Pre-show) 效果。
2. **鋼琴卷簾 (PianoRollWidget)**:
   - JOYSOUND 風格的實時音高追蹤系統。
   - 展示參考音高方塊 (NoteBlocks) 與使用者音準線 (Pitch Trails)，支援技巧標記展示。
3. **播放控制 (PlaybackControlsWidget)**:
   - 多功能控制列，整合進度條、音藍控制、人聲/伴奏切換與移調功能。
4. **專輯封面背景 (AlbumArtWidget)**:
   - 動態背景元件，提供封面圖片的 Smooth Scaling 與暗色漸層疊加，替代無 MV 的音訊場景。

技術亮點：
- **Render Cache**: 自定義路徑快取，確保在 60FPS 下執行複雜的歌詞填色渲染而不掉幀。
- **Accuracy Color**: 使用者音準曲線會根據相對於參考音高的偏差即時改變顏色。
"""

import math
from collections import deque, Counter
from dataclasses import dataclass

from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QLabel, QPushButton, QSlider, QSizePolicy
)
from PyQt6.QtCore import Qt, QRectF, QPointF, QTimer
from PyQt6.QtGui import (
    QPainter, QPainterPath, QColor, QFont, QFontMetrics, QPen, QLinearGradient,
    QPixmap, QImage
)
from PyQt6.QtMultimedia import QMediaPlayer

import os
import random

import numpy as np

from Core_Backend import get_text, format_time


# ══════════════════════════════════════════════════════════════════════════════
# Album Art Background Widget
# ══════════════════════════════════════════════════════════════════════════════

class AlbumArtWidget(QWidget):
    """顯示封面圖片搭配暗色漸層疊加，無 MV 時使用。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self._scaled: QPixmap | None = None
        self._last_size = None

    def set_cover(self, cover_path: str):
        """載入封面圖片。若路徑無效則清除。"""
        if cover_path and os.path.exists(cover_path):
            self._pixmap = QPixmap(cover_path)
            if self._pixmap.isNull():
                self._pixmap = None
        else:
            self._pixmap = None
        self._scaled = None
        self._last_size = None
        self.update()

    def clear_cover(self):
        self._pixmap = None
        self._scaled = None
        self._last_size = None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        w, h = self.width(), self.height()

        if self._pixmap and not self._pixmap.isNull():
            # 只在尺寸改變時重新縮放
            cur_size = (w, h)
            if self._scaled is None or self._last_size != cur_size:
                self._scaled = self._pixmap.scaled(
                    w, h,
                    Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                    Qt.TransformationMode.SmoothTransformation
                )
                self._last_size = cur_size

            # 置中裁切
            sx = (self._scaled.width() - w) // 2
            sy = (self._scaled.height() - h) // 2
            painter.drawPixmap(0, 0, self._scaled, sx, sy, w, h)

            # 暗色漸層疊加 (上下各一道)
            overlay = QLinearGradient(0, 0, 0, h)
            overlay.setColorAt(0.0, QColor(0, 0, 0, 160))
            overlay.setColorAt(0.4, QColor(0, 0, 0, 80))
            overlay.setColorAt(0.6, QColor(0, 0, 0, 80))
            overlay.setColorAt(1.0, QColor(0, 0, 0, 180))
            painter.fillRect(0, 0, w, h, overlay)
        else:
            # 無封面：純暗色背景
            grad = QLinearGradient(0, 0, 0, h)
            grad.setColorAt(0, QColor(5, 5, 18))
            grad.setColorAt(1, QColor(10, 10, 25))
            painter.fillRect(self.rect(), grad)

        painter.end()


# Backward compat alias
ParticleBackgroundWidget = AlbumArtWidget


# ══════════════════════════════════════════════════════════════════════════════
# Karaoke Lyrics Widget
# ══════════════════════════════════════════════════════════════════════════════

class KaraokeLyricsWidget(QWidget):
    """基於 QPainter 繪製的卡拉OK歌詞，支援逐字填色效果。"""

    PRE_SHOW_MS = 1500        # ★ 間奏結束前預顯示歌詞的時間 (ms)
    LINE_GAP_THRESHOLD = 5000 # ★ 行間隔超過此值視為間奏 (ms)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("karaoke_lyrics")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(140)

        self._lines = []
        self._position_ms = 0
        self._current_line_idx = -1
        self._interlude_regions: list[tuple[int, int]] = []  # ★ 間奏區間

        self._current_font = QFont("Microsoft YaHei", 32, QFont.Weight.Black)
        self._other_font = QFont("Microsoft YaHei", 24, QFont.Weight.Bold)
        self._interlude_font = QFont("Microsoft YaHei", 24, QFont.Weight.Bold)  # ★ 間奏提示字型

        self._base_color = QColor("#FFFFFF")
        self._stroke_color = QColor("#000000")
        self._bg_color = QColor(10, 10, 22, 210)
        self._last_position_ms = -1

        # ── Render cache (invalidated on lyrics change) ──
        self._path_cache: dict[tuple, tuple] = {}   # (line_idx, font_key) → (QPainterPath, tw, asc, desc)
        self._widths_cache: dict[tuple, tuple] = {}  # (line_idx,) → (word_widths_list, total_width)

    # ── 公開 API ──

    def _invalidate_cache(self):
        self._path_cache.clear()
        self._widths_cache.clear()

    def set_lyrics(self, lyrics: list[tuple[int, str]]):
        """LRC 備用模式：將每一行視為單一的「字」，在其持續時間內填滿顏色。"""
        word_lines = []
        for i, (ts, text) in enumerate(lyrics):
            if not text.strip():
                continue
            next_ts = lyrics[i + 1][0] if i + 1 < len(lyrics) else ts + 5000
            end_ms = next_ts - 50
            if end_ms <= ts:
                end_ms = ts + 1000
            word_lines.append([(text, ts, end_ms)])
        self._lines = word_lines
        self._current_line_idx = -1
        self._position_ms = 0
        self._invalidate_cache()
        self.update()

    def set_word_lyrics(self, lines):
        """逐字卡拉OK模式。lines = [[文字 text, 開始毫秒 start_ms, 結束毫秒 end_ms], ...]"""
        self._lines = [[(w[0], w[1], w[2]) for w in line] for line in lines if line]
        self._current_line_idx = self._find_current_line(self._position_ms)
        # 歌詞更新後重新驗證間奏區間（間奏可能先於歌詞設定）
        if self._interlude_regions:
            self._interlude_regions = self._filter_interlude_regions(self._interlude_regions)
        self._invalidate_cache()
        self.update()

    def update_position(self, position_ms: int):
        if abs(position_ms - self._last_position_ms) < 33:
            return
        self._last_position_ms = position_ms
        self._position_ms = position_ms
        self._current_line_idx = self._find_current_line(position_ms)
        self.update()

    def clear(self):
        self._lines = []
        self._current_line_idx = -1
        self._position_ms = 0
        self._interlude_regions = []
        self._invalidate_cache()
        self.update()

    def set_interlude_regions(self, regions):
        """設定間奏區間列表，用於 Hard Gating 抑制動畫。"""
        raw = [(r[0], r[1]) for r in regions] if regions else []
        self._interlude_regions = self._filter_interlude_regions(raw)

    def _filter_interlude_regions(self, regions):
        """過濾掉與歌詞行重疊的間奏區間（防禦性：即使後端沒修好也不亂跳）。"""
        if not regions or not self._lines:
            return regions
        filtered = []
        for r_start, r_end in regions:
            has_lyrics = any(
                line and line[0][1] < r_end and line[-1][2] > r_start
                and line[0][0]  # 排除純換氣佔位
                for line in self._lines
            )
            if not has_lyrics:
                filtered.append((r_start, r_end))
        return filtered

    def _is_in_line_gap(self, pos_ms: int) -> bool:
        """若當前位置落在兩行之間且間隔 > LINE_GAP_THRESHOLD，視為間奏。
        但若該時段不在任何已知間奏區間內，則不觸發（避免誤殺正常演唱）。"""
        if not self._lines:
            return False
        idx = self._current_line_idx
        if 0 <= idx < len(self._lines) - 1:
            current_end = self._lines[idx][-1][2]
            next_start  = self._lines[idx + 1][0][1]
            gap = next_start - current_end
            if gap > self.LINE_GAP_THRESHOLD and pos_ms > current_end:
                if self._interlude_regions:
                    for il_start, il_end in self._interlude_regions:
                        if il_start <= pos_ms <= il_end:
                            return True
                    return False  # gap 不在已知間奏區間 → 不觸發
                return True
        # ★ 最後一行結束後視為 Outro
        if idx == len(self._lines) - 1 and self._lines[idx]:
            last_end = self._lines[idx][-1][2]
            if pos_ms > last_end + 2000:
                return True
        return False

    def _is_in_interlude(
        self,
        pos_ms: int,
        current_line_start_ms: int = -1,
        current_line_end_ms: int = -1,
    ) -> bool:
        """
        檢查播放位置是否在間奏「核心抑制區」內（三層緩衝保護）。

        緩衝邏輯：
        ① 間奏開始後 TRAIL_MS(300ms) 才啟動抑制
            → 讓跨邊界的行動畫完整跑完，不被截斷
        ② 間奏結束前 LEAD_MS(200ms) 提前解除抑制
            → 讓下一行第一個字準時亮起，不遲到
        ③ 若當前行在間奏「之前」就已開始，直接放行（不抑制）
            → 防止正在演唱中的行被硬切

        ④ 已移除 Ghost 幽靈行抑制 — 完全信任 VAD，後端 Phase 7 已處理呼吸空間
        """
        TRAIL_MS = 300    # 間奏後多久才抑制 (ms)
        LEAD_MS  = 200    # 間奏前多久提前解除 (ms)

        for start, end in self._interlude_regions:
            gate_start = start + TRAIL_MS
            gate_end   = end   - LEAD_MS
            if gate_end <= gate_start:   # 間奏太短（< 500ms），跳過
                continue

            # ④ 延伸 gate_end 到下一行歌詞開始前 PRE_SHOW_MS，
            #    避免間奏結束與歌詞開始之間的死區閃爍
            next_line_start = None
            for line in self._lines:
                if line and line[0][1] > end:
                    next_line_start = line[0][1]
                    break
            if next_line_start is not None:
                gate_end = max(gate_end, next_line_start - self.PRE_SHOW_MS)

            if gate_start <= pos_ms <= gate_end:
                # ③ 當前行在間奏前已開始 → 允許繼續，不截斷
                if current_line_start_ms >= 0 and current_line_start_ms < start:
                    return False
                # ★ 歌詞優先：若播放位置在當前行的時間範圍內，不抑制
                if (current_line_start_ms >= 0 and current_line_end_ms > 0
                        and current_line_start_ms <= pos_ms <= current_line_end_ms):
                    return False
                return True
        return False

    def _get_interlude_label(self, pos_ms: int) -> str:
        """判斷間奏類型：Intro / Interlude / Outro。"""
        for i, (start, end) in enumerate(self._interlude_regions):
            if start - 500 <= pos_ms <= end + 500:
                if start <= 2000:
                    return "Intro"
                has_after = any(line[0][1] > end for line in self._lines if line)
                return "Interlude" if has_after else "Outro"
        # 行間隔觸發 → 判斷是否為 Outro
        idx = self._current_line_idx
        if idx >= len(self._lines) - 1 and self._lines:
            last_end = self._lines[-1][-1][2]
            if pos_ms > last_end + 2000:
                return "Outro"
        return "Interlude"

    def _find_next_line_idx(self, pos_ms: int) -> int:
        """找到 pos_ms 之後第一行歌詞的索引，無則回傳 -1。"""
        for i, line in enumerate(self._lines):
            if line and line[0][1] > pos_ms:
                return i
        return -1

    def _get_current_interlude_duration(self, pos_ms: int) -> int | None:
        """回傳當前所在間奏區間的持續時間 (ms)，不在間奏中則回傳 None。"""
        for start, end in self._interlude_regions:
            if start <= pos_ms <= end:
                return end - start
        return None

    # ── 內部方法 ──

    def _find_current_line(self, pos_ms):
        if not self._lines:
            return -1
        # 快速路徑：二分搜尋（資料正確時 O(log n)）
        lo, hi = 0, len(self._lines) - 1
        result = -1
        while lo <= hi:
            mid = (lo + hi) // 2
            if not self._lines[mid]:
                hi = mid - 1
                continue
            if self._lines[mid][0][1] <= pos_ms:
                result = mid
                lo = mid + 1
            else:
                hi = mid - 1
        # 驗證：若結果行已結束超過 5 秒，二分搜尋可能被非單調資料誤導
        if result >= 0 and self._lines[result]:
            if self._lines[result][-1][2] < pos_ms - 5000:
                result = self._linear_scan_line(pos_ms)
        return result

    def _linear_scan_line(self, pos_ms):
        """線性掃描 fallback：找包含 pos_ms 的行，或最近的已開始行。"""
        best = -1
        best_dist = float('inf')
        for i, line in enumerate(self._lines):
            if not line:
                continue
            start, end = line[0][1], line[-1][2]
            if start <= pos_ms <= end:
                return i  # 完美匹配：pos 在行內
            if start <= pos_ms:
                dist = pos_ms - end
                if dist < best_dist:
                    best_dist = dist
                    best = i
        return best

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)

        painter.setBrush(self._bg_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(self.rect(), 12, 12)

        if not self._lines:
            painter.setFont(self._other_font)
            painter.setPen(QColor("#666666"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             get_text("waiting_lyrics"))
            painter.end()
            return

        w = self.width()
        h = self.height()
        top_y = h * 0.35
        bottom_y = h * 0.75
        idx = self._current_line_idx

        # ★ 間奏 Hard Gating + KTV 風格預顯示
        current_line_start = -1
        current_line_end   = -1
        if 0 <= idx < len(self._lines) and self._lines[idx]:
            current_line_start = self._lines[idx][0][1]
            current_line_end   = self._lines[idx][-1][2]

        in_interlude = (
            self._is_in_interlude(self._position_ms, current_line_start, current_line_end)
            or self._is_in_line_gap(self._position_ms)
        )

        if in_interlude:
            # ── 間奏模式：顯示 Intro/Interlude/Outro 標籤，隱藏歌詞 ──
            label = self._get_interlude_label(self._position_ms)
            next_idx = self._find_next_line_idx(self._position_ms)
            next_start = self._lines[next_idx][0][1] if next_idx >= 0 else None
            time_until = (next_start - self._position_ms) if next_start else float('inf')

            # 只在間奏夠長時才預顯示（短間奏直接跳到歌詞）
            interlude_dur = self._get_current_interlude_duration(self._position_ms)
            allow_preshow = (interlude_dur is None or interlude_dur > self.PRE_SHOW_MS * 2)

            # ⑤ 若前一行尚未結束，不預顯示（避免動畫重疊偷跑）
            if allow_preshow and next_idx > 0 and self._lines[next_idx - 1]:
                prev_line_end = self._lines[next_idx - 1][-1][2]
                if self._position_ms < prev_line_end + 200:
                    allow_preshow = False

            if allow_preshow and time_until <= self.PRE_SHOW_MS and next_idx >= 0:
                # ★ 預顯示模式：標籤淡出 + 歌詞淡入（KTV 風格）
                pre_ratio = 1.0 - (time_until / self.PRE_SHOW_MS)
                lyrics_opacity = max(0.0, min(1.0, pre_ratio))

                # 間奏標籤（隨歌詞出現而淡出）
                label_alpha = int(110 * max(0.0, 1.0 - pre_ratio * 1.5))
                if label_alpha > 2:
                    painter.setFont(self._interlude_font)
                    painter.setPen(QColor(255, 255, 255, label_alpha))
                    painter.drawText(
                        QRectF(0, 0, w, h * 0.25),
                        Qt.AlignmentFlag.AlignCenter,
                        f"♪  {label}  ♪"
                    )

                # 預顯示即將演唱的歌詞
                next_even = (next_idx % 2 == 0)
                self._paint_plain(painter, self._lines[next_idx],
                                  top_y if next_even else bottom_y,
                                  w, opacity=lyrics_opacity, line_idx=next_idx)
                if next_idx + 1 < len(self._lines):
                    self._paint_plain(painter, self._lines[next_idx + 1],
                                      bottom_y if next_even else top_y,
                                      w, opacity=lyrics_opacity * 0.6,
                                      line_idx=next_idx + 1)
            else:
                # ★ 純間奏模式：僅顯示標籤，不顯示歌詞
                painter.setFont(self._interlude_font)
                painter.setPen(QColor(255, 255, 255, 110))
                painter.drawText(
                    self.rect(), Qt.AlignmentFlag.AlignCenter,
                    f"♪  {label}  ♪"
                )
        else:
            # ── 正常歌詞模式 ──
            visible_lines = {}
            if 0 <= idx < len(self._lines):
                is_even = (idx % 2 == 0)
                visible_lines[idx] = (top_y if is_even else bottom_y, True)
                if idx + 1 < len(self._lines):
                    visible_lines[idx + 1] = (bottom_y if is_even else top_y, False)
                elif idx - 1 >= 0:
                    visible_lines[idx - 1] = (bottom_y if is_even else top_y, False)
            elif self._lines and idx < 0:
                visible_lines[0] = (top_y, False)
                if len(self._lines) > 1:
                    visible_lines[1] = (bottom_y, False)

            for li, (cy, is_current) in visible_lines.items():
                if is_current:
                    self._paint_fill(painter, self._lines[li], cy, w)
                else:
                    opacity = 1.0 if li > self._current_line_idx else 0.4
                    self._paint_plain(painter, self._lines[li], cy, w, opacity, line_idx=li)

        painter.end()

    def _line_text(self, line):
        # Short "" breath tokens (< 2000ms) → ideographic space so fill flows through them.
        # Long "" interlude tokens (≥ 2000ms) → skip (hard-gated by _is_in_interlude anyway).
        parts = []
        for w in line:
            if w[0]:
                parts.append(w[0])
            elif w[2] - w[1] < 2000:
                parts.append(" ")  # half-width space for breath marker
        return "".join(parts)

    def _get_cached_path(self, line_idx: int, line, font, font_key: str):
        """回傳快取的 (QPainterPath, text_width, ascent, descent)。"""
        key = (line_idx, font_key)
        cached = self._path_cache.get(key)
        if cached is not None:
            return cached
        text = self._line_text(line)
        fm = QFontMetrics(font)
        tw = fm.horizontalAdvance(text)
        asc, desc = fm.ascent(), fm.descent()
        path = QPainterPath()
        path.addText(0, 0, font, text)
        result = (path, tw, asc, desc)
        self._path_cache[key] = result
        return result

    def _get_cached_widths(self, line_idx: int, line, font):
        """回傳快取的每字寬度列表和總寬度。"""
        key = (line_idx,)
        cached = self._widths_cache.get(key)
        if cached is not None:
            return cached
        fm = QFontMetrics(font)
        widths = [
            fm.horizontalAdvance(
                w[0] if w[0] else (" " if w[2] - w[1] < 2000 else "")
            )
            for w in line
        ]
        total = sum(widths)
        result = (widths, total)
        self._widths_cache[key] = result
        return result

    def _draw_stroked_path(self, painter, path, x, y, fill_brush, stroke_color, stroke_width=4):
        """繪製預建的 QPainterPath，透過 translate 移動位置。"""
        painter.save()
        painter.translate(x, y)
        pen = QPen(stroke_color, stroke_width, Qt.PenStyle.SolidLine,
                   Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill_brush)
        painter.drawPath(path)
        painter.restore()

    def _paint_plain(self, painter, line, cy, w, opacity=1.0, line_idx=-1):
        font = self._other_font
        path, tw, asc, desc = self._get_cached_path(line_idx, line, font, 'other')
        x = max(20.0, (w - tw) / 2)
        if cy > self.height() / 2:
            x = min(w - tw - 20.0, (w - tw) / 2)
        y = cy + (asc - desc) / 2

        painter.save()
        painter.setOpacity(opacity)
        self._draw_stroked_path(painter, path, x, y, QColor(255, 255, 255), self._stroke_color, stroke_width=4)
        painter.restore()

    def _paint_fill(self, painter, line, cy, w):
        idx = self._current_line_idx
        font = self._current_font
        path, tw, asc, desc = self._get_cached_path(idx, line, font, 'current')
        is_even = (idx % 2 == 0)
        x = 30.0 if is_even else (w - tw - 30.0)
        y = cy + (asc - desc) / 2

        self._draw_stroked_path(painter, path, x, y, QColor(255, 255, 255), self._stroke_color, stroke_width=6)

        word_widths, total_w = self._get_cached_widths(idx, line, font)
        fill_w = self._calc_fill(line, word_widths, total_w)
        if fill_w > 0:
            painter.save()
            painter.setClipRect(QRectF(x - 10, y - asc - 10,
                                       fill_w + 10, asc + desc + 20))
            grad = QLinearGradient(0, y - asc, 0, y + desc)
            grad.setColorAt(0.0, QColor("#00FFFF"))
            grad.setColorAt(0.5, QColor("#0088FF"))
            grad.setColorAt(1.0, QColor("#FF00FF"))
            self._draw_stroked_path(painter, path, x, y, grad, self._stroke_color, stroke_width=6)
            painter.restore()

    def _calc_fill(self, line, word_widths: list[float], max_fill: float):
        """
        Segment-based 水流動畫：
        以 "" 換氣佔位為分界將行切成語意段，每段內均速填色。
        同一段內不論單字時長長短，動畫一律以段總時長均速推進
        （消除「帶」5 秒卡住 / 「全」30ms 跳過等問題）。
        "" 本身作為獨立段（U+3000 寬度），產生短暫換氣停頓感。
        """
        pos = self._position_ms

        # ── 1. 建立 segments ─────────────────────────────────────────
        # 每個 entry: (seg_start_ms, seg_end_ms, wi_from, wi_to_exclusive)
        segments: list[tuple[int, int, int, int]] = []
        i = 0
        while i < len(line):
            if not line[i][0]:
                # "" token → 單字 segment（換氣停頓）
                segments.append((line[i][1], line[i][2], i, i + 1))
                i += 1
            else:
                # 連續真實字 → 合為一語意段
                j = i
                while j < len(line) and line[j][0]:
                    j += 1
                segments.append((line[i][1], line[j - 1][2], i, j))
                i = j

        # ── 2. 逐 segment 計算累積填色寬度 ──────────────────────────
        total = 0.0
        for seg_start, seg_end, wi_from, wi_to in segments:
            seg_w = sum(word_widths[k] for k in range(wi_from, wi_to))
            if pos >= seg_end:
                total += seg_w
            elif pos >= seg_start:
                t = (pos - seg_start) / max(seg_end - seg_start, 1)
                total += seg_w * min(1.0, t)
                break
            else:
                break

        return min(total, max_fill)


# ══════════════════════════════════════════════════════════════════════════════
# Piano Roll Widget
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class NoteBlock:
    start_ms: int
    end_ms: int
    midi: float


NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


class PianoRollWidget(QWidget):
    """JOYSOUND 風格的捲動式鋼琴卷簾，包含參考音高方塊與使用者的音高音準線。"""

    VISIBLE_SEC = 8
    NOW_RATIO = 0.75
    MIDI_LOW = 45
    MIDI_HIGH = 81
    FRAME_MS = 50
    NOTE_MERGE_TOL = 1.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("piano_roll")
        self.setFixedHeight(150)

        self._reference: list[list] = []
        self._note_blocks: list[NoteBlock] = []
        self._position_ms: int = 0
        self._user_midi: float = 0.0
        self._user_history: deque = deque(maxlen=400)
        self._active: bool = False

        self._score_hits: int = 0
        self._score_total: int = 0
        self._technique_markers: list[tuple[int, str]] = []
        self._key_shift = 0.0

        self._bg = QColor(10, 10, 22, 200)
        self._grid = QColor(255, 255, 255, 18)
        self._now_line = QColor(255, 51, 102, 200)
        self._label_color = QColor(255, 255, 255, 55)

    # ── 公開 API ──

    def set_key_shift(self, shift: float):
        self._key_shift = shift

    def set_reference_pitch(self, pitches: list[list]):
        self._reference = pitches
        self._note_blocks = self._merge_into_blocks(pitches)
        self._score_hits = 0
        self._score_total = 0
        self.update()

    def update_position(self, position_ms: int):
        self._position_ms = position_ms
        self.update()

    def update_pitch(self, frequency: float, note_name: str):
        if frequency > 0:
            midi = 69 + 12 * math.log2(frequency / 440.0)
            self._user_midi = midi
            # 考慮移調補償後的音高
            comp_midi = midi - self._key_shift
            ref = self._ref_at(self._position_ms)
            acc = abs(comp_midi - ref) if ref > 0 else -1.0
            self._user_history.append((self._position_ms, comp_midi, acc))
            if ref > 0:
                self._score_total += 1
                if acc <= 2.0:
                    self._score_hits += 1
        else:
            self._user_midi = 0.0
        self.update()

    def set_active(self, active: bool):
        self._active = active
        if not active:
            self._user_midi = 0.0
            self._user_history.clear()
        self.update()

    def clear(self):
        self._reference = []
        self._note_blocks = []
        self._user_history.clear()
        self._technique_markers = []
        self._score_hits = 0
        self._score_total = 0
        self._position_ms = 0
        self.update()

    def set_technique_markers(self, markers: list[tuple[int, str]]):
        self._technique_markers = markers
        self.update()

    # ── 區塊合併 ──

    def _merge_into_blocks(self, pitches: list[list]) -> list[NoteBlock]:
        if not pitches:
            return []

        blocks: list[NoteBlock] = []

        # 階段 1：過濾與量化
        quantized = []
        for ms, midi in pitches:
            quantized.append((ms, round(midi) if midi > 0 else 0))

        # 階段 2：中位數平滑
        smoothed = []
        half_w = 2  # window_size=5
        for i in range(len(quantized)):
            ms_val = quantized[i][0]
            nearby = [quantized[j][1]
                      for j in range(max(0, i - half_w), min(len(quantized), i + half_w + 1))
                      if quantized[j][1] > 0]
            if len(nearby) >= 2:
                most_common = Counter(nearby).most_common(1)[0][0]
                smoothed.append((ms_val, most_common))
            else:
                smoothed.append((ms_val, 0))

        # 階段 3：將連續相同音高的音符分組成區塊
        cur_start = -1
        cur_midi = 0

        for ms, midi in smoothed:
            if midi == 0:
                if cur_start >= 0:
                    dur = ms - cur_start
                    if dur >= 100:
                        blocks.append(NoteBlock(cur_start, ms, cur_midi))
                    cur_start = -1
            else:
                if cur_start < 0:
                    cur_start, cur_midi = ms, midi
                elif midi != cur_midi:
                    dur = ms - cur_start
                    if dur >= 100:
                        blocks.append(NoteBlock(cur_start, ms, cur_midi))
                    cur_start, cur_midi = ms, midi

        if cur_start >= 0:
            end_ms = smoothed[-1][0] + self.FRAME_MS
            dur = end_ms - cur_start
            if dur >= 100:
                blocks.append(NoteBlock(cur_start, end_ms, cur_midi))

        return blocks

    # ── 輔助方法 ──

    def _ref_at(self, pos_ms: int) -> float:
        idx = pos_ms // self.FRAME_MS
        if 0 <= idx < len(self._reference):
            return self._reference[idx][1]
        return 0.0

    def _time_to_x(self, ts_ms: int) -> float:
        now_x = self.width() * self.NOW_RATIO
        delta = ts_ms - self._position_ms
        px_per_ms = self.width() / (self.VISIBLE_SEC * 1000)
        return now_x + delta * px_per_ms

    def _midi_to_y(self, midi: float) -> float:
        ratio = (midi - self.MIDI_LOW) / (self.MIDI_HIGH - self.MIDI_LOW)
        ratio = max(0.0, min(1.0, ratio))
        margin = 12
        usable = self.height() - margin * 2
        return margin + usable * (1.0 - ratio)

    @staticmethod
    def _accuracy_color(acc: float) -> QColor:
        if acc < 0:
            return QColor("#FF4444")
        if acc <= 0.5:
            return QColor("#FFD700")
        if acc >= 2.0:
            return QColor("#FF4444")
        t = (acc - 0.5) / 1.5
        return QColor(255, int(215 * (1 - t) + 68 * t), int(68 * t))

    # ── 繪製方法 ──

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        painter.setBrush(self._bg)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(0, 0, w, h, 10, 10)

        if not self._active and not self._reference:
            painter.setPen(QColor("#666666"))
            painter.setFont(QFont("Microsoft YaHei", 11))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             get_text("pitch_display"))
            painter.end()
            return

        # 網格線與音符標籤
        grid_pen = QPen(self._grid, 1)
        label_font = QFont("Microsoft YaHei", 8)
        for midi in range(self.MIDI_LOW, self.MIDI_HIGH + 1, 6):
            y = self._midi_to_y(midi)
            painter.setPen(grid_pen)
            painter.drawLine(0, int(y), w, int(y))
            painter.setFont(label_font)
            painter.setPen(self._label_color)
            octave = (midi // 12) - 1
            painter.drawText(4, int(y) - 2, f"{NOTE_NAMES[midi % 12]}{octave}")

        vis_start = self._position_ms - int(self.VISIBLE_SEC * 1000 * self.NOW_RATIO)
        vis_end = self._position_ms + int(self.VISIBLE_SEC * 1000 * (1 - self.NOW_RATIO))

        # 參考完整音高方塊 (金色發光效果)
        block_h = 12
        for blk in self._note_blocks:
            if blk.end_ms < vis_start or blk.start_ms > vis_end:
                continue
            x1 = self._time_to_x(blk.start_ms)
            x2 = self._time_to_x(blk.end_ms)
            y = self._midi_to_y(blk.midi)
            rect = QRectF(x1, y - block_h / 2, x2 - x1, block_h)

            painter.setPen(Qt.PenStyle.NoPen)
            grad = QLinearGradient(0, y - block_h / 2, 0, y + block_h / 2)
            grad.setColorAt(0.0, QColor(255, 230, 100, 220))
            grad.setColorAt(0.5, QColor(255, 215, 0, 255))
            grad.setColorAt(1.0, QColor(200, 150, 0, 220))
            painter.setBrush(grad)
            painter.drawRoundedRect(rect, 4, 4)

            pen = QPen(QColor(255, 255, 200, 180), 1)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect, 4, 4)

        # 使用者音高曲線 (根據準確度改變顏色的發光軌跡)
        visible = [(ts, m, a) for ts, m, a in self._user_history
                   if vis_start <= ts <= vis_end]
        for i in range(len(visible) - 1):
            ts1, m1, a1 = visible[i]
            ts2, m2, a2 = visible[i + 1]
            if ts2 - ts1 > 200:
                continue
            x1, y1 = self._time_to_x(ts1), self._midi_to_y(m1)
            x2, y2 = self._time_to_x(ts2), self._midi_to_y(m2)
            avg_a = (a1 + a2) / 2 if a1 >= 0 and a2 >= 0 else -1.0

            base_color = self._accuracy_color(avg_a)
            painter.setPen(QPen(QColor(base_color.red(), base_color.green(),
                                       base_color.blue(), 60), 8,
                                Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

            painter.setPen(QPen(base_color, 3, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        # 技巧標記 (轉音、抖音)
        marker_font = QFont("Microsoft YaHei", 14)
        painter.setFont(marker_font)
        for ms, kind in self._technique_markers:
            if ms < vis_start or ms > vis_end:
                continue
            x = self._time_to_x(ms)
            if kind == "vibrato":
                painter.setPen(QPen(QColor("#00FFFF"), 2))
                painter.drawText(int(x) - 10, 20, "\u2728")
            elif kind == "kobushi":
                painter.setPen(QPen(QColor("#FF00FF"), 2))
                painter.drawText(int(x) - 10, 20, "\U0001f4ab")

        # 當前時間播放線 (Now line)
        now_x = w * self.NOW_RATIO
        pen = QPen(self._now_line, 2)
        painter.setPen(pen)
        painter.drawLine(int(now_x), 0, int(now_x), h)

        # 分數顯示
        if self._score_total > 0:
            score = int(100 * self._score_hits / self._score_total)
            painter.setPen(QColor("#00E5FF"))
            painter.setFont(QFont("Microsoft YaHei", 16, QFont.Weight.Bold))
            painter.drawText(12, 4, 140, 32,
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                             f"{get_text('score')} {score}")

        painter.end()


# ══════════════════════════════════════════════════════════════════════════════
# Playback Controls Widget
# ══════════════════════════════════════════════════════════════════════════════

class PlaybackControlsWidget(QWidget):
    """水平播放控制列：包含播放/暫停、人聲切換、進度條、時間顯示與音量控制。"""

    def __init__(self, lang: str = "zh-TW", parent=None):
        super().__init__(parent)
        self.setObjectName("playback_controls")
        self._player = None
        self._user_dragging = False
        self._lang = lang

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 5, 10, 5)
        layout.setSpacing(10)

        # 播放/暫停按鈕
        self.play_pause_btn = QPushButton("\u25b6")
        self.play_pause_btn.setObjectName("play_pause_btn")
        self.play_pause_btn.setFixedSize(50, 50)
        self.play_pause_btn.setEnabled(False)
        layout.addWidget(self.play_pause_btn)

        # 人聲/伴奏切換按鈕
        self.vocal_toggle_btn = QPushButton(get_text("vocal_off", lang))
        self.vocal_toggle_btn.setObjectName("vocal_toggle")
        self.vocal_toggle_btn.setFixedSize(70, 44)
        self.vocal_toggle_btn.setEnabled(False)
        layout.addWidget(self.vocal_toggle_btn)

        # 迴音切換按鈕 (預留位置)
        self.echo_btn = QPushButton(get_text("echo", lang))
        self.echo_btn.setObjectName("echo_toggle")
        self.echo_btn.setFixedSize(60, 44)
        layout.addWidget(self.echo_btn)

        # 升降 Key 按鈕 (預留位置)
        self.key_flat_btn = QPushButton("\u266d")
        self.key_flat_btn.setObjectName("key_shift_btn")
        self.key_flat_btn.setFixedSize(44, 44)
        layout.addWidget(self.key_flat_btn)

        self.key_sharp_btn = QPushButton("\u266f")
        self.key_sharp_btn.setObjectName("key_shift_btn")
        self.key_sharp_btn.setFixedSize(44, 44)
        layout.addWidget(self.key_sharp_btn)

        # 時間標籤 + 進度條
        self.current_time_label = QLabel("00:00")
        self.current_time_label.setFixedWidth(45)
        self.current_time_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.current_time_label)

        self.progress_slider = QSlider(Qt.Orientation.Horizontal)
        self.progress_slider.setRange(0, 0)
        self.progress_slider.setEnabled(False)
        layout.addWidget(self.progress_slider, 1)

        self.total_time_label = QLabel("00:00")
        self.total_time_label.setFixedWidth(45)
        self.total_time_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.total_time_label)

        # 音量控制滑桿
        self.music_volume_label = QLabel(get_text("music_vol", lang))
        layout.addWidget(self.music_volume_label)
        self.music_volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.music_volume_slider.setObjectName("music_volume_slider")
        self.music_volume_slider.setRange(0, 100)
        self.music_volume_slider.setValue(70)
        self.music_volume_slider.setFixedWidth(80)
        layout.addWidget(self.music_volume_slider)

        self.vocal_volume_label = QLabel(get_text("guide_vol", lang))
        layout.addWidget(self.vocal_volume_label)
        self.vocal_volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.vocal_volume_slider.setObjectName("vocal_volume_slider")
        self.vocal_volume_slider.setRange(0, 100)
        self.vocal_volume_slider.setValue(0)
        self.vocal_volume_slider.setFixedWidth(80)
        layout.addWidget(self.vocal_volume_slider)

        # 追蹤滑桿拖曳狀態
        self.progress_slider.sliderPressed.connect(self._on_slider_pressed)
        self.progress_slider.sliderReleased.connect(self._on_slider_released)

    def connect_to_player(self, player):
        """將所有訊號與 KTVPlayer 實例進行雙向連接。"""
        self._player = player

        player.position_changed.connect(self._on_position_changed)
        player.duration_changed.connect(self._on_duration_changed)
        player.playback_state_changed.connect(self._on_state_changed)
        player.vocal_mode_changed.connect(self._on_vocal_mode_changed)
        player.vocal_volume_changed.connect(self._on_vocal_volume_changed)
        player.music_volume_changed.connect(self._on_music_volume_changed)

        self.play_pause_btn.clicked.connect(player.toggle_play_pause)
        self.vocal_toggle_btn.clicked.connect(player.toggle_vocal)
        self.music_volume_slider.valueChanged.connect(
            lambda v: player.set_music_volume(v / 100.0)
        )
        self.vocal_volume_slider.valueChanged.connect(
            lambda v: player.set_vocal_volume(v / 100.0)
        )

        self.play_pause_btn.setEnabled(True)
        self.vocal_toggle_btn.setEnabled(True)

    def _on_position_changed(self, position_ms: int):
        if not self._user_dragging:
            self.progress_slider.setValue(position_ms)
        self.current_time_label.setText(format_time(position_ms))

    def _on_duration_changed(self, duration_ms: int):
        self.progress_slider.setRange(0, duration_ms)
        self.progress_slider.setEnabled(duration_ms > 0)
        self.total_time_label.setText(format_time(duration_ms))

    def _on_state_changed(self, state):
        if state == QMediaPlayer.PlaybackState.PlayingState:
            self.play_pause_btn.setText("\u275a\u275a")
        else:
            self.play_pause_btn.setText("\u25b6")

    def _on_vocal_mode_changed(self, is_vocal: bool):
        key = "vocal_on" if is_vocal else "vocal_off"
        self.vocal_toggle_btn.setText(get_text(key, self._lang))

    def _on_slider_pressed(self):
        self._user_dragging = True

    def _on_slider_released(self):
        self._user_dragging = False
        if self._player:
            self._player.set_position(self.progress_slider.value())

    def _on_vocal_volume_changed(self, volume: float):
        self.vocal_volume_slider.blockSignals(True)
        self.vocal_volume_slider.setValue(int(volume * 100))
        self.vocal_volume_slider.blockSignals(False)

    def _on_music_volume_changed(self, volume: float):
        self.music_volume_slider.blockSignals(True)
        self.music_volume_slider.setValue(int(volume * 100))
        self.music_volume_slider.blockSignals(False)

    def update_language(self, lang: str):
        self._lang = lang
        self.vocal_toggle_btn.setText(get_text("vocal_off", lang))
        self.echo_btn.setText(get_text("echo", lang))
        self.music_volume_label.setText(get_text("music_vol", lang))
        self.vocal_volume_label.setText(get_text("guide_vol", lang))
