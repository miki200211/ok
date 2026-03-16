"""
UI_Pages: 頁面切換、容器組件與視覺化統計
================================================================
本模組封裝了系統的主要導覽頁面與渲染統計組件，實現了 JOYSOUND JoyPad 風格的互動體驗。

主要功能：
1. **首頁 (HomeScreen)**: 
   - 類平板的操作介面，管理本地曲庫並提供快速導航。
   - 支援自動掃描 `separated/` 目錄下的 AI 音源分離結果。
2. **搜尋面板 (SongPanel)**:
   - 內嵌 YouTube 搜尋結果列表與歌詞覆寫 (Override) 功能。
3. **結果畫面 (ResultsScreen)**:
   - 演唱後的綜合評價視窗，整合動畫分數增長的音準回饋。
4. **雷達圖 (RadarChart)**:
   - 自訂 QPainter 繪圖，呈現音準、節奏、穩定度等五維性能分析。
5. **設定對話框 (SettingsDialog)**:
   - 管理硬體裝置 (Mic/VRAM)、AI 模型版本、介面語言與下載目錄。
   - 包含即時 VRAM 監控與 GPU 數值運算測試。
"""

import math
import os
import json
import shutil

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLineEdit,
    QPushButton, QLabel, QFrame, QSizePolicy,
    QListWidget, QListWidgetItem, QMenu, QMessageBox,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QComboBox, QDialog, QFileDialog, QFormLayout,
    QTextEdit, QProgressBar
)
from PyQt6.QtCore import Qt, QTimer, QRectF, QPointF, pyqtSignal
from PyQt6.QtGui import QPainter, QColor, QFont, QPen, QPolygonF
from PyQt6.QtMultimedia import QMediaDevices

from Core_Backend import load_config, save_config, get_text, clean_title, _is_url
from Playback_Pitch_Engine import ScoreResult
from Core_GPU_Scheduling import (
    get_cuda_device_count, get_cuda_device_name,
    get_vram_info, test_gpu_computation
)


# ══════════════════════════════════════════════════════════════════════════════
# Home Screen Widget (JOYSOUND JoyPad Style)
# ══════════════════════════════════════════════════════════════════════════════

class HomeScreen(QWidget):
    """主首頁，包含導覽按鈕和已下載歌曲列表。"""

    search_requested = pyqtSignal()
    settings_requested = pyqtSignal()
    local_song_action = pyqtSignal(str, str, str, str, str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("home_screen")

        self.current_lang = load_config().get("language", "zh-TW")

        # ── Neon logo header ─────────────────────────────────────────
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        _hdr = QWidget()
        _hdr.setFixedHeight(58)
        _hdr.setStyleSheet(
            "background: rgba(5,5,15,0.96);"
            "border-bottom: 1px solid rgba(0,229,255,0.15);"
        )
        _hdr_lay = QHBoxLayout(_hdr)
        _hdr_lay.setContentsMargins(28, 0, 28, 0)
        _logo = QLabel(
            '<span style="color:#00E5FF;font-family:monospace;'
            'font-size:22px;font-weight:900;letter-spacing:3px;">KTV</span>'
            '<span style="color:#FF3366;font-family:monospace;'
            'font-size:22px;font-weight:900;letter-spacing:3px;"> AI</span>'
            '<span style="color:#44445A;font-size:11px;letter-spacing:4px;">&nbsp;&nbsp;v2.0</span>'
        )
        _logo.setTextFormat(Qt.TextFormat.RichText)
        _hdr_lay.addWidget(_logo)
        _hdr_lay.addStretch()
        outer.addWidget(_hdr)

        _body = QWidget()
        main_layout = QHBoxLayout(_body)
        main_layout.setContentsMargins(40, 40, 40, 40)
        main_layout.setSpacing(20)
        outer.addWidget(_body, 1)

        # 左側：主要搜尋按鈕
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(15)

        self.btn_singer = QPushButton(get_text("btn_singer", self.current_lang))
        self.btn_singer.setObjectName("btn_singer")
        self.btn_singer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.btn_singer.clicked.connect(self.search_requested.emit)
        left_layout.addWidget(self.btn_singer)

        main_layout.addWidget(left_panel, 6)

        # 右側：已下載歌曲 + 設定
        right_panel = QFrame()
        right_panel.setObjectName("home_banner")
        right_panel.setStyleSheet("")
        right_layout = QVBoxLayout(right_panel)

        settings_row = QHBoxLayout()
        settings_row.addStretch()

        self.btn_settings = QPushButton(get_text("settings", self.current_lang))
        self.btn_settings.setObjectName("btn_settings")
        self.btn_settings.clicked.connect(self.settings_requested.emit)
        settings_row.addWidget(self.btn_settings)
        right_layout.addLayout(settings_row)

        self.dl_header = QLabel(get_text("tab_downloaded", self.current_lang))
        self.dl_header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.dl_header.setStyleSheet("color: #00E5FF; font-size: 18px; font-weight: bold; padding: 8px;")
        right_layout.addWidget(self.dl_header)

        self.song_list = QListWidget()
        # 樣式由 style.qss 統一管理
        self.song_list.itemClicked.connect(self._on_item_clicked)
        self.song_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.song_list.customContextMenuRequested.connect(self._show_context_menu)
        right_layout.addWidget(self.song_list, 1)

        main_layout.addWidget(right_panel, 4)

    # ── 已下載歌曲 ──

    def _on_item_clicked(self, item):
        data = item.data(Qt.ItemDataRole.UserRole)
        if data:
            video, cover, vocals, instrumental, title = data
            self.local_song_action.emit(video, cover, vocals, instrumental, title, "now")

    def _show_context_menu(self, position):
        item = self.song_list.itemAt(position)
        if not item:
            return

        menu = QMenu()
        lang = self.current_lang

        play_now_action = menu.addAction(get_text("play_now", lang))
        play_next_action = menu.addAction(get_text("play_next", lang))
        add_queue_action = menu.addAction(get_text("add_queue", lang))
        menu.addSeparator()
        delete_action = menu.addAction(get_text("delete", lang))

        action = menu.exec(self.song_list.mapToGlobal(position))

        data = item.data(Qt.ItemDataRole.UserRole)
        if not data:
            return
        video, cover, vocals, instrumental, song_name = data

        if action == play_now_action:
            self.local_song_action.emit(video, cover, vocals, instrumental, song_name, "now")
        elif action == play_next_action:
            self.local_song_action.emit(video, cover, vocals, instrumental, song_name, "next")
        elif action == add_queue_action:
            self.local_song_action.emit(video, cover, vocals, instrumental, song_name, "queue")
        elif action == delete_action:
            lang = self.current_lang
            reply = QMessageBox.question(
                self, get_text("delete_confirm_title", lang),
                get_text("delete_confirm_msg", lang).format(name=song_name),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._delete_song(song_name, video, cover)

    def _delete_song(self, song_name, video_path, cover_path):
        # 1. 移除所有模型的音軌分離資料夾
        for model_name in [
            "model_bs_roformer_ep_317_sdr_12.9755",
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            "model_bs_roformer_ep_368_sdr_12.9628",
            "model_bs_roformer_ep_368_sdr_12.9628.ckpt",
            "model_mel_band_roformer_ep_3005_sdr_11.4360",
            "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
            "UVR-MDX-NET-Voc_FT",
            "htdemucs", "htdemucs_ft",  # 舊版相容
        ]:
            sep_dir = os.path.join("separated", model_name, song_name)
            if os.path.exists(sep_dir):
                shutil.rmtree(sep_dir, ignore_errors=True)

        # 2. 移除快取項目
        cache_dir = "cache"
        for fname in [f"{song_name}_aligned_v2.json", f"{song_name}_stable_aligned.json",
                      f"{song_name}_pitch.json"]:
            cache_file = os.path.join(cache_dir, fname)
            if os.path.exists(cache_file):
                try:
                    os.remove(cache_file)
                except Exception:
                    pass

        # 3. 移除下載的影片
        for ext in [".mp4", ".mkv", ".webm", ".avi"]:
            candidate = os.path.join("downloads", song_name + ext)
            if os.path.exists(candidate):
                try:
                    os.remove(candidate)
                except Exception:
                    pass
        if video_path and os.path.exists(video_path):
            try:
                os.remove(video_path)
            except Exception:
                pass

        # 4. 移除提取的音訊
        for ext in [".mp3", ".m4a", ".wav", ".ogg"]:
            candidate = os.path.join("downloads", song_name + ext)
            if os.path.exists(candidate):
                try:
                    os.remove(candidate)
                except Exception:
                    pass

        # 5. 移除封面 / 縮圖
        for ext in ['.jpg', '.webp', '.png', '.jpeg']:
            thumb_path = os.path.join("downloads", song_name + ext)
            if os.path.exists(thumb_path):
                try:
                    os.remove(thumb_path)
                except Exception:
                    pass
        if cover_path and os.path.exists(cover_path):
            try:
                os.remove(cover_path)
            except Exception:
                pass

        self.scan_local_songs()

    def scan_local_songs(self, downloads_dir="downloads", separated_dir="separated"):
        """掃描 separated/ 尋找已有 人聲 + 伴奏 的歌曲。"""
        self.song_list.clear()

        for model_name in [
            "model_bs_roformer_ep_317_sdr_12.9755",
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            "model_bs_roformer_ep_368_sdr_12.9628",
            "model_bs_roformer_ep_368_sdr_12.9628.ckpt",
            "model_mel_band_roformer_ep_3005_sdr_11.4360",
            "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
            "UVR-MDX-NET-Voc_FT",
            "htdemucs", "htdemucs_ft",  # 舊版相容
        ]:
            htdemucs_dir = os.path.join(separated_dir, model_name)
            if not os.path.isdir(htdemucs_dir):
                continue

            for song_name in sorted(os.listdir(htdemucs_dir)):
                song_dir = os.path.join(htdemucs_dir, song_name)
                if not os.path.isdir(song_dir):
                    continue

                vocals = os.path.join(song_dir, "vocals.wav")
                instrumental = os.path.join(song_dir, "no_vocals.wav")
                if not (os.path.exists(vocals) and os.path.exists(instrumental)):
                    continue

                video = ""
                video_candidate = os.path.join(downloads_dir, song_name + ".mp4")
                if os.path.exists(video_candidate):
                    video = video_candidate

                cover = ""
                for ext in ['.jpg', '.webp', '.png', '.jpeg']:
                    cover_candidate = os.path.join(downloads_dir, song_name + ext)
                    if os.path.exists(cover_candidate):
                        cover = cover_candidate
                        break

                display = clean_title(song_name)

                item = QListWidgetItem(display)
                item.setData(Qt.ItemDataRole.UserRole, (video, cover, vocals, instrumental, song_name))
                self.song_list.addItem(item)

    def update_language(self, lang: str):
        self.current_lang = lang
        self.btn_singer.setText(get_text("btn_singer", lang))
        self.btn_settings.setText(get_text("settings", lang))
        self.dl_header.setText(get_text("tab_downloaded", lang))


# ══════════════════════════════════════════════════════════════════════════════
# Song Panel (YouTube search with inline results)
# ══════════════════════════════════════════════════════════════════════════════

class SongPanel(QWidget):
    """包含內嵌搜尋結果的 YouTube 搜尋面板。"""

    song_selected = pyqtSignal(str)
    video_selected = pyqtSignal(str, str, str)

    def __init__(self, parent=None):
        super().__init__(parent)

        lang = load_config().get("language", "zh-TW")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # 搜尋列
        search_row = QHBoxLayout()
        search_row.setSpacing(10)

        self.search_input = QLineEdit()
        self.search_input.setObjectName("search_input")
        search_row.addWidget(self.search_input, 1)

        self.search_btn = QPushButton()
        self.search_btn.setObjectName("search_btn")
        self.search_btn.setMinimumWidth(90)
        self.search_btn.setMinimumHeight(42)
        search_row.addWidget(self.search_btn)
        layout.addLayout(search_row)

        # 內嵌結果表格
        self.results_table = QTableWidget(0, 3)
        self.results_table.setObjectName("results_table")
        self.results_table.setHorizontalHeaderLabels([
            get_text("col_title", lang),
            get_text("col_uploader", lang),
            get_text("col_duration", lang),
        ])
        self.results_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.results_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.results_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.results_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.results_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.results_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.results_table.verticalHeader().setStyleSheet(
            "QHeaderView { background-color: #111122; }"
            "QHeaderView::section {"
            "  background-color: #111122;"
            "  color: #8888AA;"
            "  padding: 6px 8px;"
            "  border: none;"
            "  border-bottom: 1px solid #1A1A30;"
            "  font-weight: 600;"
            "  font-size: 12px;"
            "}"
        )
        self.results_table.setVisible(False)
        self.results_table.itemDoubleClicked.connect(self._on_result_selected)
        layout.addWidget(self.results_table, 1)

        # 歌詞覆寫選項列
        lyrics_row = QHBoxLayout()
        self.lyrics_override_label = QLabel()
        self.lyrics_override_input = QLineEdit()
        self.lyrics_override_input.setObjectName("search_input")
        lyrics_row.addWidget(self.lyrics_override_label)
        lyrics_row.addWidget(self.lyrics_override_input, 1)
        self.lyrics_override_label.setVisible(False)
        self.lyrics_override_input.setVisible(False)
        layout.addLayout(lyrics_row)

        # 狀態標籤
        self.yt_status_label = QLabel("")
        self.yt_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.yt_status_label.setStyleSheet("color: #a0a0a0; font-size: 13px; padding: 6px;")
        layout.addWidget(self.yt_status_label)

        self._current_query = ""

        self.search_btn.clicked.connect(self._on_search)
        self.search_input.returnPressed.connect(self._on_search)

        self.update_language(lang)

    def update_language(self, lang: str):
        self.search_input.setPlaceholderText(get_text("search_ph", lang))
        self.search_btn.setText(get_text("search_btn", lang))
        self.lyrics_override_label.setText(get_text("lyrics_override", lang))

    def _on_search(self):
        query = self.search_input.text().strip()
        if not query:
            return
        self.yt_status_label.setText(get_text("searching", load_config().get("language", "en")))
        self.song_selected.emit(query)

    def show_search_results(self, results, query):
        self._current_query = query
        self.results_table.setRowCount(len(results))
        for row, res in enumerate(results):
            title_item = QTableWidgetItem(res.get('title', ''))
            title_item.setData(Qt.ItemDataRole.UserRole, res.get('url', ''))
            self.results_table.setItem(row, 0, title_item)
            self.results_table.setItem(row, 1, QTableWidgetItem(res.get('uploader', '')))
            dur = res.get('duration')
            dur_str = f"{int(dur)//60}:{int(dur)%60:02d}" if dur else "??"
            self.results_table.setItem(row, 2, QTableWidgetItem(dur_str))

        self.results_table.setVisible(True)
        self.results_table.setEnabled(True)
        # If query is a URL, use the first result's title as lyrics keyword
        if _is_url(query) and results:
            self.lyrics_override_input.setText(results[0].get('title', query))
        else:
            self.lyrics_override_input.setText(query)
        self.lyrics_override_label.setVisible(True)
        self.lyrics_override_input.setVisible(True)
        lang = load_config().get("language", "zh-TW")
        self.yt_status_label.setText(get_text("search_found", lang).format(n=len(results)))

    def show_search_error(self, error_msg):
        self.yt_status_label.setText(f"❌ {error_msg}")

    def set_download_status(self, msg):
        self.yt_status_label.setText(msg)

    def _on_result_selected(self, item=None):
        row = self.results_table.currentRow()
        if row < 0:
            return
        title_item = self.results_table.item(row, 0)
        url = title_item.data(Qt.ItemDataRole.UserRole)
        lyrics_query = self.lyrics_override_input.text().strip() or self._current_query
        self.video_selected.emit(self._current_query, url, lyrics_query)
        self.results_table.setEnabled(False)
        lang = load_config().get("language", "zh-TW")
        self.yt_status_label.setText(get_text("downloading", lang))

    def setEnabled(self, enabled):
        super().setEnabled(enabled)
        self.search_input.setEnabled(enabled)
        self.search_btn.setEnabled(enabled)
        self.results_table.setEnabled(enabled)


# ══════════════════════════════════════════════════════════════════════════════
# Radar Chart Widget
# ══════════════════════════════════════════════════════════════════════════════

class RadarChartWidget(QWidget):
    """使用 QPainter 繪製的五軸雷達圖 (蜘蛛網圖)。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(300, 300)
        self._values: list[tuple[str, float]] = []
        self._animated: list[float] = []

    def set_values(self, values: list[tuple[str, float]]):
        self._values = values
        self._animated = [v for _, v in values]
        self.update()

    def set_animated_values(self, animated: list[float]):
        self._animated = animated
        self.update()

    def paintEvent(self, event):
        if not self._values:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        n = len(self._values)
        cx, cy = self.width() / 2, self.height() / 2
        radius = min(cx, cy) - 40
        angles = [math.radians(-90 + i * 360 / n) for i in range(n)]

        # 同心五邊形
        for level in (0.2, 0.4, 0.6, 0.8, 1.0):
            self._draw_poly(painter, cx, cy, radius * level, angles,
                            QColor(255, 255, 255, 30))

        # 軸線
        painter.setPen(QPen(QColor(255, 255, 255, 50), 1))
        for a in angles:
            painter.drawLine(QPointF(cx, cy),
                             QPointF(cx + radius * math.cos(a),
                                     cy + radius * math.sin(a)))

        # 使用者多邊形
        if self._animated:
            pts = []
            for i, a in enumerate(angles):
                v = max(0.0, min(1.0, self._animated[i] / 100.0))
                pts.append(QPointF(cx + radius * v * math.cos(a),
                                   cy + radius * v * math.sin(a)))
            poly = QPolygonF(pts)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(233, 69, 96, 80))
            painter.drawPolygon(poly)

            painter.setPen(QPen(QColor("#e94560"), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(poly)

            painter.setBrush(QColor("#e94560"))
            painter.setPen(Qt.PenStyle.NoPen)
            for p in pts:
                painter.drawEllipse(p, 4, 4)

        # 標籤 + 數值
        painter.setFont(QFont("Microsoft YaHei", 10, QFont.Weight.Bold))
        for i, a in enumerate(angles):
            name = self._values[i][0]
            val = self._animated[i] if i < len(self._animated) else 0
            lr = radius + 25
            lx = cx + lr * math.cos(a)
            ly = cy + lr * math.sin(a)
            painter.setPen(QColor("#e0e0e0"))
            painter.drawText(QRectF(lx - 35, ly - 15, 70, 30),
                             Qt.AlignmentFlag.AlignCenter,
                             f"{name}\n{int(val)}")

        painter.end()

    @staticmethod
    def _draw_poly(painter, cx, cy, r, angles, color):
        pts = [QPointF(cx + r * math.cos(a), cy + r * math.sin(a)) for a in angles]
        painter.setPen(QPen(color, 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolygon(QPolygonF(pts))


# ══════════════════════════════════════════════════════════════════════════════
# Results Screen
# ══════════════════════════════════════════════════════════════════════════════

class ResultsScreen(QDialog):
    """歌曲結束後顯示的結果對話方塊，包含動畫分數、雷達圖和評價等級。"""

    closed = pyqtSignal()

    def __init__(self, score_result: ScoreResult, parent=None):
        super().__init__(parent)
        self.setObjectName("results_screen")
        self.setWindowTitle("Performance Results")
        self.setFixedSize(600, 500)
        self.setModal(True)

        self._result = score_result
        self._progress = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

        self._build_ui()
        QTimer.singleShot(300, self._timer.start)

    def _build_ui(self):
        # 樣式由 style.qss 統一管理
        self._lang = load_config().get("language", "zh-TW")
        lang = self._lang

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        title = QLabel(get_text("results_title", lang))
        title.setFont(QFont("Microsoft YaHei", 18, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("color: #E8E8FF;")
        layout.addWidget(title)

        mid = QHBoxLayout()
        self._radar = RadarChartWidget()
        mid.addWidget(self._radar)

        col = QVBoxLayout()
        col.setSpacing(8)

        self._score_label = QLabel("0")
        self._score_label.setFont(QFont("Microsoft YaHei", 48, QFont.Weight.Bold))
        self._score_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._score_label.setStyleSheet("color: #FFD700;")
        col.addWidget(self._score_label)

        self._rank_label = QLabel("")
        self._rank_label.setFont(QFont("Microsoft YaHei", 36, QFont.Weight.Bold))
        self._rank_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        col.addWidget(self._rank_label)

        tech = self._result.technique_result
        if tech:
            summary = (
                f"Vibrato: {len(tech.vibrato_events)} detected\n"
                f"Kobushi: {len(tech.kobushi_events)} detected"
            )
            tl = QLabel(summary)
            tl.setFont(QFont("Microsoft YaHei", 11))
            tl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tl.setStyleSheet("color: #8888AA;")
            col.addWidget(tl)

        col.addStretch()
        mid.addLayout(col)
        layout.addLayout(mid)

        btn = QPushButton(get_text("close_btn", lang))
        btn.clicked.connect(self._on_close)
        layout.addWidget(btn, alignment=Qt.AlignmentFlag.AlignCenter)

    def _tick(self):
        self._progress += 1.0 / 90.0
        if self._progress >= 1.0:
            self._progress = 1.0
            self._timer.stop()

        t = 1.0 - (1.0 - self._progress) ** 2  # 緩出效果 (ease-out)

        self._score_label.setText(str(int(self._result.overall_score * t)))

        target = self._result.radar_values(self._lang)
        self._radar.set_values(target)
        self._radar.set_animated_values([v * t for _, v in target])

        if self._progress >= 1.0:
            rank = self._result.rank
            colors = {"S": "#FFD700", "A": "#e94560", "B": "#00BFFF",
                      "C": "#a0a0a0", "D": "#666666"}
            self._rank_label.setText(f"Rank {rank}")
            self._rank_label.setStyleSheet(f"color: {colors.get(rank, '#e0e0e0')};")

    def _on_close(self):
        self.closed.emit()
        self.accept()


# ══════════════════════════════════════════════════════════════════════════════
# Settings Dialog
# ══════════════════════════════════════════════════════════════════════════════

class SettingsDialog(QDialog):
    """用於設定麥克風、音軌分離模型、目錄路徑以及介面語言的對話方塊。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cfg = load_config()
        lang = self._cfg.get("language", "zh-TW")

        self.setWindowTitle(get_text("settings_title", lang))
        self.resize(540, 540)
        self.setModal(True)

        # 樣式由 style.qss 統一管理

        self._devices = []

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(15)

        # 語言
        self.lang_combo = QComboBox()
        self.lang_combo.addItem("\u7e41\u9ad4\u4e2d\u6587", "zh-TW")
        self.lang_combo.addItem("English", "en")
        self.lang_combo.addItem("\u65e5\u672c\u8a9e", "ja")
        for i in range(self.lang_combo.count()):
            if self.lang_combo.itemData(i) == lang:
                self.lang_combo.setCurrentIndex(i)
                break
        form.addRow(get_text("lang", lang), self.lang_combo)

        # 麥克風
        self.mic_combo = QComboBox()
        self._populate_mics()
        form.addRow(get_text("mic_input", lang), self.mic_combo)

        # Output speaker
        self.output_combo = QComboBox()
        self._populate_outputs()
        form.addRow(get_text("output_device", lang), self.output_combo)

        # 下載目錄
        dir_layout = QHBoxLayout()
        self.dir_input = QLineEdit(self._cfg.get("downloads_dir", "downloads"))
        browse_btn = QPushButton(get_text("btn_browse", lang))
        browse_btn.setObjectName("btn_browse")
        browse_btn.clicked.connect(self._browse_dir)
        dir_layout.addWidget(self.dir_input)
        dir_layout.addWidget(browse_btn)
        form.addRow(get_text("dl_dir", lang), dir_layout)

        # AI 模型
        _MODELS = [
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            "model_bs_roformer_ep_368_sdr_12.9628.ckpt",
            "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
            "UVR-MDX-NET-Voc_FT.onnx",
        ]
        self.model_combo = QComboBox()
        self.model_combo.addItems(_MODELS)
        model_str = self._cfg.get("separation_model", "")
        if model_str in _MODELS:
            self.model_combo.setCurrentText(model_str)
        else:
            # 自動選 SDR 最高的模型
            import re as _re
            best_idx, best_sdr = 0, -1.0
            for _i, _m in enumerate(_MODELS):
                _match = _re.search(r'sdr_([\d.]+)', _m)
                if _match:
                    _sdr = float(_match.group(1))
                    if _sdr > best_sdr:
                        best_sdr, best_idx = _sdr, _i
            self.model_combo.setCurrentIndex(best_idx)
        form.addRow(get_text("ai_model", lang), self.model_combo)

        # ── GPU 裝置選擇 ──────────────────────────────────────────────────────────
        # 小標題：顯示偵測到的 GPU 名稱
        gpu_info = self._build_gpu_info_text()
        self.gpu_info_label = QLabel(gpu_info)
        self.gpu_info_label.setStyleSheet(
            "color: #00E5FF; font-size: 12px; padding: 2px 0;"
        )
        form.addRow("", self.gpu_info_label)

        # 裝置下拉
        self.gpu_combo = QComboBox()
        self._populate_gpus()

        # 測試按鈕 + 結果標籤 (inline)
        gpu_row = QHBoxLayout()
        gpu_row.setSpacing(8)
        gpu_row.addWidget(self.gpu_combo, 1)
        self.gpu_test_btn = QPushButton(get_text("gpu_test_btn", lang))
        self.gpu_test_btn.setFixedWidth(110)
        self.gpu_test_btn.clicked.connect(self._test_gpu)
        gpu_row.addWidget(self.gpu_test_btn)
        form.addRow(get_text("gpu_device", lang), gpu_row)

        self.gpu_test_result = QLabel("")
        self.gpu_test_result.setStyleSheet("font-size: 12px; padding: 2px 0; color: #8888AA;")
        form.addRow("", self.gpu_test_result)

        # ── VRAM 使用量 ───────────────────────────────────────────────
        self.vram_bar = QProgressBar()
        self.vram_bar.setObjectName("vram_bar")
        self.vram_bar.setRange(0, 100)
        self.vram_bar.setTextVisible(False)
        self.vram_bar.setFixedHeight(8)
        self.vram_label = QLabel("VRAM: Detecting...")
        self.vram_label.setStyleSheet("font-size: 11px; color: #8888AA;")
        # 延遲刷新：對話框顯示後再查詢 nvidia-smi，避免阻塞 UI 開啟
        QTimer.singleShot(150, self._refresh_vram)
        self.vram_limit_label = QLabel("🖥️ VRAM:")
        form.addRow(self.vram_limit_label, self.vram_bar)
        form.addRow("", self.vram_label)

        layout.addLayout(form)
        layout.addStretch()

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        cancel_btn = QPushButton(get_text("btn_cancel", lang))
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton(get_text("btn_save", lang))
        save_btn.clicked.connect(self._save_config)
        btn_layout.addWidget(cancel_btn)
        btn_layout.addWidget(save_btn)
        layout.addLayout(btn_layout)

    def _populate_mics(self):
        try:
            devices = QMediaDevices.audioInputs()
            target_id = self._cfg.get("mic_device_id", "")

            self.mic_combo.addItem("Default OS Microphone", "")
            idx_to_set = 0

            for i, dev in enumerate(devices):
                dev_id = dev.id().toHex().data().decode()
                self.mic_combo.addItem(dev.description(), dev_id)
                if target_id == dev_id:
                    idx_to_set = i + 1

            self.mic_combo.setCurrentIndex(idx_to_set)

        except Exception as e:
            print(f"Failed to query mics: {e}")
            self.mic_combo.addItem("Error querying devices", "")

    def _populate_outputs(self):
        try:
            devices = QMediaDevices.audioOutputs()
            target_id = self._cfg.get("output_device_id", "")

            self.output_combo.addItem("Default OS Speaker", "")
            idx_to_set = 0

            for i, dev in enumerate(devices):
                dev_id = dev.id().toHex().data().decode()
                self.output_combo.addItem(dev.description(), dev_id)
                if target_id == dev_id:
                    idx_to_set = i + 1

            self.output_combo.setCurrentIndex(idx_to_set)

        except Exception as e:
            print(f"Failed to query output devices: {e}")
            self.output_combo.addItem("Error querying devices", "")

    def _populate_gpus(self):
        """填充 GPU 裝置下拉選單。"""
        lang = self._cfg.get("language", "zh-TW")
        self.gpu_combo.addItem(get_text("gpu_auto", lang), "auto")
        self.gpu_combo.addItem(get_text("gpu_cpu", lang), "cpu")
        self.gpu_combo.addItem(get_text("gpu_only", lang), "gpu_only")
        try:
            for i in range(get_cuda_device_count()):
                name = get_cuda_device_name(i)
                self.gpu_combo.addItem(f"CUDA {i}: {name}", f"cuda:{i}")
        except Exception as e:
            print(f"Failed to enumerate CUDA devices: {e}")
        # 選回已儲存值；若無則依優先序自動選：NV CUDA > cpu
        saved = self._cfg.get("gpu_device")
        if saved:
            for i in range(self.gpu_combo.count()):
                if self.gpu_combo.itemData(i) == saved:
                    self.gpu_combo.setCurrentIndex(i)
                    break
        else:
            default_val = "cpu"
            try:
                if get_cuda_device_count() > 0:
                    default_val = "cuda:0"
            except Exception:
                pass
            for i in range(self.gpu_combo.count()):
                if self.gpu_combo.itemData(i) == default_val:
                    self.gpu_combo.setCurrentIndex(i)
                    break

    def _build_gpu_info_text(self) -> str:
        """建構顯示偵測到的 GPU 名稱的資訊文字。"""
        lang = self._cfg.get("language", "zh-TW")
        try:
            count = get_cuda_device_count()
            if count == 0:
                return f"🖥️ {get_text('gpu_info_none', lang)}"
            names = [f"CUDA {i}: {get_cuda_device_name(i)}" for i in range(count)]
            return "🖥️ " + " | ".join(names)
        except Exception:
            return f"🖥️ {get_text('gpu_info_none', lang)}"

    def _refresh_vram(self):
        """查詢 GPU VRAM 使用量並更新進度條。"""
        used_gb, total_gb, source = get_vram_info(0)

        if total_gb == 0:
            self.vram_bar.setValue(0)
            self.vram_label.setText("VRAM: Info unavailable")
            return

        pct = int(min(used_gb / total_gb * 100, 100))
        self.vram_bar.setValue(pct)

        limit = round(total_gb * 0.85, 1)
        self.vram_limit_label.setText(f"🖥️ VRAM ({limit:.1f} GB limit):")

        ratio = min(used_gb / limit, 1.0)
        if ratio < 0.6:
            color = "#00FF88"
        elif ratio < 0.85:
            color = "#FFD700"
        else:
            color = "#FF3366"
        self.vram_bar.setStyleSheet(
            f"QProgressBar::chunk {{ background: {color}; border-radius: 4px; }}"
        )
        tag = f" ({source})"
        self.vram_label.setText(
            f"VRAM: {used_gb:.1f} / {total_gb:.0f} GB  ({pct}%)  —  {limit:.1f} GB limit{tag}"
        )

    def _test_gpu(self):
        """小型 cuda 處理測試，確認 GPU 是否真的可用。"""
        lang = self._cfg.get("language", "en")
        selected = self.gpu_combo.currentData()
        if selected == "cpu":
            self.gpu_test_result.setText("💻 CPU mode — no GPU test needed")
            self.gpu_test_result.setStyleSheet("color: #888; font-size: 12px;")
            return

        try:
            info = test_gpu_computation(selected)
            self.gpu_test_result.setText(f"{get_text('gpu_test_ok', lang)}  {info}")
            self.gpu_test_result.setStyleSheet("color: #00C853; font-size: 12px; font-weight: bold;")
            self._refresh_vram()
        except Exception as e:
            self.gpu_test_result.setText(f"{get_text('gpu_test_fail', lang)}: {e}")
            self.gpu_test_result.setStyleSheet("color: #FF3366; font-size: 12px; font-weight: bold;")

    def _browse_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select Downloads Directory", self.dir_input.text())
        if d:
            self.dir_input.setText(d)

    def _save_config(self):
        self._cfg["mic_device_id"] = self.mic_combo.currentData() or ""
        self._cfg["output_device_id"] = self.output_combo.currentData() or ""
        self._cfg["downloads_dir"] = self.dir_input.text().strip()
        self._cfg["separation_model"] = self.model_combo.currentText()
        self._cfg["language"] = self.lang_combo.currentData()
        self._cfg["gpu_device"] = self.gpu_combo.currentData()

        save_config(self._cfg)
        self.accept()


# ══════════════════════════════════════════════════════════════════════════════
# Lyrics Editor Dialog
# ══════════════════════════════════════════════════════════════════════════════