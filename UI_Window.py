"""
UI_Window: 主視窗邏輯、控制流程與訊號調度
================================================================
本模組為應用程式的主窗體 `KTVMainWindow`，負責介面管理、訊號映射與播放器狀態控制。

核心職責：
1. **視窗管理 (Windowing)**:
   - 使用 `QStackedWidget` 管理首頁、搜尋頁與播放器頁面之間的流暢切換。
2. **訊號調度 (Signal Mapping)**:
   - 連結後端 `KTVPlayer` 與前端視覺組件 (Lyrics, PianoRoll, Controls)。
   - 將 `ScoringEngine` 的評分數據實時轉化為 UI 動態展示。
3. **播放隊伍 (Play Queue)**:
   - 管理待播放歌曲清單，支援「立即播放」與「加入插播」等逻辑。
4. **管線監控 (Pipeline Lifecycle)**:
   - 啟動並管理 `PipelineWorker` 執行緒，將日誌信息動態反饋至 `LogWindow`。

交互特點：
- **全屏切換**: 支援 F11 快截鍵全屏。
- **自動資源清理**: 當歌曲結束或切換頁面時，主動調用 GPU Cleanup，防止顯存積累。
"""
import os
import sys
import json
import re
import time
import datetime
import threading

from PyQt6.QtWidgets import (
    QMainWindow, QVBoxLayout, QHBoxLayout, QWidget,
    QLabel, QStackedWidget, QPushButton,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtMultimedia import QMediaPlayer

from Core_Backend import (
    load_config, save_config, get_text, parse_song_info,
    KTVPlayer, download_video, search_videos, extract_video_info,
)
from Core_GPU_Scheduling import flush_gpu_memory
from Step_1_Download import fetch_lyrics, strip_lrc_timestamps
from Playback_Pitch_Engine import PitchDetector, ScoringEngine
from UI_Widgets import (
    KaraokeLyricsWidget, PianoRollWidget, PlaybackControlsWidget, AlbumArtWidget,
)
from UI_Pages import HomeScreen, SongPanel, ResultsScreen, SettingsDialog
from Core_Pipeline import PipelineWorker
from UI_Dialogs import LyricsVerificationDialog, OutputLogger, LogWindow, SearchWorker, LyricsPreviewWorker


class KTVMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Python KTV - V2.0")
        self.resize(1100, 750)

        self._cfg = load_config()

        self._pipeline_worker = None
        self.scoring_engine = None
        self._position_ms_cache = 0
        self.play_queue = []

        # 建立 Log 視窗並重定向 stdout/stderr
        self.stdout_logger = OutputLogger(sys.stdout)
        self.stderr_logger = OutputLogger(sys.stderr)
        self.log_window = LogWindow(self)
        self.stdout_logger.log_signal.connect(self.log_window.append_log)
        self.stderr_logger.log_signal.connect(self.log_window.append_log)
        sys.stdout = self.stdout_logger
        sys.stderr = self.stderr_logger

        # 核心元件
        self.ktv_player = KTVPlayer(self)
        self.pitch_detector = PitchDetector(device_id=self._cfg.get("mic_device_id"), parent=self)

        # 構建 UI 根視窗
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.page_stack = QStackedWidget()
        main_layout.addWidget(self.page_stack, 1)

        # ── Page 0: Home Screen ──
        self.home_page = HomeScreen()
        self.home_page.search_requested.connect(lambda: self.page_stack.setCurrentIndex(1))
        self.home_page.settings_requested.connect(self._open_settings)
        self.page_stack.addWidget(self.home_page)

        # ── Page 1: Search / Song Selection ──
        search_container = QWidget()
        search_layout = QVBoxLayout(search_container)
        search_layout.setContentsMargins(20, 20, 20, 20)
        
        top_bar_search = QHBoxLayout()
        self.btn_home_return = QPushButton(get_text("back_home", self._cfg.get("language", "en")))
        self.btn_home_return.setObjectName("btn_home_return")
        self.btn_home_return.clicked.connect(lambda: self.page_stack.setCurrentIndex(0))
        top_bar_search.addWidget(self.btn_home_return)
        top_bar_search.addStretch()
        search_layout.addLayout(top_bar_search)

        self.song_panel = SongPanel()
        search_layout.addWidget(self.song_panel, 1)

        self.page_stack.addWidget(search_container)

        # ── Page 2: Player Screen ──
        player_container = QWidget()
        player_layout = QVBoxLayout(player_container)
        player_layout.setContentsMargins(10, 10, 10, 10)
        player_layout.setSpacing(6)

        top_bar_player = QHBoxLayout()
        self.btn_exit_player = QPushButton(get_text("end_song", self._cfg.get("language", "en")))
        self.btn_exit_player.setObjectName("btn_exit_player")
        self.btn_exit_player.clicked.connect(self._exit_player)
        top_bar_player.addWidget(self.btn_exit_player)
        top_bar_player.addStretch()
        player_layout.addLayout(top_bar_player)

        self.visual_stack = QStackedWidget()
        self.visual_stack.setMinimumHeight(350)

        video_widget = self.ktv_player.video_widget()
        video_widget.setStyleSheet("background-color: #000000; border-radius: 12px;")
        
        self.album_art_bg = AlbumArtWidget()

        self.visual_stack.addWidget(video_widget)
        self.visual_stack.addWidget(self.album_art_bg)

        player_layout.addWidget(self.visual_stack, 4)

        self.lyrics_widget = KaraokeLyricsWidget()
        player_layout.addWidget(self.lyrics_widget, 2)

        self.pitch_scroll = PianoRollWidget()
        player_layout.addWidget(self.pitch_scroll)

        # 播放控制列
        self.playback_controls = PlaybackControlsWidget(lang=self._cfg.get("language", "en"))
        self.playback_controls.connect_to_player(self.ktv_player)
        player_layout.addWidget(self.playback_controls)

        self.page_stack.addWidget(player_container)

        # 全域狀態列
        self.status_label = QLabel(get_text("status_welcome", self._cfg.get("language", "en")))
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet("color: #8888AA; font-size: 13px; background-color: #0A0A0F; padding: 4px;")
        main_layout.addWidget(self.status_label)

        # 訊號連接
        self.song_panel.song_selected.connect(self._on_search_requested)
        self.song_panel.video_selected.connect(self._on_video_selected)
        self.home_page.local_song_action.connect(self._on_local_song_action)
        self.ktv_player.position_changed.connect(self.lyrics_widget.update_position)
        self.ktv_player.position_changed.connect(self.pitch_scroll.update_position)
        self.ktv_player.playback_state_changed.connect(self._on_playback_state)
        self.ktv_player.error_occurred.connect(
            lambda msg: self.status_label.setText(f"Error: {msg}")
        )
        self.pitch_detector.pitch_detected.connect(self.pitch_scroll.update_pitch)
        self.pitch_detector.pitch_detected.connect(self._on_pitch_for_scoring)
        self.ktv_player.position_changed.connect(self._on_position_for_scoring)
        self.pitch_detector.error_occurred.connect(
            lambda msg: print(f"Pitch detector: {msg}")
        )

        self._load_stylesheet()
        self._apply_language(self._cfg.get("language", "en"))
        self.home_page.scan_local_songs()

    def _apply_language(self, lang: str):
        self._lang = lang
        self._cfg["language"] = lang
        
        # main.py 頂部列
        self.btn_home_return.setText(get_text("back_home", lang))
        self.btn_exit_player.setText(get_text("end_song", lang))
        
        # 安全地處理狀態更新
        if not hasattr(self, 'ktv_player') or not self.ktv_player.is_playing():
            self.status_label.setText(get_text("status_welcome", lang))
        else:
            self.status_label.setText(get_text("status_playing", lang))
            
        # 面板
        if hasattr(self, 'home_page'):
            self.home_page.update_language(lang)
            
        if hasattr(self, 'song_panel'):
            self.song_panel.update_language(lang)

        # 播放控制列
        if hasattr(self, 'playback_controls'):
            self.playback_controls.update_language(lang)

    def _load_stylesheet(self):
        # 修正點：原本在 ui/style.qss，現在改為同層的 style.qss
        if os.path.exists("style.qss"):
            with open("style.qss", "r", encoding="utf-8") as f:
                self.setStyleSheet(f.read())
        else:
            print("Warning: style.qss not found in the same directory.")

    # ── YouTube search flow ─────────────────────────────────────

    def _on_search_requested(self, query: str):
        """處理 YouTube 搜尋流程：搜尋 -> 使用者選擇 -> 下載 -> 分離音軌 -> 播放。"""
        self._stop_all()
        self.status_label.setText(f"Searching: {query}...")
        self.song_panel.setEnabled(False)

        if hasattr(self, '_search_worker') and self._search_worker.isRunning():
            self._search_worker.terminate()
            self._search_worker.wait()

        self._search_worker = SearchWorker(query)
        self._search_worker.status_update.connect(self.status_label.setText)
        self._search_worker.search_complete.connect(self._on_search_complete)
        self._search_worker.search_error.connect(self._on_search_error)
        self._search_worker.start()

    def _on_search_complete(self, results, query):
        """將搜尋結果填入 SongPanel 的內建表格中。"""
        self.song_panel.setEnabled(True)
        self.song_panel.show_search_results(results, query)
        self.status_label.setText(f"Found {len(results)} results.")

    def _on_video_selected(self, query, url, lyrics_query):
        """使用者選擇影片後，先抓歌詞供預覽確認。"""
        self.status_label.setText("Fetching lyrics preview...")
        self.song_panel.setEnabled(False)

        # 啟動預覽 Worker
        self._preview_worker = LyricsPreviewWorker(query, "", lyrics_query)
        self._preview_worker.finished.connect(lambda lrc, conf, raw: self._show_preview_and_confirm(query, url, lyrics_query, lrc, raw))
        self._preview_worker.error.connect(lambda err: self._show_preview_and_confirm(query, url, lyrics_query, "", ""))
        self._preview_worker.start()

    def _show_preview_and_confirm(self, title, url, lyrics_query, lrc, raw_lrc=""):
        self.song_panel.setEnabled(True)

        # 顯示預覽對話框 (重複使用原本的 LyricsVerificationDialog，但現在是在 Pipeline 之前)
        dlg = LyricsVerificationDialog(title, "Preview before download", lrc,
                                       raw_lrc=raw_lrc, parent=self)
        
        if dlg.exec():
            verified_lrc = dlg.get_lyrics()
            # 使用者按下確定，才開始 Pipeline
            self._start_pipeline(title, "", url, lyrics_query, verified_lrc)
        else:
            self.status_label.setText("Download cancelled.")

    def _on_search_error(self, error_msg):
        self.song_panel.setEnabled(True)
        self.song_panel.show_search_error(error_msg)
        self.status_label.setText(f"Search Error: {error_msg}")

    def _start_pipeline(self, title, artist, url="", lyrics_query="", pre_verified_lyrics=None):
        # 顯示 Log 視窗並清空上一首的紀錄
        self.log_window.text_edit.append(f"<b>--- Starting Pipeline for: {title} ---</b>")
        self.log_window.show()
        
        self._pipeline_worker = PipelineWorker(title, artist, url, lyrics_query)
        
        if pre_verified_lyrics:
            self._pipeline_worker.provide_lyrics(pre_verified_lyrics)
        
        # 讓 status_update 同時更新狀態列與 Log 視窗
        self._pipeline_worker.status_update.connect(self.status_label.setText)
        self._pipeline_worker.status_update.connect(self.song_panel.set_download_status)
        self._pipeline_worker.status_update.connect(
            lambda msg: self.log_window.text_edit.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        )
        
        self._pipeline_worker.pipeline_complete.connect(self._on_pipeline_complete)
        self._pipeline_worker.pipeline_error.connect(self._on_pipeline_error)
        self._pipeline_worker.pipeline_error.connect(
            lambda msg: self.log_window.text_edit.append(f"<font color='red'><b>[Error]</b> {msg}</font>")
        )
        self._pipeline_worker.lyric_verification_needed.connect(
            self._on_lyric_verification_needed
        )
        self._pipeline_worker.start()

    def _on_pipeline_complete(self, video_path: str, cover_path: str, vocals_path: str,
                               instrumental_path: str, lrc_text: str,
                               alignment_data, pitches):
        self.song_panel.setEnabled(True)
        self.song_panel.set_download_status("")
        self.home_page.scan_local_songs()

        # ★ 解包 v2 對齊格式 (dict) 或向下相容舊格式 (list)
        if isinstance(alignment_data, dict):
            word_lines = alignment_data.get("word_lines")
            interlude_regions = alignment_data.get("interlude_regions", [])
        else:
            word_lines = alignment_data
            interlude_regions = []

        title = os.path.basename(os.path.dirname(vocals_path)).strip("\\/ ")
        song_data = {
            "title": title,
            "video_path": video_path,
            "cover_path": cover_path,
            "vocals_path": vocals_path,
            "instrumental_path": instrumental_path,
            "lrc_text": lrc_text,
            "word_lines": word_lines,
            "interlude_regions": interlude_regions,
            "pitches": pitches,
        }
        self.play_queue.append(song_data)

        if not self.ktv_player.is_playing():
            self._play_next()
        else:
            self.status_label.setText(f"{get_text('queued', self._lang)}: {title}")

    def _on_pipeline_error(self, error_msg: str):
        self.song_panel.setEnabled(True)
        self.status_label.setText(f"Error: {error_msg}")

    def _on_lyric_verification_needed(self, title: str, artist: str, auto_lyrics: str):
        """下載前顯示對話框，讓使用者確認或手動貼上歌詞。"""
        dlg = LyricsVerificationDialog(title, artist, auto_lyrics, parent=self)
        if dlg.exec():
            lyrics = dlg.get_lyrics()
        else:
            lyrics = auto_lyrics  # 使用者取消時仍使用自動歌詞

        if self._pipeline_worker:
            self._pipeline_worker.provide_lyrics(lyrics)

    # ── Queue & Playback Flow ───────────────────────────────────

    def _on_local_song_action(self, video_path: str, cover_path: str, vocals_path: str,
                              instrumental_path: str, title: str, action: str):
        """本地歌曲動作：載入已快取的預處理資料或執行管線。"""
        from Core_Backend import get_cache_path, parse_song_info
        
        # 嘗試載入已快取的資料
        word_lines = None
        interlude_regions = []
        pitches = None
        cache_dir = self._cfg.get("cache_dir", "cache")

        # ★ 讀取對齊快取 (v2 優先，向下相容 v1)
        import json
        words_cache_v2 = get_cache_path(vocals_path, "_aligned_v2.json", cache_dir)
        words_cache_v1 = get_cache_path(vocals_path, "_stable_aligned.json", cache_dir)

        if os.path.exists(words_cache_v2):
            try:
                with open(words_cache_v2, 'r', encoding='utf-8') as f:
                    alignment_data = json.load(f)
                    if isinstance(alignment_data, dict):
                        word_lines = alignment_data.get("word_lines")
                        interlude_regions = alignment_data.get("interlude_regions", [])
                    else:
                        word_lines = alignment_data
            except Exception: pass
        elif os.path.exists(words_cache_v1):
            try:
                with open(words_cache_v1, 'r', encoding='utf-8') as f:
                    word_lines = json.load(f)
            except Exception: pass

        # 讀取音高快取
        pitch_cache = get_cache_path(vocals_path, "_pitch.json", cache_dir)
        if os.path.exists(pitch_cache):
            try:
                with open(pitch_cache, 'r', encoding='utf-8') as f:
                    pitches = json.load(f)
            except Exception: pass

        # 如果關鍵資料缺失，則對該本地歌曲重新跑一次 Pipeline (Step 3-5)
        if not word_lines or not pitches:
            self.status_label.setText(f"Incomplete data, reprocessing: {title}...")
            song_title, song_artist = parse_song_info(title)
            self._start_pipeline(song_title, song_artist, url="", lyrics_query=title)
            return

        # 獲取歌詞 (文字部分)
        song_title, song_artist = parse_song_info(title)
        lrc_text = fetch_lyrics(song_title, song_artist) or ""

        song_data = {
            "title": title,
            "video_path": video_path,
            "cover_path": cover_path,
            "vocals_path": vocals_path,
            "instrumental_path": instrumental_path,
            "lrc_text": lrc_text,
            "word_lines": word_lines,
            "interlude_regions": interlude_regions,
            "pitches": pitches,
        }

        if action == "now":
            self.play_queue.insert(0, song_data)
            self._play_next()
        else:
            self.play_queue.append(song_data)
            self.status_label.setText(f"{get_text('queued', self._lang)}: {title}")

    def _play_next(self):
        if not hasattr(self, 'play_queue') or not self.play_queue:
            self.status_label.setText(get_text("status_stopped", self._lang))
            self.page_stack.setCurrentIndex(0)
            return

        song_data = self.play_queue.pop(0)
        title = song_data["title"]
        self.last_played_song = title
        self.status_label.setText(f"Loading: {title}...")

        self._start_playback(song_data)

    # ── Shared playback start (播放即讀取，零運算) ──────────────

    def _start_playback(self, song_data: dict):
        self.song_panel.setEnabled(True)

        video_path = song_data["video_path"]
        vocals_path = song_data["vocals_path"]
        instrumental_path = song_data["instrumental_path"]
        lrc_text = song_data.get("lrc_text", "")
        word_lines = song_data.get("word_lines")
        pitches = song_data.get("pitches")

        self.ktv_player.load(
            video_path if video_path else None,
            vocals_path,
            instrumental_path
        )

        # 設定封面圖至 AlbumArtWidget
        cover_path = song_data.get("cover_path", "")
        self.album_art_bg.set_cover(cover_path)

        if video_path and os.path.exists(video_path):
            self.visual_stack.setCurrentIndex(0)
        else:
            self.visual_stack.setCurrentIndex(1)

        # 優先使用預處理好的逐字對齊
        if word_lines:
            self.lyrics_widget.set_word_lyrics(word_lines)
            # ★ 傳遞間奏區間供 Hard Gating 使用
            interlude_regions = song_data.get("interlude_regions", [])
            self.lyrics_widget.set_interlude_regions(interlude_regions)
            self.status_label.setText(get_text("karaoke_activated", self._lang))
        elif lrc_text:
            plain = strip_lrc_timestamps(lrc_text)
            lines = [l.strip() for l in plain.splitlines() if l.strip()]
            lyrics = [(i * 3000, l) for i, l in enumerate(lines)]
            self.lyrics_widget.set_lyrics(lyrics)
            self.lyrics_widget.set_interlude_regions([])
        else:
            self.lyrics_widget.clear()
            self.lyrics_widget.set_interlude_regions([])

        # 載入預處理好的音高資料
        if pitches:
            self.pitch_scroll.set_reference_pitch(pitches)

        self.scoring_engine = ScoringEngine()
        if pitches and self.scoring_engine:
            # 傳送逐字對齊資料以啟動 Trigger 規則
            self.scoring_engine.set_reference(pitches, word_lines)

        self.ktv_player.play()
        self.pitch_detector.start()
        self.pitch_scroll.set_active(True)
        if not word_lines:
            self.status_label.setText(get_text("status_playing", self._lang))

        self.page_stack.setCurrentIndex(2)

    # ── Scoring callbacks ───────────────────────────────────────

    def _on_pitch_for_scoring(self, frequency: float, note_name: str):
        if self.scoring_engine and frequency > 0:
            self.scoring_engine.feed_user_pitch(self._position_ms_cache, frequency)
            
            # 若偵測到移調，同步更新到 UI 顯示 (PianoRoll)
            if self.scoring_engine._has_detected_key_shift:
                self.pitch_scroll.set_key_shift(self.scoring_engine._key_shift)

    def _on_position_for_scoring(self, position_ms: int):
        self._position_ms_cache = position_ms

    def _on_playback_state(self, state):
        if state == QMediaPlayer.PlaybackState.StoppedState:
            if self.scoring_engine:
                result = self.scoring_engine.finalize()
                self.scoring_engine = None
                if result.overall_score > 0:
                    self._show_results(result)

            if hasattr(self, 'play_queue') and self.play_queue:
                from PyQt6.QtCore import QTimer
                QTimer.singleShot(2000, self._play_next)
            else:
                self.status_label.setText(get_text("status_stopped", self._lang))
                self.page_stack.setCurrentIndex(0)
                # Aggressive VRAM cleanup when queue empty (no more songs to play)
                from Core_GPU_Scheduling import flush_gpu_memory
                flush_gpu_memory(aggressive=True)

        elif state == QMediaPlayer.PlaybackState.PlayingState:
            self.status_label.setText(get_text("status_playing", self._lang))


    def _show_results(self, result):
        dialog = ResultsScreen(result, parent=self)
        dialog.exec()

    # ── Cleanup ─────────────────────────────────────────────────

    def _stop_all(self):
        """停止播放並終止所有背景執行緒。"""
        self.ktv_player.stop()
        self.pitch_detector.stop()
        self.pitch_scroll.set_active(False)
        self.pitch_scroll.clear()
        self.lyrics_widget.clear()
        self.scoring_engine = None

        if self._pipeline_worker and self._pipeline_worker.isRunning():
            self._pipeline_worker.terminate()
            self._pipeline_worker.wait()

        if hasattr(self, '_search_worker') and self._search_worker.isRunning():
            self._search_worker.terminate()
            self._search_worker.wait()

        from Core_GPU_Scheduling import flush_gpu_memory
        flush_gpu_memory()

    def _exit_player(self):
        """當在播放畫面點擊「結束演唱」時呼叫。"""
        score_result = None
        if self.scoring_engine:
            score_result = self.scoring_engine.finalize()
            self.scoring_engine = None

        self._stop_all()

        # Deep GPU cleanup on song end — free all model references + VRAM
        from Core_GPU_Scheduling import deep_cleanup
        deep_cleanup()

        lang = self._cfg.get("language", "en")
        self.status_label.setText(get_text("status_stopped", lang))

        if score_result and score_result.overall_score > 0:
            self._show_results(score_result)

        self.page_stack.setCurrentIndex(0)

    def _open_settings(self):
        dlg = SettingsDialog(self)
        if dlg.exec():
            # 重新載入設定檔
            old_lang = self._cfg.get("language", "en")
            self._cfg = load_config()
            new_dev_id = self._cfg.get("mic_device_id")
            new_lang = self._cfg.get("language", "en")
            
            if old_lang != new_lang:
                self._apply_language(new_lang)
            
            # 若裝置改變則重新啟動音高偵測器
            if self.pitch_detector._device_id != new_dev_id:
                was_running = self.pitch_detector.is_running()
                self.pitch_detector.stop()
                
                # Re-create and wire the new detector (mirror __init__ connections)
                self.pitch_detector = PitchDetector(device_id=new_dev_id, parent=self)
                self.pitch_detector.pitch_detected.connect(self.pitch_scroll.update_pitch)
                self.pitch_detector.pitch_detected.connect(self._on_pitch_for_scoring)
                self.pitch_detector.error_occurred.connect(
                    lambda msg: print(f"Pitch detector: {msg}")
                )
                
                if was_running:
                    self.pitch_detector.start()
                    
            # 為更新後的目錄重新掃描本地歌曲
            if hasattr(self, 'home_page'):
                self.home_page.scan_local_songs(
                    downloads_dir=self._cfg.get("downloads_dir", "downloads"),
                    separated_dir=self._cfg.get("separated_dir", "separated")
                )

    def closeEvent(self, event):
        self._stop_all()
        from Core_GPU_Scheduling import deep_cleanup
        deep_cleanup()
        super().closeEvent(event)

    def keyPressEvent(self, event):
        from PyQt6.QtCore import Qt
        key = event.key()
        
        if key == Qt.Key.Key_F11:
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
        elif key == Qt.Key.Key_F1:
            if hasattr(self, 'playback_controls'):
                self.playback_controls.vocal_toggle_btn.click()
        elif key == Qt.Key.Key_F2:
            if hasattr(self, 'ktv_player') and self.ktv_player.is_playing():
                self.ktv_player.set_position(0)
        elif key == Qt.Key.Key_F3:
            if hasattr(self, 'ktv_player') and self.ktv_player.is_playing():
                self._exit_player()
        elif key == Qt.Key.Key_Up:
            if hasattr(self, 'playback_controls'):
                v = self.playback_controls.music_volume_slider.value()
                self.playback_controls.music_volume_slider.setValue(min(v + 5, 100))
        elif key == Qt.Key.Key_Down:
            if hasattr(self, 'playback_controls'):
                v = self.playback_controls.music_volume_slider.value()
                self.playback_controls.music_volume_slider.setValue(max(v - 5, 0))
        else:
            super().keyPressEvent(event)


