"""
UI_Dialogs: 對話方塊、背景工作執行緒與日誌視窗
================================================================
主要組件：
1. **背景執行緒 (Workers)**:
   - `SearchWorker`: 異步處理 YouTube 影片搜尋與資訊抓取。
   - `LyricsPreviewWorker`: 在確認下載前獲取歌詞預覽資料。
2. **交互對話框 (Dialogs)**:
   - `LyricsVerificationDialog`: 歌詞確認對話框（單面板，顯示原始下載歌詞供編輯）。
3. **日誌系統 (Logger)**:
   - `OutputLogger`: 將 `stdout`/`stderr` 重定向至 UI 視窗。
   - `LogWindow`: 「駭客風格」的日誌視窗，提供管線運行中每個 Step 的詳細回饋。
"""
import os
import re
import threading

from PyQt6.QtWidgets import (
    QDialog, QTextEdit, QDialogButtonBox, QWidget,
    QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QObject

from Core_Backend import search_videos, extract_video_info, get_text, load_config, _is_url
from Core_GPU_Scheduling import flush_gpu_memory
from Step_1_Download import (
    fetch_lyrics_with_confidence, strip_lrc_timestamps, LyricsFetcher,
)


class OutputLogger(QObject):
    log_signal = pyqtSignal(str)

    def __init__(self, original_stream):
        super().__init__()
        self.original_stream = original_stream

    def write(self, text):
        # 保持寫入 original_stream，確保 CMD 仍能看到重要 Error/Traceback
        try:
            self.original_stream.write(text)
            self.original_stream.flush()
        except Exception: 
            pass
        self.log_signal.emit(text)

    def flush(self):
        try:
            self.original_stream.flush()
        except Exception:
            pass

class LogWindow(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Processing Log")
        self.resize(650, 450)
        layout = QVBoxLayout(self)
        
        self.text_edit = QTextEdit()
        self.text_edit.setReadOnly(True)
        # 駭客黑底綠字風格
        self.text_edit.setStyleSheet("background-color: #1E1E1E; color: #00FF00; font-family: Consolas, monospace; font-size: 12px;")
        layout.addWidget(self.text_edit)
        
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        close_btn = QPushButton("Hide")
        close_btn.clicked.connect(self.hide)
        btn_layout.addWidget(close_btn)
        layout.addLayout(btn_layout)

    def append_log(self, text):
        cursor = self.text_edit.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(text)
        self.text_edit.setTextCursor(cursor)
        self.text_edit.ensureCursorVisible()

    def save_session_log(self, song_name: str) -> None:
        """管線完成後將本次 session 的 stdout/stderr 文字寫到 UI/messages.json。"""
        try:
            from Core_Logger import StepLogger
            logger = StepLogger(song_name, "UI")
            text = self.text_edit.toPlainText()
            lines = [l for l in text.splitlines() if l.strip()]
            logger.save({"messages": lines}, "messages")
        except Exception:
            pass

# ── Background Workers ─────────────────────────────────────────

class SearchWorker(QThread):
    status_update = pyqtSignal(str)
    search_complete = pyqtSignal(list, str)
    search_error = pyqtSignal(str)

    def __init__(self, query):
        super().__init__()
        self.query = query

    def run(self):
        try:
            from Step_1_Download import convert_to_traditional
            if _is_url(self.query):
                self.status_update.emit(f"Fetching video info...")
                info = extract_video_info(self.query)
                if info and info.get('title'):
                    info["title"] = convert_to_traditional(info.get("title", ""))
                    info["uploader"] = convert_to_traditional(info.get("uploader", ""))
                    self.search_complete.emit([info], self.query)
                else:
                    self.search_error.emit("Could not fetch video info from URL.")
            else:
                self.status_update.emit(f"Searching for: {self.query}...")
                results = search_videos(self.query)
                if results:
                    for res in results:
                        res["title"] = convert_to_traditional(res.get("title", ""))
                        res["uploader"] = convert_to_traditional(res.get("uploader", ""))
                    self.search_complete.emit(results, self.query)
                else:
                    self.search_error.emit("No results found.")
        except Exception as e:
            self.search_error.emit(str(e))


class LyricsPreviewWorker(QThread):
    """專門用於在確認下載前抓取歌詞供預覽。"""
    finished = pyqtSignal(str, float, str)  # lyrics, confidence, raw_lrc
    error = pyqtSignal(str)

    def __init__(self, title, artist, query=""):
        super().__init__()
        self.title, self.artist, self.query = title, artist, query

    def run(self):
        try:
            from Step_1_Download import LyricsFetcher
            fetcher = LyricsFetcher()
            lrc, conf, raw = fetcher.run(self.title, self.artist, self.query)
            self.finished.emit(lrc or "", conf, raw or "")
        except Exception as e:
            self.error.emit(str(e))


class LyricsVerificationDialog(QDialog):
    """Lyrics confirmation dialog: single panel showing raw downloaded lyrics for editing."""

    _TS_RE = re.compile(r'\[(\d{2}):(\d{2})\.(\d{2,3})\]')
    _META_RE = re.compile(r'^\[(ti|ar|al|by|offset|re|ve):.*\]$', re.IGNORECASE)

    def __init__(self, title: str, artist: str, auto_lyrics: str,
                 raw_lrc: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Confirm Download & Lyrics")
        self.resize(1000, 680)
        self._auto_lyrics_clean = auto_lyrics  # already timestamps+credits stripped

        _zh = load_config().get("language", "en") in ("zh-TW", "zh-CN", "zh")
        self._zh = _zh

        self.setStyleSheet("""
            QDialog { background: #0D0D1A; color: #CCCCDD; }
            QLabel { color: #AAAACC; font-size: 11px; }
            QLabel#hdr  { color: #00E5FF; font-size: 14px; font-weight: bold; padding: 2px 0 6px 0; }
            QLabel#sub  { color: #666688; font-size: 11px; padding: 0 0 6px 0; }
            QLabel#lbl_raw { color: #AAAACC; font-size: 11px; font-weight: bold;
                             background: #16162A; border-radius: 4px; padding: 4px 8px; }
            QTextEdit { background: #101028; color: #CCCCDD;
                        border: 1px solid #252545; border-radius: 6px;
                        font-family: Consolas, monospace; font-size: 12px; }
            QPushButton { background: #1A1A35; color: #AAAACC;
                          border: 1px solid #2A2A55; border-radius: 5px; padding: 6px 20px; }
            QPushButton:hover { background: #222248; border-color: #00E5FF; color: #00E5FF; }
        """)

        # Labels (language-aware)
        _lbl_raw_auto   = "原始歌詞 (Raw Downloaded)" if _zh else "Raw Downloaded"
        _lbl_raw_edited = "已修改 (Edited)" if _zh else "Edited"
        self._lbl_raw_auto   = _lbl_raw_auto
        self._lbl_raw_edited = _lbl_raw_edited

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 12, 16, 12)
        outer.setSpacing(6)

        # ── Header ──
        hdr = QLabel(f"Song: {title}  —  Preview before download")
        hdr.setObjectName("hdr")
        outer.addWidget(hdr)

        sub = QLabel("自動獲取歌詞 (可直接編輯或貼上 LRC):" if _zh
                     else "Auto-fetched lyrics — edit directly or paste LRC to override:")
        sub.setObjectName("sub")
        outer.addWidget(sub)

        # ── Lyrics panel (editable) ──
        self.lbl_raw = QLabel(_lbl_raw_auto)
        self.lbl_raw.setObjectName("lbl_raw")
        outer.addWidget(self.lbl_raw)
        self.auto_text = QTextEdit()
        self.auto_text.setPlaceholderText("Paste LRC lyrics here...")
        left_display = self._strip_timestamps_only(raw_lrc) if raw_lrc else auto_lyrics
        self._left_original = left_display
        self.auto_text.setPlainText(left_display)
        self.auto_text.textChanged.connect(self._on_left_changed)
        outer.addWidget(self.auto_text, 1)

        # ── Buttons ──
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

    # ── Helpers ──

    def _strip_timestamps_only(self, lrc_text: str) -> str:
        """Strip LRC [mm:ss.ms] timestamps but keep credit/metadata lines for display."""
        result = []
        for line in lrc_text.splitlines():
            s = line.strip()
            if self._META_RE.match(s):
                continue
            cleaned = self._TS_RE.sub('', s).strip()
            if cleaned:
                result.append(cleaned)
        return '\n'.join(result)

    def _on_left_changed(self):
        """Update state label whenever lyrics text changes."""
        text = self.auto_text.toPlainText()
        is_edited = text.strip() != self._left_original.strip()
        self.lbl_raw.setText(self._lbl_raw_edited if is_edited else self._lbl_raw_auto)
        self.lbl_raw.setStyleSheet(
            "color:#FFB347; background:#201508; border-radius:4px; padding:4px 8px;"
            "font-size:11px; font-weight:bold;"
            if is_edited else ""
        )

    def get_lyrics(self) -> str:
        from Step_1_Download import strip_lrc_timestamps
        return strip_lrc_timestamps(self.auto_text.toPlainText().strip())


# ── Main Window ────────────────────────────────────────────────

