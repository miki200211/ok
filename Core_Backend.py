"""後端基礎設施與播放引擎 — 配置管理、yt-dlp 下載、三軌同步播放、i18n。"""
import json
import os
import re
import shutil
import subprocess
import sys

import yt_dlp
from PyQt6.QtCore import QObject, QUrl, pyqtSignal, QTimer
from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput
from PyQt6.QtMultimediaWidgets import QVideoWidget

os.environ["TORCHAUDIO_BACKEND"] = "soundfile"

# 全域變數儲存找到的 JS Runtime 路徑
_JS_RUNTIME_PATH = None

# 確保 yt-dlp 能找到 JavaScript Runtime (用於 YouTube 加密解析)
def _ensure_js_runtime():
    global _JS_RUNTIME_PATH
    import shutil
    
    # 1. 優先尋找 Deno (yt-dlp 最推薦且預設允許)
    deno_exe = shutil.which("deno")
    if not deno_exe:
        # 檢查常見安裝路徑
        deno_home = os.path.expandvars(r"%USERPROFILE%\.deno\bin")
        if os.path.isdir(deno_home):
            potential = os.path.join(deno_home, "deno.exe")
            if os.path.exists(potential):
                deno_exe = potential
                # 將其目錄加入 PATH 供子程序使用
                if deno_home not in os.environ["PATH"]:
                    os.environ["PATH"] = deno_home + os.pathsep + os.environ["PATH"]

    # 2. 次要尋找 Node.js
    node_exe = shutil.which("node")
    if not node_exe:
        node_paths = [
            r"C:\Program Files\nodejs",
            r"C:\Program Files (x86)\nodejs",
            os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\OpenJS.NodeJS_Microsoft.Winget.Source_8wekyb3d8bbwe")
        ]
        for p in node_paths:
            if os.path.isdir(p):
                potential = os.path.join(p, "node.exe")
                if os.path.exists(potential):
                    node_exe = potential
                    if p not in os.environ["PATH"]:
                        os.environ["PATH"] = p + os.pathsep + os.environ["PATH"]
                    break

    # 3. 決定最終路徑
    _JS_RUNTIME_PATH = deno_exe or node_exe
    
    if _JS_RUNTIME_PATH:
        print(f"[System] JS Runtime found: {_JS_RUNTIME_PATH}")
    else:
        print("[System] WARNING: No JavaScript runtime (Deno/Node.js) found. YouTube downloads may be slow.")

_ensure_js_runtime()

from Core_GPU_Scheduling import get_gpu_device, flush_gpu_memory
from dataclasses import dataclass


# ══════════════════════════════════════════════════════════════════════════════
# Song Path Management
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class SongPaths:
    """Encapsulates all per-song file paths for consistent directory management."""
    downloads_dir: str
    separated_dir: str
    model_name: str
    song_name: str
    cache_dir: str = "cache"

    @property
    def video_path(self) -> str:
        return os.path.join(self.downloads_dir, f"{self.song_name}.mp4")

    @property
    def audio_path(self) -> str:
        return os.path.join(self.downloads_dir, f"{self.song_name}.wav")

    @property
    def cover_path(self) -> str:
        """Find cover art (first matching image file)."""
        for ext in ('.jpg', '.webp', '.png', '.jpeg'):
            p = os.path.join(self.downloads_dir, f"{self.song_name}{ext}")
            if os.path.exists(p):
                return p
        return ""

    @property
    def separation_dir(self) -> str:
        return os.path.join(self.separated_dir, self.model_name, self.song_name)

    @property
    def vocals_ktv_path(self) -> str:
        return os.path.join(self.separation_dir, "vocals.wav")

    @property
    def vocals_pure_path(self) -> str:
        return os.path.join(self.separation_dir, "vocals_pure.wav")

    @property
    def instrumental_path(self) -> str:
        return os.path.join(self.separation_dir, "no_vocals.wav")

    def alignment_cache_path(self, version: int = 2) -> str:
        suffix = "_aligned_v2.json" if version == 2 else "_stable_aligned.json"
        return os.path.join(self.cache_dir, f"{self.song_name}{suffix}")

    def pitch_cache_path(self) -> str:
        return os.path.join(self.cache_dir, f"{self.song_name}_pitch.json")

    def has_separated_audio(self) -> bool:
        return all(os.path.exists(p) for p in [
            self.vocals_ktv_path, self.vocals_pure_path, self.instrumental_path
        ])


# ══════════════════════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════════════════════

CONFIG_FILE = "config.json"

DEFAULT_CONFIG = {
    "mic_device_id": None,
    "downloads_dir": "downloads",
    "separated_dir": "separated",
    "cache_dir": "cache",
    "separation_model": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "language": "en",
    "gpu_device": "auto",
    "translations": {
        "en": {
            "btn_singer": "🎤 Search by Singer",
            "btn_title": "🎵 Search by Title",
            "cat_new": "New Releases",
            "cat_ranking": "Ranking",
            "cat_anime": "Anime / Tokusatsu",
            "cat_vocaloid": "Vocaloid",
            "cat_history": "History",
            "cat_history_kana": "Recent",
            "recommended": "🌟 Recommended Playlists",
            "settings": "⚙️ Settings",
            "back_home": "🏠 Back to Home",
            "end_song": "✖ End Song",
            "status_welcome": "Welcome to JOYSOUND AI KTV!",
            "status_playing": "Now Playing!",
            "status_stopped": "Playback stopped.",
            "search_ph": "Search YouTube...",
            "search_btn": "Search",
            # Settings
            "settings_title": "⚙️ JOYSOUND Settings",
            "mic_input": "🎤 Mic Input Device:",
            "output_device": "🔊 Audio Output Device:",
            "dl_dir": "📂 Downloads Directory:",
            "btn_browse": "📁 Browse",
            "ai_model": "🧠 Separation Model:",
            "gpu_device": "🖥️ GPU Device:",
            "gpu_auto": "Auto Detect",
            "gpu_cpu": "CPU (No GPU)",
            "gpu_only": "GPU Only (error if unavailable)",
            "gpu_test_btn": "🧪 Test GPU",
            "gpu_test_ok": "✅ GPU is available!",
            "gpu_test_fail": "❌ GPU not available",
            "gpu_info_none": "No CUDA GPU detected",
            "lang": "🌐 Interface Language:",
            "btn_cancel": "Cancel",
            "btn_save": "Save & Restart Services",
            "play_now": "▶️ Play Now",
            "play_next": "⏫ Play Next",
            "add_queue": "📝 Add to Queue",
            "delete": "🗑️ Delete",
            "redownload": "🔄 Re-download",
            "queued": "✅ Queued",
            # 播放控制
            "vocal_on": "Vocal",
            "vocal_off": "Music",
            "echo": "Echo",
            "music_vol": "🎵",
            "guide_vol": "🎤",
            # 歌詞與顯示
            "waiting_lyrics": "Waiting for lyrics...",
            "pitch_display": "Pitch Display",
            "score": "Score:",
            "tab_downloaded": "🎶 Downloaded Songs",
            "lyrics_override": "🔍 Lyrics search keyword:",
            "downloading": "⏳ Downloading...",
            "karaoke_activated": "🎤 Word-level karaoke activated!",
            "results_title": "Performance Results",
            "close_btn": "Close",
            "delete_confirm_title": "Delete Song",
            "delete_confirm_msg": "Are you sure you want to delete '{name}'?\nThis will remove the downloaded files and cannot be undone.",
            "searching": "Searching...",
            "search_found": "Found {n} results. Double-click to download.",
            "col_title": "Title",
            "col_uploader": "Uploader",
            "col_duration": "Duration",
        }
    }
}

def load_config() -> dict:
    """"從 config.json 載入設定參數，如果遺失或損壞則返回預設值。"""
    if not os.path.exists(CONFIG_FILE):
        return DEFAULT_CONFIG.copy()
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            user_conf = json.load(f)
            # 合併預設值以確保包含所有鍵值
            conf = DEFAULT_CONFIG.copy()
            conf.update(user_conf)
            return conf
    except Exception as e:
        print(f"Error loading {CONFIG_FILE}: {e}")
        return DEFAULT_CONFIG.copy()

def save_config(config: dict):
    """"將設定字典儲存到 config.json。"""
    try:
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving {CONFIG_FILE}: {e}")


def save_compact_json(data, filename):
    """
    極簡化 JSON 儲存：indent=4 但將內層的小陣列或純數字陣列壓縮為單行。
    """
    # 1. 生成標準縮進 JSON
    json_str = json.dumps(data, indent=4, ensure_ascii=False)
    
    # 2. 處理逐字對齊的小陣列 [char, start, end, ...] -> ["誰",14490, 14998,true]
    # 匹配模式：[ 後接換行、縮進，接著是一些不含 [ ] 的內容，最後閉合
    json_str = re.sub(
        r'\[\s+((?:"[^"]*"|[\d.truefalsenull\-]+|\s+|,)+)\s+\]',
        lambda m: "[" + re.sub(r'\s+', '', m.group(1)).replace(',', ', ') + "]",
        json_str
    )

    # 3. 處理深層排版的過度縮進 (word_lines 的子項)
    json_str = re.sub(r'\n\s{20,}', ' ', json_str)

    with open(filename, 'w', encoding='utf-8') as f:
        f.write(json_str)


def get_device() -> str:
    """從 config 讀取 GPU 設定並回傳裝置字串。"""
    cfg = load_config()
    setting = cfg.get("gpu_device", "auto")
    return get_gpu_device(setting)


def get_text(key: str, lang: str = "en") -> str:
    """Fallback order: config.translations -> specified lang -> en (English) -> key itself."""
    conf = load_config()
    translations = conf.get("translations", DEFAULT_CONFIG["translations"])
    return translations.get(lang, translations.get("en", {})).get(key, key)


# ══════════════════════════════════════════════════════════════════════════════
# Utils
# ══════════════════════════════════════════════════════════════════════════════

def get_song_name(vocals_path: str) -> str:
    """從人聲檔案路徑中提取歌曲名稱，例如 separated/htdemucs/{song_name}/vocals.wav。"""
    return os.path.basename(os.path.dirname(vocals_path))


def get_cache_path(vocals_path: str, suffix: str, cache_dir: str = "cache") -> str:
    """
    從人聲檔案路徑產生快取檔案路徑。

    範例：
        get_cache_path("separated/htdemucs/MySong/vocals.wav", "_pitch.json")
        -> "cache/MySong_pitch.json"
    """
    song_name = get_song_name(vocals_path)
    return os.path.join(cache_dir, f"{song_name}{suffix}")


def clean_title(filename: str) -> str:
    """
    從 YouTube 風格的檔名中提取更乾淨的顯示名稱。
    移除常見的後綴，如 'Official Music Video'、'MV' 等等。
    """
    name = filename
    for suffix in ["-Official Music Video", "Official Music Video",
                   "(Official Video)", "Official Video",
                   "(4K Remaster)", "MV", "Music Video"]:
        name = name.replace(suffix, "")
    name = name.strip(" -_\u3010\u3011()\u300a\u300b")
    return name if name else filename


def parse_song_info(filename: str) -> tuple[str, str]:
    """
    從 YouTube 風格的檔名中提取 (歌曲名稱 title, 歌手 artist)。
    例如 "周杰倫 Jay Chou【夜曲 Nocturne】-Official Music Video" -> ("夜曲", "周杰倫")
    """
    name = clean_title(filename)

    # 嘗試從【標題】或《標題》格式提取
    bracket_match = re.search(r'[【《](.+?)[】》]', name)
    if bracket_match:
        title = bracket_match.group(1).split()[0]
        artist_part = name[:bracket_match.start()].strip(" -_")
        artist = artist_part.split()[0] if artist_part else ""
        return title, artist

    # 嘗試「歌手 - 標題」格式
    if " - " in name:
        parts = name.split(" - ", 1)
        return parts[1].strip(), parts[0].strip()

    return name.strip(), ""


def format_time(ms: int) -> str:
    """將毫秒轉換為 mm:ss (分:秒) 的字串格式。"""
    total_seconds = max(0, ms) // 1000
    minutes = total_seconds // 60
    seconds = total_seconds % 60
    return f"{minutes:02d}:{seconds:02d}"


# ══════════════════════════════════════════════════════════════════════════════
# Audio Pipeline (download + separation)
# ══════════════════════════════════════════════════════════════════════════════

def _is_url(s: str) -> bool:
    return s.startswith(("http://", "https://"))


def _base_ydl_opts(**extra) -> dict:
    """回傳包含 JS runtime 與 ffmpeg 路徑的基礎 yt-dlp 選項。"""
    opts = {
        'noplaylist': True,
        'javascript_runtimes': [_JS_RUNTIME_PATH] if _JS_RUNTIME_PATH else ['deno', 'node'],
        **extra
    }
    ffmpeg_path = _find_ffmpeg()
    if ffmpeg_path:
        opts['ffmpeg_location'] = ffmpeg_path
    return opts


def _find_ffmpeg():
    """尋找 ffmpeg 路徑，先檢查 PATH，然後檢查已知的 WinGet 安裝位置。"""
    if shutil.which("ffmpeg"):
        return None  # yt-dlp 將在其 PATH 中找到
    winget_path = os.path.expandvars(
        r"%LOCALAPPDATA%\Microsoft\WinGet\Packages"
    )
    if os.path.isdir(winget_path):
        for root, dirs, files in os.walk(winget_path):
            if "ffmpeg.exe" in files:
                return root
    return None


def _get_ffmpeg_exe():
    """取得 ffmpeg 執行檔的完整路徑。"""
    path = shutil.which("ffmpeg")
    if path:
        return path
    ffmpeg_dir = _find_ffmpeg()
    if ffmpeg_dir:
        return os.path.join(ffmpeg_dir, "ffmpeg.exe")
    return "ffmpeg"


def download_video(query_or_url, output_dir="downloads"):
    """從 YouTube 下載 MP4 影片並提取音訊。返回 (影片路徑, 音訊路徑) 或 (None, None)。"""
    os.makedirs(output_dir, exist_ok=True)
    search_prefix = "" if _is_url(query_or_url) else "ytsearch1:"
    ydl_opts = _base_ydl_opts(
        format='bestvideo[vcodec^=avc1][ext=mp4]+bestaudio[ext=m4a]/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
        outtmpl=os.path.join(output_dir, '%(title)s.%(ext)s'),
        merge_output_format='mp4',
        quiet=False,
        writethumbnail=True,
    )

    video_file = None
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"{search_prefix}{query_or_url}", download=True)
        if 'entries' in info:
            video_info = info['entries'][0]
        else:
            video_info = info
        video_file = ydl.prepare_filename(video_info)
        # 確保合併後檔案副檔名為 .mp4
        if not video_file.endswith('.mp4'):
            video_file = os.path.splitext(video_file)[0] + ".mp4"

    if not video_file or not os.path.exists(video_file):
        print("Download failed")
        return None, None

    # 從 MP4 中提取音訊供分離器處理（直接輸出 PCM WAV，避免後續再轉換）
    audio_file = os.path.splitext(video_file)[0] + ".wav"
    if not os.path.exists(audio_file):
        ffmpeg_exe = _get_ffmpeg_exe()
        try:
            subprocess.run(
                [ffmpeg_exe, '-i', video_file, '-vn',
                 '-acodec', 'pcm_s16le', '-ar', '44100', '-ac', '2',
                 '-write_bext', '1', '-rf64', 'auto',
                 '-f', 'wav', audio_file, '-y'],
                check=True, capture_output=True
            )
        except subprocess.CalledProcessError as e:
            print(f"Audio extraction failed: {e}")
            return video_file, None

    print(f"Download complete: {video_file}")
    return video_file, audio_file


def download_audio(query_or_url, output_dir="downloads"):
    """從 YouTube 下載最佳音質音訊為 MP3，返回檔案路徑。"""
    os.makedirs(output_dir, exist_ok=True)
    search_prefix = "" if _is_url(query_or_url) else "ytsearch1:"
    ydl_opts = _base_ydl_opts(
        format='bestaudio/best',
        outtmpl=os.path.join(output_dir, '%(title)s.%(ext)s'),
        postprocessors=[{'key': 'FFmpegExtractAudio', 'preferredcodec': 'mp3', 'preferredquality': '192'}],
        quiet=False,
        writethumbnail=True,
    )

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"{search_prefix}{query_or_url}", download=True)
        video_info = info['entries'][0] if 'entries' in info else info
        downloaded_file = os.path.splitext(ydl.prepare_filename(video_info))[0] + ".mp3"

    print(f"Download complete: {downloaded_file}")
    return downloaded_file


def extract_video_info(query_or_url) -> dict:
    """使用 yt-dlp 提取影片元資料（不下載）。回傳 {'title', 'uploader', 'duration', 'id', 'url'}。"""
    search_prefix = "" if _is_url(query_or_url) else "ytsearch1:"
    ydl_opts = _base_ydl_opts(skip_download=True, quiet=True)

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"{search_prefix}{query_or_url}", download=False)
            if 'entries' in info:
                info = info['entries'][0]
            return {
                'title': info.get('title', ''),
                'uploader': info.get('uploader', ''),
                'duration': info.get('duration', 0),
                'id': info.get('id', ''),
                'url': info.get('webpage_url', ''),
            }
    except Exception as e:
        print(f"Video info extraction failed: {e}")
        return {}


def search_videos(query, max_results=5):
    """搜尋 YouTube 並返回包含影片資訊的字典列表。"""
    ydl_opts = _base_ydl_opts(extract_flat='in_playlist', skip_download=True, quiet=True)
    results = []
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        try:
            info = ydl.extract_info(f"ytsearch{max_results}:{query}", download=False)
            if 'entries' in info:
                for entry in info['entries']:
                    if entry:
                        video_url = entry.get('url')
                        if not video_url and entry.get('id'):
                            video_url = f"https://www.youtube.com/watch?v={entry.get('id')}"

                        results.append({
                            'id': entry.get('id'),
                            'title': entry.get('title', 'Unknown Title'),
                            'uploader': entry.get('uploader', 'Unknown Uploader'),
                            'duration': entry.get('duration'),  # In seconds
                            'url': video_url
                        })
        except Exception as e:
            print(f"Search failed: {e}")

    return results



# ══════════════════════════════════════════════════════════════════════════════
# KTV Player (3-way synchronized playback)
# ══════════════════════════════════════════════════════════════════════════════

class KTVPlayer(QObject):
    """
    KTV 的三向同步播放器：
    - 影片播放器 (Video player)：MP4 視覺畫面 (靜音)
    - 伴奏播放器 (Instrumental player)：no_vocals.wav (主時鐘，控制進度)
    - 人聲播放器 (Vocal player)：vocals.wav
    可切換聽到哪個音軌。
    """

    position_changed = pyqtSignal(int)
    duration_changed = pyqtSignal(int)
    playback_state_changed = pyqtSignal(QMediaPlayer.PlaybackState)
    error_occurred = pyqtSignal(str)
    vocal_mode_changed = pyqtSignal(bool)  # True = vocal on, False = instrumental
    vocal_volume_changed = pyqtSignal(float)
    music_volume_changed = pyqtSignal(float)

    SYNC_THRESHOLD_MS = 80   # (legacy, see _sync_positions)
    GENTLE_SYNC_MS = 50      # start rate nudge for vocal/video (was 30, raised to reduce oscillation)
    GENTLE_RESTORE_MS = 15   # restore rate to 1.0 only when drift is this small
    VIDEO_HARD_SYNC_MS = 500 # hard seek video only when very far off (silent, OK to jump)
    VOCAL_ADJUST_COOLDOWN_MS = 150  # minimum interval between vocal rate adjustments

    def __init__(self, parent=None):
        super().__init__(parent)

        self._vocal_mode = False  # 預設：伴奏模式 (KTV 模式)
        self._saved_vocal_volume = 0.7

        # --- Video player (visuals only, no audio) ---
        self._video_widget = QVideoWidget()
        self._video_player = QMediaPlayer()
        self._video_player.setVideoOutput(self._video_widget)
        # No QAudioOutput → video is silent

        # --- Instrumental player (master clock) ---
        self._inst_audio = QAudioOutput()
        self._inst_audio.setVolume(0.7)
        self._inst_player = QMediaPlayer()
        self._inst_player.setAudioOutput(self._inst_audio)

        # --- 人聲播放器 ---
        self._vocal_audio = QAudioOutput()
        self._vocal_audio.setVolume(0.0)  # 預設靜音
        self._vocal_player = QMediaPlayer()
        self._vocal_player.setAudioOutput(self._vocal_audio)

        # 主時鐘訊號 (來自伴奏播放器)
        self._inst_player.durationChanged.connect(self.duration_changed.emit)
        self._inst_player.playbackStateChanged.connect(self.playback_state_changed.emit)
        self._inst_player.errorOccurred.connect(self._on_error)
        self._vocal_player.errorOccurred.connect(self._on_error)
        self._video_player.errorOccurred.connect(self._on_error)

        # Anti-oscillation state for vocal rate adjustment
        self._vocal_last_adjust_ms = 0  # timestamp of last vocal rate change

        # Sync timer — 100ms for frequent checks, cooldown prevents over-adjustment
        self._sync_timer = QTimer(self)
        self._sync_timer.setInterval(100)
        self._sync_timer.timeout.connect(self._sync_positions)

        # 高精度介面繪製計時器 (~30 FPS)
        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(33)
        self._ui_timer.timeout.connect(self._emit_position)

    def video_widget(self) -> QVideoWidget:
        return self._video_widget

    def load(self, video_path: str | None, vocals_path: str, instrumental_path: str):
        """載入這三個來源。如果沒有影片，video_path 可以是 None。"""
        if video_path and os.path.exists(video_path):
            self._video_player.setSource(
                QUrl.fromLocalFile(os.path.abspath(video_path))
            )
        else:
            self._video_player.setSource(QUrl())

        self._inst_player.setSource(
            QUrl.fromLocalFile(os.path.abspath(instrumental_path))
        )
        self._vocal_player.setSource(
            QUrl.fromLocalFile(os.path.abspath(vocals_path))
        )

        # 重置為伴奏模式
        self._vocal_mode = False
        self._inst_audio.setVolume(0.7)
        self._vocal_audio.setVolume(0.0)
        self.vocal_mode_changed.emit(False)
        self.music_volume_changed.emit(0.7)
        self.vocal_volume_changed.emit(0.0)

    def play(self):
        self._inst_player.play()
        self._vocal_player.play()
        self._video_player.play()
        self._sync_timer.start()
        self._ui_timer.start()
        # 啟動後做一次硬對齊，修正初始緩衝偏移
        QTimer.singleShot(500, self._initial_hard_sync)

    def pause(self):
        self._inst_player.pause()
        self._vocal_player.pause()
        self._video_player.pause()
        self._sync_timer.stop()
        self._ui_timer.stop()

    def stop(self):
        self._sync_timer.stop()
        self._ui_timer.stop()
        self._video_player.stop()
        self._vocal_player.stop()
        self._inst_player.stop()

    def toggle_play_pause(self):
        if self._inst_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.pause()
        else:
            self.play()

    def set_position(self, position_ms: int):
        self._inst_player.setPosition(position_ms)
        self._vocal_player.setPosition(position_ms)
        self._video_player.setPosition(position_ms)

    def set_music_volume(self, volume: float):
        v = max(0.0, min(1.0, volume))
        self._inst_audio.setVolume(v)

    def set_vocal_volume(self, volume: float):
        v = max(0.0, min(1.0, volume))
        self._vocal_audio.setVolume(v)
        if v > 0:
            self._saved_vocal_volume = v
            if not self._vocal_mode:
                self._vocal_mode = True
                self.vocal_mode_changed.emit(True)
        else:
            if self._vocal_mode:
                self._vocal_mode = False
                self.vocal_mode_changed.emit(False)

    def toggle_vocal(self):
        """在人聲和伴奏模式之間切換。不會將伴奏靜音。"""
        if self._vocal_mode:
            self.set_vocal_volume(0.0)
            self.vocal_volume_changed.emit(0.0)
        else:
            vol = self._saved_vocal_volume
            if vol == 0.0:
                vol = 0.7
            self.set_vocal_volume(vol)
            self.vocal_volume_changed.emit(vol)

    def is_vocal_mode(self) -> bool:
        return self._vocal_mode

    def duration(self) -> int:
        return self._inst_player.duration()

    def position(self) -> int:
        return self._inst_player.position()

    def is_playing(self) -> bool:
        return self._inst_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def _emit_position(self):
        if self.is_playing():
            self.position_changed.emit(self.position())

    def _on_error(self, error, message=""):
        player = self.sender()
        text = player.errorString() if player else str(error)
        print(f"KTVPlayer error: {text}")
        self.error_occurred.emit(text)

    def _initial_hard_sync(self):
        """啟動後 500ms 做一次硬對齊，修正初始緩衝偏移。
        人聲只用速率微調追趕（避免 setPosition 咔嗒聲），影片可直接 seek。
        """
        if not self.is_playing():
            return
        master_pos = self._inst_player.position()
        if master_pos <= 0:
            return
        # 影片：靜音，可安全 hard seek
        if abs(self._video_player.position() - master_pos) > 50:
            self._video_player.setPosition(master_pos)
            self._video_player.setPlaybackRate(1.0)
        # 人聲：不 seek，用速率微調追趕
        vocal_drift = self._vocal_player.position() - master_pos
        if abs(vocal_drift) > 50:
            self._vocal_player.setPlaybackRate(1.003 if vocal_drift < 0 else 0.997)

    def _sync_positions(self):
        """Sync vocal and video players to master clock (instrumental).

        人聲：永遠不 setPosition（會造成咔嗒聲與震盪），只做速率微調 (±0.3%)。
              加入 cooldown 防震盪：調整後 150ms 內不再調整。
              恢復 1.0 的閾值更小 (15ms)，避免在邊界來回切換。
        影片：靜音，可 hard seek，但閾值設為 500ms 避免頻繁跳幀閃爍。
        """
        master_pos = self._inst_player.position()
        if master_pos <= 0:
            return

        # ── 人聲同步：速率微調 + cooldown 防震盪，絕不 seek ──
        vocal_drift = self._vocal_player.position() - master_pos
        abs_vocal_drift = abs(vocal_drift)
        now_ms = master_pos  # use master position as monotonic clock proxy

        if abs_vocal_drift > self.GENTLE_SYNC_MS:
            # 需要調整，但檢查 cooldown
            if (now_ms - self._vocal_last_adjust_ms) >= self.VOCAL_ADJUST_COOLDOWN_MS:
                self._vocal_player.setPlaybackRate(1.003 if vocal_drift < 0 else 0.997)
                self._vocal_last_adjust_ms = now_ms
        elif abs_vocal_drift < self.GENTLE_RESTORE_MS:
            # drift 夠小，安全恢復正常速率
            if self._vocal_player.playbackRate() != 1.0:
                self._vocal_player.setPlaybackRate(1.0)
                self._vocal_last_adjust_ms = now_ms

        # ── 影片同步：靜音，高閾值 hard seek + 低閾值速率微調 ──
        video_drift = self._video_player.position() - master_pos
        abs_video_drift = abs(video_drift)
        if abs_video_drift > self.VIDEO_HARD_SYNC_MS:
            self._video_player.setPosition(master_pos)
            self._video_player.setPlaybackRate(1.0)
        elif abs_video_drift > self.GENTLE_SYNC_MS:
            self._video_player.setPlaybackRate(1.003 if video_drift < 0 else 0.997)
        elif abs_video_drift < self.GENTLE_RESTORE_MS:
            if self._video_player.playbackRate() != 1.0:
                self._video_player.setPlaybackRate(1.0)
