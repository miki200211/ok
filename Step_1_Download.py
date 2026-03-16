"""
Step 1: 資源獲取與預處理模組

此模組負責卡拉OK管線的第一階段任務，包含：
1. 歌詞檢索 (Lyrics Fetching)：
   - 從 Netease (網易雲) 與 LRCLIB 搜尋並下載 LRC 歌詞。
   - 包含信心度評分機制 (Confidence Scoring)，自動篩選最匹配的歌曲版本。
   - 支援簡繁體轉換與自動語言偵測。
2. 歌詞解析與過濾 (LRC Parsing)：
   - 提取純歌詞內容，過濾時間軸與元數據。
   - 合理性驗證，確保獲取的歌詞內容有效。
3. 語種偵測 (Language Detection)：
   - 精確偵測歌詞的主要語種 (中、日、韓、英)。
   - 特別支援台語 (閩南語) 漢字標記偵測，用於後續模型路由。
4. 影音下載 (Media Download)：
   - 包裝 yt-dlp 進行影音內容下載。
   - 支援 YouTube 連結或關鍵字搜尋下載。
   - 自動提取專輯封面圖。
5. 音訊處理工具：
   - 使用 FFmpeg 提供穩定的跨平台音訊載入功能。
"""
import json
import os
import re
import subprocess
import unicodedata
import urllib.parse
import urllib.request

import numpy as np

from Core_Backend import get_cache_path, get_device, get_song_name, download_video
from Core_GPU_Scheduling import unload_ai_models, flush_gpu_memory
from Step_4_0_Lyrics_Processing import TextNormalizer, SectionDetector, _cc_s2t, _cc_t2s, _CREDIT_RE


# ══════════════════════════════════════════════════════════════════════════════
# LRC Parser
# ══════════════════════════════════════════════════════════════════════════════

_TIMESTAMP_RE = re.compile(r'\[(\d{2}):(\d{2})\.(\d{2,3})\]')
_METADATA_RE = re.compile(r'^\[(ti|ar|al|by|offset|re|ve):.*\]$', re.IGNORECASE)


def strip_lrc_timestamps(lrc_text: str) -> str:
    """
    從 LRC 文字中移除所有時間戳記與元標籤，僅保留純歌詞內容。
    """
    if not lrc_text:
        return ""
    lines = []
    for line in lrc_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if _METADATA_RE.match(line):
            continue
        # 移除所有時間戳記
        cleaned = _TIMESTAMP_RE.sub('', line).strip()
        if cleaned:
            if _CREDIT_RE.match(cleaned):
                continue
            lines.append(cleaned)
    return "\n".join(lines)


def parse_lrc_timestamps(lrc_text: str) -> list[int | None]:
    """
    解析 LRC 時間戳，回傳與 stripped 行對應的毫秒清單。

    LRC 格式: [MM:SS.CC] 或 [MM:SS.CCC]
    - 有時間戳的行 → 回傳 int (ms)
    - 無時間戳或元標籤行 → 跳過
    - 若整首歌無任何時間戳 → 回傳空清單

    用法：
        ts_list = parse_lrc_timestamps(lrc_text)  # len 與 strip_lrc_timestamps 行數一致
        plain   = strip_lrc_timestamps(lrc_text)
        lines   = [l for l in plain.splitlines() if l.strip()]
        # ts_list[i] 對應 lines[i] 的 LRC 時間戳（或 None）
    """
    if not lrc_text:
        return []

    result: list[int | None] = []
    has_any_timestamp = False

    for raw in lrc_text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        if _METADATA_RE.match(raw):
            continue

        # 找第一個時間戳
        m = _TIMESTAMP_RE.search(raw)
        cleaned = _TIMESTAMP_RE.sub('', raw).strip()
        if not cleaned:
            continue
        try:
            from Step_4_0_Lyrics_Processing import TextNormalizer as _TN
            if _TN.clean_lyrics([cleaned]) == []:
                continue
        except Exception:
            pass

        if m:
            minutes   = int(m.group(1))
            seconds   = int(m.group(2))
            frac_str  = m.group(3)
            # CC (centiseconds) or CCC (milliseconds)
            frac_ms   = int(frac_str) * (10 if len(frac_str) == 2 else 1)
            ms        = (minutes * 60 + seconds) * 1000 + frac_ms
            result.append(ms)
            has_any_timestamp = True
        else:
            result.append(None)

    return result if has_any_timestamp else []


def load_word_alignment(json_path: str) -> list[list[tuple[str, int, int]]]:
    """從 JSON 檔案載入快取的逐字對齊資料。"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return [[(w[0], w[1], w[2]) for w in line] for line in data]


# ══════════════════════════════════════════════════════════════════════════════
# Lyrics Fetcher (強化版：含合理性驗證)
# ══════════════════════════════════════════════════════════════════════════════

_API_BASE = "https://lrclib.net/api/search"


def _normalize_for_compare(text: str) -> str:
    """統一全半形、繁簡體以利比對。"""
    # 全形 -> 半形
    result = unicodedata.normalize('NFKC', text)
    # 繁 -> 簡 (方便比對用)
    if _cc_t2s:
        result = _cc_t2s.convert(result)
    return result.lower().strip()


def _validate_lrc(lrc_text: str, duration_hint_s: float = 0) -> bool:
    """驗證歌詞的合理性：至少要有 3 行有效歌詞。"""
    if not lrc_text:
        return False
    lines = [l.strip() for l in lrc_text.splitlines() if l.strip() and not _METADATA_RE.match(l)]
    cleaned = [_TIMESTAMP_RE.sub('', l).strip() for l in lines]
    valid = [l for l in cleaned if l and not _CREDIT_RE.match(l)]
    return len(valid) >= 3


def convert_to_traditional(text: str) -> str:
    """強制將簡體中文轉換為繁體中文。"""
    if not text or not isinstance(text, str):
        return text
    if _cc_s2t:
        return _cc_s2t.convert(text)
    return text


def _fetch_netease_lyrics(song_title: str, artist: str = "") -> str | None:
    """從網易雲音樂 API 搜尋並獲取 LRC 歌詞。"""
    query = f"{song_title} {artist}".strip()
    try:
        # 1. Search song ID
        search_req = urllib.request.Request(
            'https://music.163.com/api/search/get/web?csrf_token=',
            data=urllib.parse.urlencode({'s': query, 'type': 1, 'offset': 0, 'limit': 5}).encode('utf-8'),
            headers={'User-Agent': 'Mozilla/5.0'}
        )
        with urllib.request.urlopen(search_req, timeout=5) as response:
            data = json.loads(response.read().decode('utf-8'))

        songs = data.get('result', {}).get('songs', [])
        if not songs:
            return None

        # 尋找匹配的歌曲
        best_song_id = None
        title_lower = song_title.lower()
        artist_lower = artist.lower()

        for song in songs:
            s_name = song.get('name', '').lower()
            authors = [a.get('name', '').lower() for a in song.get('artists', [])]

            if title_lower in s_name or s_name in title_lower:
                if not artist or any(artist_lower in a or a in artist_lower for a in authors):
                    best_song_id = song['id']
                    break

        if not best_song_id:
            # Fallback to the first result if no exact match but we have results
            best_song_id = songs[0]['id']

        # 2. Fetch lyrics using the ID
        lyric_req = urllib.request.Request(
            f'https://music.163.com/api/song/lyric?id={best_song_id}&lv=1&kv=1&tv=-1',
            headers={'User-Agent': 'Mozilla/5.0'}
        )
        with urllib.request.urlopen(lyric_req, timeout=5) as response:
            lyric_data = json.loads(response.read().decode('utf-8'))

        lrc = lyric_data.get('lrc', {}).get('lyric')
        if lrc and _validate_lrc(lrc):
            # 依用戶要求：獲取歌詞時不包含時間戳
            clean_lrc = strip_lrc_timestamps(lrc)
            return convert_to_traditional(clean_lrc)

    except Exception as e:
        print(f"Netease fetch error: {e}")

    return None


def fetch_lyrics(song_title: str, artist: str = "") -> str:
    """外部 API：獲取歌詞 (回傳字串或空字串)。"""
    lrc, _, _ = fetch_lyrics_with_confidence(song_title, artist)
    return lrc or ""


def fetch_lyrics_with_confidence(song_title: str, artist: str = "",
                                 duration_hint_s: float = 0
                                 ) -> tuple[str | None, float, dict]:
    """外部 API：搜尋歌詞並返回 (lrc_text, confidence, metadata)。"""
    return _fetch_lyrics_impl(song_title, artist, duration_hint_s)


def _fetch_lyrics_impl(song_title: str, artist: str = "",
                       duration_hint_s: float = 0
                       ) -> tuple[str | None, float, dict]:
    """
    內部實作：搜尋歌詞並返回 (lrc_text, confidence_score, metadata)。
    confidence_score 越高代表越有信心；閾值 30 以上為自動接受。
    metadata 包含 track_name, artist_name, duration, source。
    """
    query = f"{song_title} {artist}".strip()

    try:
        # 1. 先嘗試從 Netease 獲取 (通常音質與同步率較高)
        netease_lrc = _fetch_netease_lyrics(song_title, artist)
        if netease_lrc and _validate_lrc(netease_lrc, duration_hint_s):
            print(f"Found lyrics from Netease: {query}")
            sections = SectionDetector().detect_sections(netease_lrc.splitlines())
            return (
                netease_lrc,
                60.0,
                {"track_name": song_title, "artist_name": artist,
                 "duration": 0, "source": "netease", "sections": sections},
            )

        # 2. 嘗試從 LRCLIB 獲取 (同步歌詞庫)
        # 嘗試多個查詢變體 (繁體與簡體) 以涵蓋所有可能的索引 (LRCLIB 對字體非常敏感)
        queries = [query]
        if _cc_t2s:
            sq = _cc_t2s.convert(query)
            if sq != query:
                queries.append(sq)

        candidates = []
        for q in queries:
            encoded_q = urllib.parse.quote(q)
            url = f"{_API_BASE}?q={encoded_q}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "PythonKTV/1.0"})
                with urllib.request.urlopen(req, timeout=5) as response:
                    data = json.loads(response.read().decode("utf-8"))
                if isinstance(data, list):
                    # 收集所有有歌詞的結果 (優先考慮同步，但也接受純文字)，並去重
                    new_items = [item for item in data if (item.get("syncedLyrics") or item.get("plainLyrics")) and item.get("id") not in [c.get("id") for c in candidates]]
                    candidates.extend(new_items)
            except Exception as e:
                print(f"LRCLIB search error for {q}: {e}")

        if not candidates:
            print(f"No suitable lyrics found in LRCLIB for queries: {queries}")
            return (None, -100.0, {})

        # 3. 評分與比對
        title_lower = song_title.lower().strip()
        title_variants = {title_lower}
        title_norm = _normalize_for_compare(song_title)
        title_variants.add(title_norm)
        if _cc_s2t and _cc_t2s:
            title_variants.add(_cc_s2t.convert(title_lower))
            title_variants.add(_cc_t2s.convert(title_lower))

        is_live_query = "live" in title_lower

        best = None
        best_score = -999.0

        for item in candidates:
            track = item.get("trackName", "")
            track_lower = track.lower().strip()
            score = 0.0

            track_variants = {track_lower}
            track_norm = _normalize_for_compare(track)
            track_variants.add(track_norm)
            if _cc_s2t and _cc_t2s:
                track_variants.add(_cc_s2t.convert(track_lower))
                track_variants.add(_cc_t2s.convert(track_lower))

            title_matched = False
            for tv in title_variants:
                for trk_v in track_variants:
                    if tv in trk_v or trk_v in tv:
                        title_matched = True
                        break
                if title_matched: break

            if title_matched:
                score += 50
            else:
                score -= 50

            if not is_live_query:
                if re.search(r'\b(live|ライブ|演唱會)\b', track_lower, re.IGNORECASE):
                    score -= 100
                if "+" in track:
                    score -= 80

            if "cover" in track_lower or "翻唱" in track_lower:
                score -= 80

            score -= len(track) * 0.1

            if artist:
                item_artist = item.get("artistName", "").lower()
                if artist.lower() in item_artist or item_artist in artist.lower():
                    score += 20

            # 合理性驗證
            any_lyrics = item.get("syncedLyrics") or item.get("plainLyrics") or ""
            item_dur = item.get("duration", 0)
            hint = duration_hint_s if duration_hint_s > 0 else item_dur
            if any_lyrics and _validate_lrc(any_lyrics, hint):
                score += 10
            elif any_lyrics:
                score -= 30

            if score > best_score:
                best_score = score
                best = item

        if best and best_score > -50:
            track = convert_to_traditional(best.get("trackName", ""))
            artist_name = convert_to_traditional(best.get("artistName", ""))
            print(f"Final match selected: {track} - {artist_name} (Score: {best_score})")

            lyrics_raw = best.get("plainLyrics") or best.get("syncedLyrics", "")
            clean_lyrics = strip_lrc_timestamps(lyrics_raw)
            final_lyrics = convert_to_traditional(clean_lyrics)
            sections = SectionDetector().detect_sections(final_lyrics.splitlines())
            return (
                final_lyrics,
                best_score,
                {"track_name": track, "artist_name": artist_name,
                 "duration": best.get("duration", 0), "source": "lrclib",
                 "raw_synced": lyrics_raw, "sections": sections},
            )

        print(f"No suitable lyrics match for: {query}")
        return (None, best_score, {})

    except Exception as e:
        print(f"Lyrics fetch error: {e}")
        import traceback
        traceback.print_exc()
        return (None, -100.0, {})


# ══════════════════════════════════════════════════════════════════════════════
# Language Detection
# ══════════════════════════════════════════════════════════════════════════════

_TAIWANESE_MARKERS = set('甲攏袂咱恁佮欲嘛毋閣厝')


def _detect_line_language(text: str) -> str:
    """
    偵測單行文字的語言（用於混合語言歌曲的 Wav2Vec2 模型路由）。
    返回 "ja"、"ko"、"zh" "en"。
    """
    if not text:
        return 'zh'
    hiragana = katakana = hangul = cjk = latin = 0
    for ch in text:
        cp = ord(ch)
        if 0x3040 <= cp <= 0x309F:
            hiragana += 1
        elif 0x30A0 <= cp <= 0x30FF:
            katakana += 1
        elif 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF:
            hangul += 1
        elif 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
            cjk += 1
        elif cp < 0x0250 and ch.isalpha():
            latin += 1
    # 日文：含假名即判定
    if hiragana + katakana >= 2:
        return 'ja'
    if hangul >= 2:
        return 'ko'
    if cjk >= 2:
        return 'zh'
    if latin >= 3:
        return 'en'
    return 'zh'  # 預設


def _detect_song_language(text: str) -> str:
    """
    偵測文字的主要語言。
    返回 "zh"、"ja"、"ko"、"en"、"nan"（台語/閩南語）或 "other"。
    """
    if not text:
        return "other"
    cjk = hk = hangul = latin = total = 0
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("L"):
            total += 1
            cp = ord(ch)
            if '\u4e00' <= ch <= '\u9fff' or '\u3400' <= ch <= '\u4dbf' or '\uf900' <= ch <= '\ufaff':
                cjk += 1
            elif '\u3040' <= ch <= '\u309f' or '\u30a0' <= ch <= '\u30ff':
                hk += 1
            elif '\uac00' <= ch <= '\ud7af' or '\u1100' <= ch <= '\u11ff':
                hangul += 1
            elif cp < 0x0250:
                latin += 1
    if total == 0:
        return "other"
    if hk > 0 and (hk + cjk) / total > 0.3:
        return "ja"
    if hangul / total > 0.3:
        return "ko"
    if cjk / total > 0.3:
        # 台語偵測：含有台語特有漢字且達到門檻
        tw_count = sum(1 for c in text if c in _TAIWANESE_MARKERS)
        if tw_count >= 3 or (total > 0 and tw_count / total > 0.05):
            return "nan"  # 閩南語 ISO 639-3
        return "zh"
    if latin / total > 0.5:
        return "en"
    return "other"


# ══════════════════════════════════════════════════════════════════════════════
# Audio Loading & Utils (Used by other modules)
# ══════════════════════════════════════════════════════════════════════════════

def _load_audio_safe(file: str, sr: int = 16000) -> np.ndarray | None:
    """安全地將音訊載入到 NumPy 陣列中，避免 Windows 編碼問題。"""
    cmd = [
        "ffmpeg", "-nostdin", "-threads", "0",
        "-i", file, "-f", "s16le", "-ac", "1",
        "-acodec", "pcm_s16le", "-ar", str(sr), "-"
    ]
    try:
        startupinfo = None
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        process = subprocess.run(cmd, capture_output=True, check=True, startupinfo=startupinfo)
        out = process.stdout
    except subprocess.CalledProcessError as e:
        print(f"Safe audio load failed: {e.stderr.decode(errors='ignore')}")
        return None
    return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0


def _has_cjk(text: str) -> bool:
    return any('\u4e00' <= c <= '\u9fff' or
               '\u3400' <= c <= '\u4dbf' or
               '\uf900' <= c <= '\ufaff' for c in text)


# ══════════════════════════════════════════════════════════════════════════════
# Step 1 Wrappers — LyricsFetcher & VerifiedDownload
# ══════════════════════════════════════════════════════════════════════════════

class LyricsFetcher:
    """預覽用的歌詞獲取器（包裝 fetch_lyrics_with_confidence）。"""

    def __init__(self, status_callback=None, logger=None):
        self._logger = logger
        self.status_callback = logger.callback if logger else status_callback

    def log(self, message):
        if self.status_callback:
            self.status_callback(message)

    def run(self, title, artist, lyrics_query=""):
        lrc_text, confidence, meta = fetch_lyrics_with_confidence(title, artist)
        if lyrics_query and not lrc_text:
            lrc_text, confidence, meta = fetch_lyrics_with_confidence(lyrics_query, "")
        raw_lrc = meta.get("raw_synced", "")
        if lrc_text:
            lrc_text = convert_to_traditional(lrc_text)
        if self._logger:
            self._logger.save({
                "title": title,
                "artist": artist,
                "source": meta.get("source", ""),
                "confidence": confidence,
                "language": meta.get("language", ""),
                "sections": meta.get("sections", []),
                "lrc_text": lrc_text or "",
            }, "lyrics_fetch")
        return lrc_text, confidence, raw_lrc


class VerifiedDownload:
    """Step 2/5：下載 YouTube 影音 (yt-dlp) 與封面圖。"""

    def __init__(self, status_callback=None, logger=None):
        self._logger = logger
        self.status_callback = logger.callback if logger else status_callback

    def log(self, message):
        if self.status_callback:
            self.status_callback(message)

    def run(self, title, artist, url="", downloads_dir="downloads"):
        query = f"{title} {artist}".strip()
        download_target = url if url else query
        self.log(f"Step 2/5: Downloading media file: {query}...")

        video_path, audio_path = download_video(download_target, output_dir=downloads_dir)
        if not audio_path:
            raise RuntimeError("Download failed. Please check your network or the link.")

        base_name = os.path.splitext(os.path.basename(audio_path))[0]
        cover = ""
        for ext in ['.jpg', '.webp', '.png', '.jpeg']:
            cv = os.path.join(downloads_dir, base_name + ext)
            if os.path.exists(cv):
                cover = cv
                break

        result = {
            "video_path": video_path,
            "audio_path": audio_path,
            "cover_path": cover,
        }
        if self._logger:
            self._logger.save(result, "download")
        return result
