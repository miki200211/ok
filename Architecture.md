# JOYSOUND AI KTV — 系統架構文件

> 最後更新：2026-03-16（Phrase-Segment-First v2 + 11-stage Postprocess）
> 環境：Python 3.13 · PyQt6 · Windows · CUDA RTX 3060 6 GB

---

## 一、整體架構概覽

```
python UI_Main.py
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│  UI_Main.py  (84 行)  — 系統進入點                        │
│  · DLL / CUDA / FFmpeg 路徑初始化                        │
│  · ONNX Runtime 主執行緒預載                             │
│  · def main() → QApplication → KTVMainWindow            │
└──────────────────────┬───────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────┐
│  UI_Window.py  (639 行)  — KTVMainWindow                 │
│  · 多頁面切換 (Home / Search / Player / Results)         │
│  · 啟動 PipelineWorker、橋接訊號                         │
│  · 呼叫 KTVPlayer 三軌同步播放                           │
│  · 即時音高顯示 (PitchDetector + PianoRollWidget)        │
└────────┬─────────────┬────────────────────────────────────┘
         │             │
         ▼             ▼
  UI_Dialogs.py   Core_Pipeline.py
  UI_Pages.py     （業務邏輯）
  UI_Widgets.py
```

---

## 二、檔案分層

### Layer 0 — 系統進入點

| 檔案 | 行數 | 職責 |
|------|-----:|------|
| `UI_Main.py` | 84 | DLL/CUDA 初始化 → `def main()` → 啟動 Qt App |

### Layer 1 — UI 層

| 檔案 | 行數 | 職責 |
|------|-----:|------|
| `UI_Window.py` | 639 | `KTVMainWindow`：主視窗、頁面調度、播放控制 |
| `UI_Pages.py` | 927 | `HomeScreen` · `SongPanel` · `ResultsScreen` · `SettingsDialog` |
| `UI_Widgets.py` | 1065 | `KaraokeLyricsWidget` · `PianoRollWidget` · `PlaybackControlsWidget` · `AlbumArtWidget` |
| `UI_Dialogs.py` | 250 | `OutputLogger` · `LogWindow` · `SearchWorker` · `LyricsPreviewWorker` · `LyricsVerificationDialog` |


### Layer 2 — 管線層（Pipeline）

| 檔案 | 行數 | 職責 |
|------|-----:|------|
| `Core_Pipeline.py` | 1889 | `PhraseSegment` · `LyricsBinding`（Phrase-Segment-First 對齊）· `PipelineOrchestrator`（5 步驟業務邏輯）· `PipelineWorker`（QThread 包裝） |

### Layer 3 — 步驟引擎

| 檔案 | 行數 | 步驟 | 核心模型 |
|------|-----:|------|---------|
| `Step_1_Download.py` | 555 | Step 1+2 | Netease API · LRCLIB · yt-dlp |
| `Step_3_Audio_Separator.py` | 403 | Step 3 | BS-Roformer (~2 GB VRAM) |
| `Step_4_0_Lyrics_Processing.py` | 615 | Step 4 前置 | OpenCC |
| `Step_4_1_VAD_Engine.py` | 504 | Step 4.1 | Silero VAD · madmom |
| `Step_4_2_Alignment_Engine.py` | 1488 | Step 4.2 | Whisper Turbo · Wav2Vec2 (v2 Region-Isolated API) |
| `Step_4_3_Postprocess_Engine.py` | 2251 | Step 4.3 | librosa (superflux) · 11-stage pipeline |
| `Step_4_4_Progressive_Filling.py` | 506 | Step 4.4 | Pinyin Levenshtein（分級代價）+ 時間插值 |
| `Step_5_Pitch_Modeling.py` | 239 | Step 5 | torchcrepe · PYIN fallback |
| `Playback_Pitch_Engine.py` | 825 | 即時評分 | — |

### Layer 4 — 基礎架構（Core）

| 檔案 | 行數 | 職責 |
|------|-----:|------|
| `Core_Backend.py` | 741 | 路徑管理 · config · yt-dlp · `KTVPlayer` 三軌播放 |
| `Core_GPU_Scheduling.py` | 242 | VRAM 監控 · `flush_gpu_memory` · `safe_load_model` |
| `Core_Lang_Params.py` | 200 | 語言參數常量 `LANG_PARAMS`（含 uniform/beat 參數）· `WAV2VEC2_MODELS` |
| `Core_Logger.py` | 75 | `StepLogger`：分步驟結構化 JSON 日誌 + UI callback 橋接 |

---

## 三、每個 .py 檔案職責

| 檔案 | 職責 | 載入的模型 |
|------|------|-----------|
| `UI_Main.py` | DLL/CUDA 初始化、`def main()` 進入點 | 無 |
| `UI_Window.py` | `KTVMainWindow` 主視窗、頁面調度、播放控制 | 無 |
| `UI_Pages.py` | `HomeScreen` · `SongPanel` · `ResultsScreen` · `SettingsDialog` | 無 |
| `UI_Widgets.py` | `KaraokeLyricsWidget`（逐字填色）· `PianoRollWidget` · 播放控制 | 無 |
| `UI_Dialogs.py` | `OutputLogger` · `LogWindow` · `SearchWorker` · `LyricsPreviewWorker` · `LyricsVerificationDialog` | 無 |
| `Core_Pipeline.py` | `PhraseSegment` · `LyricsBinding`（Phrase-Segment-First 對齊協調器）· `PipelineOrchestrator`（5 步驟）· `PipelineWorker`（QThread） | 無 |
| `Core_Backend.py` | `SongPaths` 路徑管理 · `KTVPlayer` 三路同步播放 · config · yt-dlp | 無 |
| `Core_GPU_Scheduling.py` | VRAM 監控 · `safe_load_model` · `flush_gpu_memory` | 無 |
| `Core_Lang_Params.py` | 共享語言參數常量（`LANG_PARAMS` 含 uniform/beat 參數 · `WAV2VEC2_MODELS`） | 無 |
| `Core_Logger.py` | `StepLogger`：分步驟 JSON 日誌寫出（`log/歌名/步驟/`）· `status_callback` 橋接 | 無 |
| `Step_1_Download.py` | 歌詞搜尋/LRC 解析/語言偵測 + yt-dlp 下載 + `LyricsFetcher` · `VerifiedDownload` | 無 |
| `Step_3_Audio_Separator.py` | BS-Roformer 雙階段分離 → 3 軌 WAV | **BS-Roformer** (~2 GB) |
| `Step_4_0_Lyrics_Processing.py` | `TextNormalizer` · `VADTagger` · `SectionDetector` · 繁簡轉換 | OpenCC |
| `Step_4_1_VAD_Engine.py` | **Silero 優先** VAD（Energy+Flux 為 fallback）· 宏觀唱段切分（語言敏感 min_silence_ms）· ±400ms padding · madmom 節拍偵測 | **Silero VAD** (~0.1 GB) · **madmom** |
| `Step_4_2_Alignment_Engine.py` | v2 Region-Isolated API：`run_stable_ts_v2(PhraseSegment)` 粗對齊 + WhisperX 精對齊 + CTC fallback | **Whisper Turbo** (~4.5 GB) · **Wav2Vec2** (~1.2 GB) |
| `Step_4_3_Postprocess_Engine.py` | Onset 校正(±40 ms) + VAD 硬同步 + Beat-aware + **11 階段**後處理（含 Phase 5 行內均勻分配） | librosa (superflux) |
| `Step_4_4_Progressive_Filling.py` | **Pinyin Levenshtein**（分級代價 0/1/2/5/10）+ 時間維度 alpha=0.4 + easing 插值 | 無 |
| `Step_5_Pitch_Modeling.py` | F0 提取 · MIDI 量化 · Kalman 平滑 | **torchcrepe** (~0.5 GB) |
| `Playback_Pitch_Engine.py` | 即時麥克風音高偵測 + JOYSOUND 評分系統 | 無 |

---

## 四、5 步驟管線流程圖

```
使用者輸入 (URL / 關鍵字)
          │
          ▼
┌─────────────────────────────────────────────────────────────────┐
│ Step 1+2  Step_1_Download.py                                    │
│  ├─ fetch_lyrics_with_confidence()                              │
│  │   ├─ Netease Music API                                       │
│  │   └─ LRCLIB fallback                                         │
│  ├─ LyricsFetcher.run()  ← 預覽用包裝                           │
│  └─ VerifiedDownload.run() → yt-dlp (vcodec^=avc1) + 封面圖    │
│  Output: lrc_text, video.mp4, audio.wav, cover.jpg              │
└─────────────────────────────┬───────────────────────────────────┘
                              │  flush_gpu_memory()
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ Step 3  Step_3_Audio_Separator.py                               │
│  └─ 🔷 BS-Roformer (~2 GB VRAM)                                 │
│      Pass 1 (KTV 級, Overlap=10)  → vocals.wav                  │
│      Pass 2 (臨床級, Overlap=25)  → vocals_pure.wav             │
│      Residual                     → no_vocals.wav               │
└─────────────────────────────┬───────────────────────────────────┘
                              │  flush_gpu_memory()
                              ▼
┌═════════════════════════════════════════════════════════════════╗
║ Step 4  Core_Pipeline.LyricsBinding  (Phrase-Segment-First 協調器)        ║
║                                                                 ║
║  PhraseSegment = (line_index, text, region_start_ms,            ║
║                   region_end_ms, vad_sub_count)                  ║
║  → (VAD) 標記 + singing_regions 建立「歌詞句 → 音訊區間」映射   ║
║  → 每句段獨立送入 Stable-ts / WhisperX                          ║
║                                                                 ║
║  4.0  Step_4_0_Lyrics_Processing.py                             ║
║       TextNormalizer · VADTagger · SectionDetector              ║
║                                                                 ║
║  4.1  Step_4_1_VAD_Engine.py  (VAD Engine v3)                   ║
║       🔷 Silero VAD (0.1 GB)  ← 絕對優先，純 AI 人聲判斷        ║
║          Fallback: Energy RMS + Spectral Flux（Silero 失敗時）   ║
║       Gap 合併：語言敏感 min_silence_ms（ja=1000, zh=2000, ...）║
║       ±400ms padding → singing_regions [(start_ms, end_ms), ...]║
║       🔷 madmom RNNBeatProcessor → beat_grid_ms                 ║
║                                                                 ║
║  4.2  Step_4_2_Alignment_Engine.py  (v2 Region-Isolated API)    ║
║       🔷 Whisper Turbo (4.5 GB) beam_size=5                     ║
║       → run_stable_ts_v2(PhraseSegment[]) 句段隔離粗對齊         ║
║       🔷 Wav2Vec2 (1.2 GB, 依語言切換)                           ║
║          zh: xlsr-53-chinese-zh-cn                              ║
║          ja: xlsr-53-japanese                                   ║
║          en: xlsr-53-english                                    ║
║          ko: wav2vec2-large-xlsr-korean                         ║
║       → 精對齊 (GPU → CPU → CTC-seg fallback)                   ║
║                           flush_gpu_memory()                    ║
║                                                                 ║
║  4.3  Step_4_3_Postprocess_Engine.py                            ║
║       Onset 校正 ±40 ms (superflux)                             ║
║       VAD Hard Sync → Beat-aware snap → 11 階段後處理            ║
║       P0 LRC offset · P1 塌縮行修復 (0a/0b/0c)                  ║
║       P2 LRC 硬約束+間奏保護 · P3 時間順序修正 (3a/3b)           ║
║       P4 動畫品質 (smooth/cap/compress/clamp)                    ║
║       P5 行內均勻分配 · P6 最終單調性保護                        ║
║                                                                 ║
║  4.4  Step_4_4_Progressive_Filling.py                           ║
║       Pinyin Levenshtein（分級代價 0/1/2/5/10）                  ║
║       time-cost alpha=0.4 + easing 插值                         ║
║                                                                 ║
║  Output: { word_lines, interlude_regions,                       ║
║            alignment_method, language }                         ║
║  Cache:  _aligned_v2.json                                       ║
╚═════════════════════════════╤═══════════════════════════════════╝
                              │  flush_gpu_memory()
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ Step 5  Step_5_Pitch_Modeling.py                                │
│  🔷 torchcrepe (0.5 GB) → F0 (Hz) → MIDI 量化 → Kalman 平滑    │
│  Fallback: librosa PYIN                                         │
│  Output: [(time_ms, midi_note), ...]   Cache: _pitch.json       │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ 播放 & 即時評分                                                   │
│  Core_Backend.KTVPlayer                                          │
│  ├─ 三軌同步：影片(靜音) + 伴奏(主時鐘) + 人聲                   │
│  ├─ 200 ms 同步週期                                              │
│  └─ 人聲：±0.5% rate nudge（不 seek）                            │
│                                                                  │
│  Playback_Pitch_Engine                                           │
│  ├─ PitchDetector：麥克風即時 F0（背景執行緒）                    │
│  └─ ScoringEngine：音準 40% · 穩定 30% · 表現力 15%             │
│                     長音 10% · 技巧(顫音+小節) 5%               │
│                                                                  │
│  UI_Widgets                                                      │
│  ├─ KaraokeLyricsWidget：逐字填色 + 間奏閘門                     │
│  └─ PianoRollWidget：參考音高塊 + 即時音高曲線                    │
└─────────────────────────────────────────────────────────────────┘
```

---

## 五、VRAM 使用時序（5 GB 預算）

```
Time ──────────────────────────────────────────────►

Step 3:  ████ BS-Roformer  2.0 GB ████ → flush
Step 4.1:█ Silero 0.1 GB █            → flush
Step 4.2:████████ Whisper 4.5 GB ████████ → flush   ← 峰值
         ███ Wav2Vec2 1.2 GB ███           → flush
Step 5:  ██ torchcrepe 0.5 GB ██          → flush
```

---

## 六、模組依賴關係

```
UI_Main.py
  └─► UI_Window.py
        ├─► UI_Pages.py          → Core_Backend
        ├─► UI_Widgets.py        → Core_Backend
        ├─► UI_Dialogs.py        → Core_Backend · Step_1_Download
        ├─► Core_Pipeline.py     → Core_Backend · Core_GPU_Scheduling
        │     └─► (lazy) Step_1_Download · Step_3_Audio_Separator
        │                        Step_5_Pitch_Modeling
        └─► Playback_Pitch_Engine → Core_Backend

Core_Pipeline.LyricsBinding  （Phrase-Segment-First 協調器）
  ├─► Step_4_0_Lyrics_Processing  ← Core_GPU_Scheduling · Core_Logger
  ├─► Step_4_1_VAD_Engine         ← Core_Lang_Params · Core_Logger
  ├─► Step_4_2_Alignment_Engine   ← Core_Lang_Params · Core_GPU_Scheduling · Core_Logger
  │                                  Step_1_Download · Step_4_1_VAD_Engine
  └─► Step_4_3_Postprocess_Engine ← Core_Lang_Params · Step_4_1_VAD_Engine · Core_Logger
        └─► Step_4_4_Progressive_Filling ← Step_1_Download · Core_Lang_Params

無外部依賴的葉節點：
  Core_Lang_Params · Core_GPU_Scheduling · Core_Logger
```

---

## 七、關鍵設計決策

| 決策 | 原因 |
|------|------|
| 所有 AI 步驟完成後才播放 | 避免即時推論造成 VRAM 競爭 |
| 每步驟後 `flush_gpu_memory()` | RTX 3060 6 GB 預算下依序釋放 |
| 三軌同步（rate nudge, 不 seek）| 避免人聲跳音；影片只在 drift > 500 ms 才 seek |
| Whisper GPU → CPU → CTC fallback | 優雅應對 OOM |
| 逐字對齊快取 `_aligned_v2.json` | 跳過重複處理，向下相容 v1 |
| `vcodec^=avc1` 強制 H.264 | 避免 AV1 黑屏問題 |
| VAD：Silero 絕對優先，不與 Energy/Flux 混合 | 防止大鼓（高能量）誤觸 VAD；AI 判人聲，物理特徵僅作 fallback |
| VAD：語言敏感 min_silence_ms（ja=1s / zh,en,ko=2s）| 宏觀區塊切分：換氣不斷句，真正間奏才切段，減少 WhisperX 漂移 |
| VAD 宏觀 ↔ 文本 `(VAD)` 標籤微觀分工 | 音訊 VAD 劃舞台、文本標籤告訴 Wav2Vec2 換氣位置，兩層分工不互擾 |
| Phrase-Segment-First 句段隔離對齊 | 每句獨立截取音訊送 Stable-ts/WhisperX，避免整首歌一次對齊的跨句漂移 |
| 11-stage Postprocess（含 P5 均勻分配）| 增加行內字元時間均勻性，搭配語言敏感參數，改善動畫流暢度 |
| Pinyin Levenshtein 分級代價 | 中文同音異字僅扣 1/10 代價，大幅提高繁簡/異體字對齊正確率 |

---

## 九、日誌設計（2026-03-12 重構）

### 9.1 目錄結構

```
log/
└── <歌名>/
    ├── Step_1/
    │   ├── lyrics_fetch.json     — 歌詞來源、信心分數、語言、LRC 內文
    │   └── download.json         — video/audio/cover 下載路徑
    ├── Step_3/
    │   └── audio_separation.json — 模型名、三軌路徑、各軌時長
    ├── Step_4_0/
    │   └── lyrics_processing.json — VAD 人聲區間、間奏候補、音訊時長
    ├── Step_4_1/
    │   ├── vad_engine.json       — Silero 優先融合後的宏觀唱段區間清單
    │   └── beat_grid.json        — madmom 節拍時間點
    ├── Step_4_2/
    │   ├── stable_ts.json        — Stable-ts 粗對齊 word_lines
    │   └── whisperx.json         — WhisperX 精細對齊 word_lines
    ├── Step_4_3/
    │   └── postprocess.json      — 後處理最終 word_lines + interlude_regions
    ├── Step_5/
    │   └── pitch_modeling.json   — MIDI 音高序列（interval_ms=50, unit=MIDI）
    ├── Core/
    │   └── pipeline.json         — 管線總覽（路徑、對齊摘要、pitch 統計、所有訊息）
    ├── UI/
    │   └── messages.json         — 本次 session stdout/stderr 完整文字行
    └── Playback/
        └── scoring.json          — JOYSOUND 評分結果（overall、各項分數、tier counts）
```

`<歌名>` 使用 `re.sub(r'[\\/*?:"<>|]', "_", title)` 安全化。

---

### 9.2 核心類別 — `Core_Logger.StepLogger`

```python
# 位於 Core_Logger.py
class StepLogger:
    def __init__(self, song_name, step, status_callback=None, base_dir="log")

    def log(self, msg: str)
    # 同時轉發 status_callback(msg) + 累積到 self._messages

    def save(self, data, filename: str) -> str
    # 寫出 log/<song>/<step>/<filename>.json，回傳路徑

    def save_messages(self, filename: str = "messages") -> str
    # 將 self._messages 寫出後清空

    @property
    def callback -> Callable[[str], None]
    # 供子引擎直接取得 callback，等效於 status_callback
```

---

### 9.3 各引擎 logger 注入點

| 建立者 | 傳入方式 | 接收引擎 |
|--------|----------|----------|
| `Core_Pipeline._step_lyrics()` | `logger=` | `LyricsFetcher` |
| `Core_Pipeline._step_download()` | `logger=` | `VerifiedDownload` |
| `Core_Pipeline._step_separation()` | `logger=` | `separate_audio()` |
| `Core_Pipeline._step_alignment()` | `song_name=` | `LyricsBinding`（內部再建立 Step_4_1/4_2/4_3 loggers） |
| `Core_Pipeline._step_pitch()` | `logger=` | `PitchModeling` |
| `Core_Pipeline._export_core_log()` | 自建 `StepLogger("Core")` | 直接寫 `Core/pipeline.json` |
| `UI_Window` 播放完成後 | `log_window.save_session_log(song_name)` | `LogWindow` |
| `UI_Window` 評分結算 | `scoring_engine.set_logger(logger)` | `ScoringEngine.finalize()` |

---

### 9.4 設計原則

- **即時寫出**：每步驟自行寫日誌，管線失敗時仍有已完成步驟的日誌可查。
- **向後相容**：舊快取 `_aligned_v2.json` / `_pitch.json` 路徑不受影響。
- **可選注入**：所有引擎的 `logger=None` 為預設值，不傳入時靜默跳過，不影響執行。
- **callback 橋接**：`logger.callback` 即為原本的 `status_callback`，GUI 即時顯示不受影響。

---

## 八、重構歷程（2026-03-12）

### 8.1 檔案重命名（統一命名規範）

| 原始檔名 | 重命名後 | 命名規則 |
|---------|---------|---------|
| `main.py` | `UI_Main.py` | UI 層 |
| `backend.py` | `Core_Backend.py` | Core 層 |
| `GPU_scheduling.py` | `Core_GPU_Scheduling.py` | Core 層 |
| `lang_params.py` | `Core_Lang_Params.py` | Core 層 |
| `lyrics_engine.py` | `Step_1_Lyrics_Engine.py` → 合併 | Step 層 |
| `Verified_Download.py` | `Step_1_Verified_Download.py` → 合併 | Step 層 |
| `audio_separator_engine.py` | `Step_3_Audio_Separator.py` | Step 層 |
| `Lyrics_processing.py` | `Step_4_0_Lyrics_Processing.py` | Step 層 |
| `vad_engine.py` | `Step_4_1_VAD_Engine.py` | Step 層 |
| `alignment_engine.py` | `Step_4_2_Alignment_Engine.py` | Step 層 |
| `postprocess_engine.py` | `Step_4_3_Postprocess_Engine.py` | Step 層 |
| `Progressive_Filling.py` | `Step_4_4_Progressive_Filling.py` | Step 層 |
| `Lyrics_binding.py` | `Step_4_Lyrics_Binding.py` | Step 層 |
| `Pitch_Modeling.py` | `Step_5_Pitch_Modeling.py` | Step 層 |
| `pitch_engine.py` | `Playback_Pitch_Engine.py` | Playback 層 |
| `ui.py` | `UI_Pages.py` | UI 層 |
| `widgets.py` | `UI_Widgets.py` | UI 層 |

### 8.2 Step 1 合併

`Step_1_Lyrics_Engine.py` (410 行) + `Step_1_Verified_Download.py` (59 行)
→ **`Step_1_Download.py`** (465 行)

兩個 Step 1 相關檔案合併為單一模組，包含：
- `fetch_lyrics` / `fetch_lyrics_with_confidence` / 語言偵測函式
- `LyricsFetcher` class（預覽用包裝）
- `VerifiedDownload` class（yt-dlp 下載包裝）

### 8.3 UI_Main.py 薄化（統一進入點）

`UI_Main.py` 從 1296 行巨型檔案拆分為 4 個職責清晰的檔案：

| 新檔案 | 行數 | 提取內容 |
|--------|-----:|---------|
| `UI_Main.py` | 99 | DLL/CUDA 初始化 + `def main()` 進入點 |
| `Core_Pipeline.py` | 493 | `LyricsBinding` + `PipelineOrchestrator` + `PipelineWorker` |
| `UI_Window.py` | 620 | `KTVMainWindow` |
| `UI_Dialogs.py` | 348 | `OutputLogger` · `LogWindow` · `SearchWorker` · `LyricsPreviewWorker` · `LyricsVerificationDialog` |
---

## 十、近期修改記錄（2026-03-12 後）

### 10.1 新增 `Core_Logger.py`（75 行）

新增獨立的日誌基礎模組，從各引擎中提取共用日誌邏輯：

- `StepLogger(song_name, step, status_callback, base_dir)` — 每步驟一個實例
- `logger.log(msg)` — 累積訊息 + 轉發 `status_callback`（UI 即時顯示）
- `logger.save(data, filename)` — 寫出 `log/<歌名>/<步驟>/<filename>.json`
- `logger.save_messages(filename)` — 將 `_messages` 寫出後清空 buffer
- `logger.callback` property — 供子引擎直接取得 callback 函式

依賴關係：懶入 `Core_Backend.save_compact_json`（避免循環引入）。

### 10.2 `config.json` — 新增雷達圖 i18n 標籤

`ResultsScreen` 評分雷達圖新增 5 個標籤的多語言文字，覆蓋三種語言：

| 鍵 | zh | en | ja |
|----|----|----|-----|
| `radar_pitch` | 音準 | Pitch | 音程 |
| `radar_stability` | 安定感 | Stability | 安定感 |
| `radar_expression` | 抑揚 | Expression | 抑揚 |
| `radar_long_tone` | 長音 | Long Tone | ロングトーン |
| `radar_technique` | 技巧 | Technique | テクニック |

### 10.3 行數更新一覽（2026-03-16 最新）

| 檔案 | 03-12 行數 | 03-16 行數 | 變動 |
|------|-------:|-------:|-----:|
| `UI_Main.py` | 99 | 84 | −15 |
| `UI_Window.py` | 620 | 639 | +19 |
| `UI_Pages.py` | 918 | 927 | +9 |
| `UI_Widgets.py` | 969 | 1065 | +96 |
| `UI_Dialogs.py` | 348 | 250 | −98 |
| `Core_Pipeline.py` | 493 | 1889 | +1396 |
| `Core_Backend.py` | 718 | 741 | +23 |
| `Core_Lang_Params.py` | 120 | 200 | +80 |
| `Step_1_Download.py` | 480 | 555 | +75 |
| `Step_3_Audio_Separator.py` | 386 | 403 | +17 |
| `Step_4_0_Lyrics_Processing.py` | 549 | 615 | +66 |
| `Step_4_1_VAD_Engine.py` | 454 | 504 | +50 |
| `Step_4_2_Alignment_Engine.py` | 738 | 1488 | +750 |
| `Step_4_3_Postprocess_Engine.py` | 1025 | 2251 | +1226 |
| `Step_4_4_Progressive_Filling.py` | 378 | 506 | +128 |
| `Step_5_Pitch_Modeling.py` | 246 | 239 | −7 |
| `Playback_Pitch_Engine.py` | 825 | 825 | — |

### 10.4 Phrase-Segment-First 對齊架構（2026-03-16）

`Core_Pipeline.LyricsBinding` 從原先整首歌一次性對齊，改為 **句段隔離（Region-Isolated）** 流程：

1. **PhraseSegment 建構**：利用 `(VAD)` 文字標記 + Silero singing_regions，將每行歌詞精確映射到對應音訊區間
2. **獨立 Stable-ts**：每個 PhraseSegment 獨立截取音訊段送入 `run_stable_ts_v2()`，避免跨句漂移
3. **WhisperX 精對齊**：按語言分組批次載入 Wav2Vec2，支援 `phrase_segments` / `micro_segments` 擴展簽名
4. **結果合併**：各句段結果回填至全局 `word_lines`，保持行索引一致

**新增 `PhraseSegment` dataclass**（`Core_Pipeline.py:46`）：
- `line_index` / `text` / `region_start_ms` / `region_end_ms` / `vad_sub_count`

### 10.5 AlignmentEngine v2 API（2026-03-16）

`Step_4_2_Alignment_Engine.py` 大幅擴展（738 → 1488 行）：

- `run_stable_ts_v2(phrase_segments)` — 接受 PhraseSegment 列表，逐句段截取音訊並獨立執行 Stable-ts
- `_extract_audio_segment()` — FFmpeg subprocess 截取指定時間範圍的 WAV
- `suppress_silence=True` — 允許 VAD 切出真實換氣空白，產生自然 Gap
- `max_initial_timestamp=0` — 不讓 Whisper 自動跳過前導靜音
- `temperature=0` — 確定性解碼

### 10.6 11-stage Postprocess（2026-03-16）

`Step_4_3_Postprocess_Engine.py` 從 7 階段擴充為 11 階段（1025 → 2251 行）：

| Phase | 名稱 | 說明 |
|-------|------|------|
| P0 | LRC offset 計算 | 原始 LRC 時間戳偏移補償 |
| P1 | 塌縮行偵測修復 | 0a/0b/0c 三子階段處理零長度或重疊行 |
| P2 | LRC 硬約束 + 間奏保護 | 確保 LRC 時間戳約束 + 間奏區間不被侵入 |
| P3 | 時間順序修正 | 3a/3b 修正跨行及行內時間倒序 |
| P4 | 動畫品質 | smooth / cap / compress / clamp 四子操作 |
| P5 | 行內均勻分配 | `_uniform_char_distribution`（新增，搭配 `LANG_PARAMS` 的 uniform_* 參數） |
| P6 | 最終單調性保護 | 全局時間單調遞增保證 |

新增 DSP 輔助函式：`_compute_vocal_energy_envelope()` / `_compute_offset_times()` — 利用 mel-spectrogram RMS 能量校正字元起始時間。

### 10.7 Pinyin Levenshtein 分級代價（2026-03-16）

`Step_4_4_Progressive_Filling.py` 擴展（378 → 506 行），引入中文拼音感知的字元比較：

| 代價 | 條件 |
|-----:|------|
| 0 | 正規化後完全相同 |
| 1 | 同拼音同調（同音異字，如「愛」↔「礙」） |
| 2 | 同拼音不同調 |
| 5 | 同聲母（形近音近） |
| 10 | 完全不同（= 傳統 Levenshtein 1.0） |

插入/刪除固定代價 = 10。利用 `pypinyin` 庫實現，含 `_PINYIN_CACHE` 記憶化。

### 10.8 Core_Lang_Params 擴展（2026-03-16）

`Core_Lang_Params.py`（120 → 200 行）新增每語言參數：

- `min_silence_ms` — 語言敏感的 VAD 靜音閾值（ja=1000ms, zh/en/ko=2000ms）
- `uniform_min_ms_per_char` / `uniform_max_ms_per_char` / `uniform_overlap_buffer_ms` — Phase 5 行內均勻分配參數
- `beat_snap_window_ms` — Beat-aware 對齊吸附窗口（ja=60ms 等）
