# JOYSOUND AI KTV — 程式架構設計

> 版本：1.0 | 日期：2026-04-04
> 環境：Python 3.13 · PyQt6 · Windows · CUDA RTX 3060 6 GB

---

## 一、設計目標

| 目標 | 說明 |
|------|------|
| **可維護性** | 各層職責分明，模組間以訊號/回呼（callback）溝通，不直接耦合 |
| **VRAM 效率** | 5 GB 預算下依序載入/釋放模型，永不同時保留兩個大型模型 |
| **多語言支援** | zh-TW / en / ja / ko 以統一 `LANG_PARAMS` 字典切換，零散落 |
| **可擴展性** | 新增語言或替換 AI 模型只需修改 `Core_Lang_Params.py`，管線流程不變 |
| **可觀測性** | 每步驟寫出結構化 JSON 日誌，管線中斷時仍保留已完成步驟的記錄 |

---

## 二、分層架構

```
┌───────────────────────────────────────────────────────┐
│  Layer 0 — 進入點                                     │
│  UI_Main.py：DLL/CUDA 路徑初始化 → QApplication        │
└───────────────────────┬───────────────────────────────┘
                        │
┌───────────────────────▼───────────────────────────────┐
│  Layer 1 — UI 層（PyQt6）                              │
│  UI_Window  UI_Pages  UI_Widgets  UI_Dialogs           │
│  · 只負責顯示與事件轉發，不含業務邏輯                   │
│  · 透過 Qt Signal/Slot 與下層通訊                      │
└───────────────────────┬───────────────────────────────┘
                        │ Signal
┌───────────────────────▼───────────────────────────────┐
│  Layer 2 — 管線層                                      │
│  Core_Pipeline（PipelineWorker / PipelineOrchestrator）│
│  · 以 QThread 執行，防止 UI 凍結                       │
│  · 協調 Step 1→3→4.x→5 的執行順序                     │
│  · 管理 LyricsBinding（Phrase-Segment-First 架構）     │
└──────┬────────────────────────────────────────────────┘
       │ 呼叫
┌──────▼────────────────────────────────────────────────┐
│  Layer 3 — 步驟引擎層                                  │
│  Step_1  Step_3  Step_4_0~4_4  Step_5                  │
│  Playback_Pitch_Engine                                 │
│  · 每個模組只做一件事，介面以函式或 class 封裝          │
│  · AI 模型在方法進入時載入，退出前 flush                │
└──────┬────────────────────────────────────────────────┘
       │ 使用
┌──────▼────────────────────────────────────────────────┐
│  Layer 4 — 基礎架構層                                  │
│  Core_Backend  Core_GPU_Scheduling                     │
│  Core_Lang_Params  Core_Logger                         │
│  · 無業務邏輯，提供工具函式與常量                       │
│  · 不依賴任何上層模組（避免循環引入）                   │
└───────────────────────────────────────────────────────┘
```

---

## 三、核心組件設計

### 3.1 管線協調器（Core_Pipeline）

```
PipelineOrchestrator
  ├── _step_lyrics()        → Step_1_Download.LyricsFetcher
  ├── _step_download()      → Step_1_Download.VerifiedDownload
  ├── _step_separation()    → Step_3_Audio_Separator
  ├── _step_alignment()     → LyricsBinding（協調 4.0–4.4）
  └── _step_pitch()         → Step_5_Pitch_Modeling

LyricsBinding（Phrase-Segment-First 架構）
  ├── build_phrase_segments()   → PhraseSegment[]
  ├── run_step_40()             → TextNormalizer, VADTagger
  ├── run_step_41()             → VAD_Engine（Silero）
  ├── run_step_42()             → AlignmentEngine（Whisper + Wav2Vec2）
  ├── run_step_43()             → PostprocessEngine（11 階段）
  └── run_step_44()             → ProgressiveFilling（Pinyin Levenshtein）
```

**設計原則：** 每個 `_step_*` 方法結束後呼叫 `flush_gpu_memory()`，確保下一步驟有足夠 VRAM。

---

### 3.2 三軌同步播放器（Core_Backend.KTVPlayer）

```
KTVPlayer
  ├── 影片軌（靜音）     — QMediaPlayer，主視覺
  ├── 伴奏軌（主時鐘）   — QMediaPlayer，音訊基準
  └── 人聲軌            — QMediaPlayer，rate nudge ±0.3%

同步策略：
  · 每 200 ms 檢查三軌時間差
  · 人聲偏差：rate nudge（不 seek，避免跳音）
  · 影片偏差 > 500 ms：強制 seek
```

---

### 3.3 即時音高評分（Playback_Pitch_Engine）

```
PitchDetector（背景執行緒）
  └── TorchCrepe → F0（Hz）→ MIDI → UI Signal

ScoringEngine
  ├── 音準    40%  — 與參考 MIDI 的偏差量
  ├── 穩定感  30%  — 音高抖動標準差
  ├── 抑揚    15%  — 動態範圍
  ├── 長音    10%  — 持音長度比例
  └── 技巧     5%  — 顫音（vibrato）偵測
```

---

### 3.4 歌詞對齊管線（Step 4.x）

```
音訊 WAV
  │
  ▼
[4.0] TextNormalizer：繁簡轉換、標點清理、(VAD) 標籤注入
  │
  ▼
[4.1] VAD_Engine v3
  ├── Silero VAD（AI 人聲偵測，絕對優先）
  ├── Fallback：Energy RMS + Spectral Flux
  └── 輸出：singing_regions [(start_ms, end_ms)] + beat_grid_ms

  │  建構 PhraseSegment（行索引 + 文字 + 音訊區間）
  ▼

[4.2] AlignmentEngine（v2 Region-Isolated API）
  ├── Stable-ts（Whisper Turbo，逐句段隔離）
  └── WhisperX 精對齊（Wav2Vec2，按語言切換）

  │
  ▼

[4.3] PostprocessEngine（11 階段）
  P0 LRC offset 補償
  P1 塌縮行修復（0a/0b/0c）
  P2 LRC 硬約束 + 間奏保護
  P3 時間順序修正（3a/3b）
  P4 動畫品質（smooth/cap/compress/clamp）
  P5 行內均勻分配
  P6 最終單調性保護

  │
  ▼

[4.4] ProgressiveFilling
  └── Pinyin Levenshtein 分級代價（0/1/2/5/10）+ easing 插值

  │
  ▼
輸出：{ word_lines, interlude_regions } → 快取 _aligned_v2.json
```

---

## 四、資料流

```
使用者輸入（URL / 關鍵字）
  │
  ▼  Step 1+2
  ├── lrc_text（歌詞文字）
  ├── video.mp4 / audio.wav
  └── cover.jpg
  │
  ▼  Step 3
  ├── vocals.wav（KTV EQ，供對齊用）
  ├── vocals_pure.wav（人聲播放軌）
  └── no_vocals.wav（伴奏播放軌）
  │
  ▼  Step 4
  └── _aligned_v2.json
      { word_lines: [[{text, start_ms, end_ms}]], interlude_regions: [...] }
  │
  ▼  Step 5
  └── _pitch.json
      [(time_ms, midi_note), ...]
  │
  ▼  播放階段
  ├── KaraokeLyricsWidget  ← word_lines（逐字填色）
  ├── PianoRollWidget      ← pitch.json（參考音高）
  └── ScoringEngine        ← PitchDetector（即時麥克風）
```

---

## 五、模組依賴圖

```
UI_Main
  └─► UI_Window
        ├─► UI_Pages        ─► Core_Backend
        ├─► UI_Widgets       ─► Core_Backend
        ├─► UI_Dialogs       ─► Core_Backend, Step_1_Download
        ├─► Core_Pipeline    ─► Core_Backend, Core_GPU_Scheduling
        │     ├─► Step_1_Download
        │     ├─► Step_3_Audio_Separator
        │     ├─► LyricsBinding
        │     │     ├─► Step_4_0_Lyrics_Processing
        │     │     ├─► Step_4_1_VAD_Engine       ─► Core_Lang_Params
        │     │     ├─► Step_4_2_Alignment_Engine  ─► Core_Lang_Params, Core_GPU_Scheduling
        │     │     ├─► Step_4_3_Postprocess_Engine ─► Core_Lang_Params
        │     │     └─► Step_4_4_Progressive_Filling ─► Core_Lang_Params
        │     └─► Step_5_Pitch_Modeling
        └─► Playback_Pitch_Engine ─► Core_Backend

葉節點（無上層依賴）：
  Core_Lang_Params · Core_GPU_Scheduling · Core_Logger
```

---

## 六、GPU 排程設計

### 6.1 VRAM 使用時序

```
         Step 3     Step 4.1  Step 4.2         Step 5
時間 ────────────────────────────────────────────────►
BS-Roformer  ██████ 2.0 GB ██ → flush
Silero VAD             █ 0.1 GB █ → flush
Whisper Turbo                   ██████ 4.5 GB ██ → flush  ← 峰值
Wav2Vec2                               ███ 1.2 GB ███ → flush
torchcrepe                                             ██ 0.5 GB ██ → flush
```

### 6.2 安全載入策略（Core_GPU_Scheduling）

```python
# 模型載入三步驟
1. check_vram_available(required_gb)   # 預檢 VRAM
2. model = safe_load_model(loader_fn)  # 載入 + 錯誤捕捉
3. flush_gpu_memory()                  # 使用後立即釋放

# Fallback 優先順序
CUDA → CPU（OOM 時自動降級）
```

---

## 七、快取策略

| 快取檔案 | 格式 | 用途 | 失效條件 |
|---------|------|------|---------|
| `cache/<歌名>_aligned_v2.json` | JSON | 歌詞對齊結果 | 手動刪除 |
| `cache/<歌名>_pitch.json` | JSON | 參考音高序列 | 手動刪除 |
| `downloads/<歌名>.mp4` | MP4 | YouTube 影片 | 手動刪除 |
| `separated/<模型>/<歌名>/` | WAV×3 | 音源分離結果 | 手動刪除 |

**設計原則：** 同一首歌第二次播放時，若快取完整則跳過 Step 3–5，直接進入播放，大幅縮短等待時間。

---

## 八、錯誤處理策略

| 情境 | 處理方式 |
|------|---------|
| 歌詞抓取失敗（Netease） | Fallback → LRCLIB |
| Whisper GPU OOM | Fallback → CPU 推論 → CTC-seg |
| Silero VAD 失敗 | Fallback → Energy RMS + Spectral Flux |
| torchcrepe 失敗 | Fallback → librosa PYIN |
| VRAM 不足 | `safe_load_model` 捕捉 OOM，降級 CPU |
| 對齊置信度低 | `LyricsVerificationDialog` 提示使用者確認 |

---

## 九、多語言架構

```python
# Core_Lang_Params.py
LANG_PARAMS = {
    "zh": {
        "min_silence_ms": 2000,
        "uniform_min_ratio": 0.3,
        "wav2vec2_model": "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn",
        ...
    },
    "ja": {
        "min_silence_ms": 1000,
        ...
    },
    "en": { ... },
    "ko": { ... },
}

WAV2VEC2_MODELS = {
    "zh": "xlsr-53-chinese-zh-cn",
    "ja": "xlsr-53-japanese",
    "en": "xlsr-53-english",
    "ko": "wav2vec2-large-xlsr-korean",
}
```

**設計原則：** 語言切換點集中在 `Core_Lang_Params`，各引擎以 `lang` 字串查表，不硬編碼語言判斷。

---

## 十、日誌架構

```
log/
└── <歌名>/
    ├── Step_1/   lyrics_fetch.json, download.json
    ├── Step_3/   audio_separation.json
    ├── Step_4_0/ lyrics_processing.json
    ├── Step_4_1/ vad_engine.json, beat_grid.json
    ├── Step_4_2/ stable_ts.json, whisperx.json
    ├── Step_4_3/ postprocess.json
    ├── Step_5/   pitch_modeling.json
    ├── Core/     pipeline.json（管線總覽）
    ├── UI/       messages.json（stdout/stderr）
    └── Playback/ scoring.json（評分結果）
```

`StepLogger` 設計原則：
- **即時寫出**：每步驟結束立即寫檔，管線中斷也有紀錄
- **可選注入**：`logger=None` 為預設值，不注入時靜默跳過
- **callback 橋接**：`logger.callback` 等效原本 `status_callback`，GUI 即時更新不受影響

---

## 十一、關鍵設計決策

| 決策 | 理由 |
|------|------|
| **Phrase-Segment-First 對齊** | 每句獨立送入 Whisper/Wav2Vec2，避免整首歌一次對齊的跨句時間漂移 |
| **VAD：Silero 不與 Energy 混合** | 大鼓（高能量）會誤觸物理特徵 VAD；AI 判斷人聲，物理特徵僅作 fallback |
| **rate nudge 不 seek（人聲軌）** | seek 操作會造成音訊緩衝清空產生跳音；±0.3% 速率微調不影響感知 |
| **所有 AI 步驟先完成再播放** | 避免播放時 VRAM 競爭；使用者等待管線完成後獲得流暢體驗 |
| **`vcodec^=avc1` 強制 H.264** | 避免 yt-dlp 下載 AV1 格式導致 Qt QMediaPlayer 黑屏 |
| **快取 v2 JSON 格式** | 跳過重複計算；向下相容 v1 格式，舊快取不失效 |
| **Pinyin Levenshtein 分級代價** | 中文同音字代價 0–2，大幅提升繁簡/異體字對齊正確率 |
| **11-stage Postprocess** | 逐階修復不同種類的對齊瑕疵，每階段職責單一，易於除錯與擴展 |
