
import os
import json
import wave
import numpy as np
from Core_Backend import get_cache_path, save_compact_json

class PitchModeling:
    def __init__(self, status_callback=None, logger=None):
        self._logger = logger
        self.status_callback = logger.callback if logger else status_callback

    def log(self, message):
        if self.status_callback:
            self.status_callback(message)

    def run(self, vocals_path, cache_dir="cache", frame_ms=50, word_lines=None):
        """
        Step 5/5: 離線音高分析 (Pitch Modeling)。
        """
        self.log("Step 5/5: Analyzing pitch contour...")
        
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = get_cache_path(vocals_path, "_pitch.json", cache_dir)

        if os.path.exists(cache_path):
            self.log("Using cached pitch data (Pitch Cache hit)")
            with open(cache_path, 'r', encoding='utf-8') as f:
                return json.load(f)

        samples, sample_rate = self._load_wav_mono(vocals_path)
        frame_size = int(sample_rate * frame_ms / 1000)
        pitches = []

        # 預先處理歌詞區間 Mask
        # ★ 容錯：word_lines 可能是 v2 格式的 dict，也可能含空行或格式異常行
        intervals = []
        if word_lines:
            actual_lines = word_lines
            if isinstance(word_lines, dict):
                actual_lines = word_lines.get("word_lines") or []
            for line in actual_lines:
                # 確保 line 是非空的 list，且 line[0] 是列表（不是字串）
                if not line or not isinstance(line[0], (list, tuple)):
                    continue
                try:
                    intervals.append((line[0][1], line[-1][2]))
                except (IndexError, TypeError):
                    continue

        def is_in_lyric(ms):
            if not intervals: return True # 無資料則不遮擋
            for s, e in intervals:
                if s <= ms <= e: return True
                if s > ms: break
            return False

        try:
            # 優先嘗試使用 torchcrepe (高品質 F0 提取，支援 GPU)
            import torch
            import torchcrepe
            from Core_Backend import get_device
            from Core_GPU_Scheduling import flush_gpu_memory, is_vram_low, get_vram_info
            
            # 在開始前清空一次
            self.log("Flushing GPU cache...")
            flush_gpu_memory()
            
            used, total, _ = get_vram_info()
            available = total - used
            self.log(f"Available VRAM: {available:.2f} GB")

            # 根據可用顯存與音訊長度動態調整 batch_size
            audio_duration_s = len(samples) / sample_rate
            if available < 1.5 or audio_duration_s > 600:
                current_batch_size = 512
            elif audio_duration_s > 360:
                current_batch_size = 768
            else:
                current_batch_size = 1024
            model_type = 'full'
            
            # 如果剩餘太少，強制先 release 任何能 release 的模型
            if available < 1.0:
                 self.log("VRAM critically low, performing deep flush...")
                 flush_gpu_memory()

            self.log(f"Using torchcrepe ({model_type}) for high-quality pitch analysis (Batch: {current_batch_size})...")
            device = get_device()
            
            # 轉換為 torch tensor (1, N)
            audio_tensor = torch.from_numpy(samples).unsqueeze(0).to(device)
            
            fmin, fmax, hop_length = 65, 1100, frame_size  # ★ 2000→1100: 拒絕分離器漏出的高頻泛音
            
            # 執行預測 (使用 Viterbi 提升穩定性)
            f0 = torchcrepe.predict(
                audio_tensor,
                sample_rate,
                hop_length,
                fmin,
                fmax,
                model=model_type,
                batch_size=current_batch_size,
                device=device,
                decoder=torchcrepe.decode.viterbi
            )
            
            f0_np = f0.squeeze(0).cpu().numpy()
            
            # 立即釋放 GPU Tensor
            del f0
            del audio_tensor
            flush_gpu_memory()

            for i, freq in enumerate(f0_np):
                timestamp_ms = i * frame_ms
                if freq > fmin and is_in_lyric(timestamp_ms):
                    midi = 69 + 12 * np.log2(freq / 440.0)
                    pitches.append([timestamp_ms, round(float(midi), 1)])
                else:
                    pitches.append([timestamp_ms, 0.0])

        except (ImportError, Exception) as e:
            self.log(f"Cannot use torchcrepe ({e}), falling back to librosa.yin...")
            try:
                import librosa
                hop_length = frame_size
                f0 = librosa.yin(samples, fmin=65, fmax=1100, sr=sample_rate, 
                                 hop_length=hop_length, frame_length=hop_length*4)
                
                for i, freq in enumerate(f0):
                    timestamp_ms = i * frame_ms
                    if freq > 0 and not np.isnan(freq) and is_in_lyric(timestamp_ms):
                        midi = 69 + 12 * np.log2(freq / 440.0)
                        pitches.append([timestamp_ms, round(float(midi), 1)])
                    else:
                        pitches.append([timestamp_ms, 0.0])
            except ImportError:
                self.log("librosa not installed, using native autocorrelation analysis...")
                total_frames = len(samples) // frame_size
                for i in range(total_frames):
                    start = i * frame_size
                    chunk = samples[start:start + frame_size]
                    timestamp_ms = i * frame_ms
                    midi = 0.0
                    if is_in_lyric(timestamp_ms):
                        midi = self._detect_midi(chunk, sample_rate)
                    pitches.append([timestamp_ms, midi])

        # 對參考音高進行中位數平滑，去除 F0 估算噪聲，
        # 讓評分引擎比對的參考曲線更接近「樂譜音高」而非原唱的細微抖動
        pitches = self._smooth_pitch_sequence(pitches, window=5)

        save_compact_json(pitches, cache_path)

        if self._logger:
            optimized = [round(p[1], 2) for p in pitches]
            self._logger.save({
                "interval_ms": frame_ms,
                "unit": "MIDI",
                "frame_count": len(optimized),
                "pitches": optimized,
            }, "pitch_modeling")

        return pitches

    def _smooth_pitch_sequence(self, pitches: list, window: int = 5) -> list:
        """
        對提取的參考 MIDI 序列套用中位數濾波。
        - 僅對有聲幀 (midi > 0) 進行平滑，靜音幀保持 0。
        - window=5 → 前後各 2 幀取中位數，可有效去除 F0 跳躍與毛刺，
          同時不影響音符過渡點的位置。
        """
        n = len(pitches)
        if n < window:
            return pitches

        half = window // 2
        midi_vals = [p[1] for p in pitches]
        result = []

        for i, (ts, midi) in enumerate(pitches):
            if midi <= 0:
                result.append([ts, 0.0])
                continue

            # 只收集窗口內的有聲幀值
            window_voiced = [
                midi_vals[j]
                for j in range(max(0, i - half), min(n, i + half + 1))
                if midi_vals[j] > 0
            ]

            if not window_voiced:
                result.append([ts, 0.0])
                continue

            window_voiced.sort()
            smoothed = window_voiced[len(window_voiced) // 2]  # 取中位數
            result.append([ts, round(smoothed, 1)])

        return result

    def _load_wav_mono(self, path):
        with wave.open(path, 'rb') as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        dtype = np.int16 if sample_width == 2 else np.int32
        data = np.frombuffer(raw, dtype=dtype).astype(np.float32)
        max_val = float(2 ** (8 * sample_width - 1))
        data /= max_val

        if n_channels > 1:
            data = data.reshape(-1, n_channels).mean(axis=1)
        return data, sample_rate

    def _detect_midi(self, chunk, sample_rate):
        windowed = chunk * np.hanning(len(chunk))
        rms = np.sqrt(np.mean(windowed ** 2))
        if rms < 0.01: return 0.0

        corr = np.correlate(windowed, windowed, mode='full')
        corr = corr[len(corr) // 2:]
        corr = corr / (corr[0] + 1e-10)

        min_lag, max_lag = sample_rate // 1000, min(sample_rate // 80, len(corr) - 1)
        if min_lag >= max_lag: return 0.0

        search = corr[min_lag:max_lag + 1]
        peak_idx = np.argmax(search) + min_lag
        if corr[peak_idx] < 0.3: return 0.0

        freq = sample_rate / peak_idx
        midi = 69 + 12 * np.log2(freq / 440.0)
        return round(float(midi), 1)