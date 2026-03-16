"""
Step 4.0: 歌詞文本預處理器
================================================================
主要功能：
1. **TextNormalizer**: 整合 OpenCC 進行繁簡轉換、NFKC 格式化及正則化過濾（排除人員名單等非歌詞內容）。
2. **SectionDetector**: 基於關鍵字與文本重複特徵，自動辨識 Verse, Chorus, Bridge 及間奏區塊。

技術特點：
- 支援多語種 Section 標籤識別。
- _cc_s2t/_cc_t2s/_CREDIT_RE 等變數供 lyrics_engine.py 外部調用，請勿隨意重命名。
- VAD 語音分析由 Step_4_1_VAD_Engine.py 負責。
"""
import os
import re
import wave
import unicodedata
import numpy as np
from dataclasses import dataclass, field

try:
    import opencc
    _cc_s2t = opencc.OpenCC('s2tw')
    _cc_t2s = opencc.OpenCC('tw2sp')
except Exception:
    _cc_s2t = None
    _cc_t2s = None


# Credit line pattern (shared with lyrics_engine.py)
_CREDIT_RE = re.compile(
    r'^(?:'
    # Chinese / Japanese roles (colon, dash, or whitespace separator)
    r'(?:作詞|作曲|作編曲|編曲|監製|製作人?|錄音|混音|母帶|出品|企劃|配唱'
    r'|詞|曲|編|唱片|OP|SP|主唱|演唱|歌)\s*[:：\s\-\u2013\u2014]'
    r'|'
    # English roles (require colon or dash — not bare space — to avoid false positives)
    r'(?:Lyrics?|Composer|Arranger|Producer|Mixed?|Mastering|Vocals?'
    r'|(?:Acoustic\s+|Electric\s+)?Guitar(?:\s*\[.*?\])?'
    r'|Bass|Drums?|Keyboards?|Synth(?:esizer)?'
    r'|Engineer(?:ing)?|Soloist|Program(?:med|ming)?'
    r'|Record(?:ed|ing)?|Direct(?:ed|or)|Conduct(?:ed|or)'
    r'|Perform(?:ed|er)|Written|Music|Strings?|Chorus'
    r')\s*[:：\-\u2013\u2014]'
    r'|'
    # "Xxx By" compound pattern (e.g. "Arranged By – …", "Music By …")
    r'(?:Arrang|Compos|Produc|Program|Mix|Master|Record|Perform|Writt|Direct|Conduct|Music)\w*'
    r'\s+[Bb]y\s*[:：\-\u2013\u2014\s]'
    r')',
    re.IGNORECASE,
)

# Fullwidth punctuation to strip
_FULLWIDTH_PUNCT = str.maketrans(
    '，。！？；：「」『』【】（）《》、～＋－＝',
    ',,.?;:""\'\'[]()《》、~+-=',
)


# ══════════════════════════════════════════════════════════════════════════════
# Text Normalizer
# ══════════════════════════════════════════════════════════════════════════════

class TextNormalizer:
    """Consolidates text normalization for lyrics processing."""

    @staticmethod
    def normalize(text: str) -> str:
        """Full normalization: NFKC (fullwidth->halfwidth), strip punctuation."""
        if not text:
            return text
        # NFKC normalizes fullwidth ASCII to halfwidth
        result = unicodedata.normalize('NFKC', text)
        return result.strip()

    @staticmethod
    def s2t(text: str) -> str:
        """Simplified Chinese -> Traditional Chinese."""
        if not text or not isinstance(text, str):
            return text
        if _cc_s2t:
            return _cc_s2t.convert(text)
        return text

    @staticmethod
    def t2s(text: str) -> str:
        """Traditional Chinese -> Simplified Chinese (for comparison)."""
        if not text or not isinstance(text, str):
            return text
        if _cc_t2s:
            return _cc_t2s.convert(text)
        return text

    @staticmethod
    def normalize_for_compare(text: str) -> str:
        """Unified normalization for text comparison (NFKC + T->S + lowercase)."""
        result = unicodedata.normalize('NFKC', text)
        if _cc_t2s:
            result = _cc_t2s.convert(result)
        return result.lower().strip()

    @staticmethod
    def strip_punctuation(text: str) -> str:
        """Remove common CJK and Latin punctuation."""
        # Remove standard punctuation
        result = re.sub(r'[，。！？；：、～…—]', '', text)
        result = re.sub(r'[,.!?;:\-~]', '', result)
        return result.strip()

    @staticmethod
    def clean_lyrics(raw_texts: list[str]) -> list[str]:
        """Strip metadata, credit lines, section markers. Returns clean lyric lines."""
        cleaned = []
        for text in raw_texts:
            t = text.strip()
            # Remove bracketed annotations like [Verse], 【間奏】, (Music)
            t = re.sub(r'[\[\(【《].*?[\]\)】》]', '', t)
            # Remove interlude/instrumental markers
            t = re.sub(
                r'(?i)\b(music|instr?umental|間奏|尾奏|前奏|intro|outro)\b', '', t
            )
            t = t.strip()
            if t and not _CREDIT_RE.match(t):
                cleaned.append(t)
        return cleaned

    @staticmethod
    def align_anchors_to_cleaned(
        lrc_anchors: list[tuple[int, str]] | None,
        raw_texts: list[str],
        cleaned_lines: list[str],
    ) -> list[tuple[int, str]]:
        """Map LRC timestamp anchors from raw lyrics to cleaned lines."""
        if not lrc_anchors:
            return []

        result: list[tuple[int, str]] = []
        raw_idx = 0
        for cleaned in cleaned_lines:
            found = False
            while raw_idx < len(raw_texts):
                raw = raw_texts[raw_idx]
                raw_cleaned = re.sub(r'[\[\(【《].*?[\]\)】》]', '', raw).strip()
                raw_cleaned = re.sub(
                    r'(?i)\b(music|instr?umental|間奏|尾奏|前奏|intro|outro)\b',
                    '', raw_cleaned
                ).strip()

                if raw_cleaned == cleaned and raw_idx < len(lrc_anchors):
                    result.append(lrc_anchors[raw_idx])
                    raw_idx += 1
                    found = True
                    break
                raw_idx += 1

            if not found:
                if result:
                    result.append((result[-1][0] + 3000, cleaned))
                else:
                    result.append((0, cleaned))

        return result



# ══════════════════════════════════════════════════════════════════════════════
# Section Detector
# ══════════════════════════════════════════════════════════════════════════════

# Known section markers in multiple languages
_SECTION_MARKERS = {
    'verse': re.compile(r'(?i)^\[?\s*(verse|主歌|Aメロ)\s*\d*\s*\]?$'),
    'chorus': re.compile(r'(?i)^\[?\s*(chorus|副歌|サビ|hook)\s*\d*\s*\]?$'),
    'bridge': re.compile(r'(?i)^\[?\s*(bridge|橋段|Cメロ)\s*\d*\s*\]?$'),
    'intro': re.compile(r'(?i)^\[?\s*(intro|前奏)\s*\]?$'),
    'outro': re.compile(r'(?i)^\[?\s*(outro|尾奏|ending)\s*\]?$'),
    'interlude': re.compile(r'(?i)^\[?\s*(interlude|間奏|間奏曲)\s*\]?$'),
}


class SectionDetector:
    """Detect song structure (Verse, Chorus, Bridge) from lyric patterns."""

    def detect_sections(self, lines: list[str]) -> list[dict]:
        """
        Returns list of sections:
        [{"type": "verse|chorus|bridge|intro|outro|interlude",
          "start_line": N, "end_line": M}]
        """
        if not lines:
            return []

        sections = []
        # Phase 1: Detect explicit markers
        sections = self._detect_explicit_markers(lines)

        # Phase 2: Detect chorus via line repetition
        if not any(s['type'] == 'chorus' for s in sections):
            chorus_sections = self._detect_chorus_by_repetition(lines)
            sections.extend(chorus_sections)

        # Phase 3: Label remaining regions as verse
        sections = self._fill_verses(sections, len(lines))

        # Sort by start line
        sections.sort(key=lambda s: s['start_line'])
        return sections

    def _detect_explicit_markers(self, lines: list[str]) -> list[dict]:
        """Find lines matching known section markers."""
        sections = []
        current_type = None
        current_start = None

        for i, line in enumerate(lines):
            line_stripped = line.strip()
            matched_type = None
            for stype, pattern in _SECTION_MARKERS.items():
                if pattern.match(line_stripped):
                    matched_type = stype
                    break

            if matched_type:
                if current_type is not None:
                    sections.append({
                        'type': current_type,
                        'start_line': current_start,
                        'end_line': i - 1,
                    })
                current_type = matched_type
                current_start = i + 1  # Section content starts after marker
            elif i == len(lines) - 1 and current_type is not None:
                sections.append({
                    'type': current_type,
                    'start_line': current_start,
                    'end_line': i,
                })

        if current_type is not None and (not sections or sections[-1]['start_line'] != current_start):
            sections.append({
                'type': current_type,
                'start_line': current_start,
                'end_line': len(lines) - 1,
            })

        return sections

    def _detect_chorus_by_repetition(self, lines: list[str]) -> list[dict]:
        """Find chorus by detecting repeated line groups."""
        sections = []
        normalized = [TextNormalizer.normalize_for_compare(l) for l in lines]

        # Look for repeated groups of 2-4 consecutive lines
        for group_size in range(4, 1, -1):
            found_groups = {}
            for i in range(len(normalized) - group_size + 1):
                key = tuple(normalized[i:i + group_size])
                if all(k.strip() for k in key):  # Skip empty lines
                    if key not in found_groups:
                        found_groups[key] = []
                    found_groups[key].append(i)

            for key, positions in found_groups.items():
                if len(positions) >= 2:
                    for pos in positions:
                        sections.append({
                            'type': 'chorus',
                            'start_line': pos,
                            'end_line': pos + group_size - 1,
                        })

        return sections

    def _fill_verses(self, sections: list[dict], total_lines: int) -> list[dict]:
        """Label unassigned regions as verse."""
        if not sections or total_lines == 0:
            return sections

        assigned = set()
        for s in sections:
            for i in range(s['start_line'], s['end_line'] + 1):
                assigned.add(i)

        verse_start = None
        result = list(sections)
        for i in range(total_lines):
            if i not in assigned:
                if verse_start is None:
                    verse_start = i
            else:
                if verse_start is not None:
                    result.append({
                        'type': 'verse',
                        'start_line': verse_start,
                        'end_line': i - 1,
                    })
                    verse_start = None

        if verse_start is not None:
            result.append({
                'type': 'verse',
                'start_line': verse_start,
                'end_line': total_lines - 1,
            })

        return result


# ══════════════════════════════════════════════════════════════════════════════
# VAD Result / Analyzer / Tagger
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class VADResult:
    """Result of VAD analysis on a vocals track."""
    singing_regions: list[tuple[int, int]] = field(default_factory=list)
    interlude_candidates: list[tuple[int, int]] = field(default_factory=list)
    audio_duration_ms: int = 0


class VADAnalyzer:
    """Wraps Silero VAD for singing region detection."""

    def __init__(self, status_callback=None):
        self.status_callback = status_callback

    def log(self, msg: str):
        if self.status_callback:
            self.status_callback(msg)

    def analyze(
        self,
        vocals_path: str,
        language: str = 'ja',
        vad_threshold: float = 0.3,
        min_speech_ms: int = 400,
        min_silence_ms: int = 1500,
        interlude_threshold_s: float = 6.0,
    ) -> VADResult:
        """
        Run VAD analysis and return structured results.
        Returns singing regions, interlude candidates, and audio duration.
        """
        self.log("[VAD] Analyzing singing regions...")

        regions = self._detect_singing_regions(
            vocals_path, vad_threshold, min_speech_ms, min_silence_ms
        )

        audio_duration_ms = self._get_audio_duration_ms(vocals_path)

        interludes = []
        threshold_ms = int(interlude_threshold_s * 1000)
        for i in range(len(regions) - 1):
            gap_start = regions[i][1]
            gap_end = regions[i + 1][0]
            if gap_end - gap_start >= threshold_ms:
                interludes.append((gap_start, gap_end))

        if regions and regions[0][0] >= threshold_ms:
            interludes.insert(0, (0, regions[0][0]))

        self.log(f"[VAD] Found {len(regions)} singing regions, {len(interludes)} interlude candidates")

        return VADResult(
            singing_regions=regions,
            interlude_candidates=interludes,
            audio_duration_ms=audio_duration_ms,
        )

    def _detect_singing_regions(
        self,
        vocals_path: str,
        vad_threshold: float = 0.3,
        min_speech_ms: int = 400,
        min_silence_ms: int = 1500,
    ) -> list[tuple[int, int]]:
        """
        Detect singing regions using Silero VAD.
        Falls back to energy-based detection on failure.
        """
        try:
            import torch
            from Core_GPU_Scheduling import flush_gpu_memory

            model, utils = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                trust_repo=True,
            )
            (get_speech_timestamps, _, read_audio, _, _) = utils

            audio = read_audio(vocals_path, sampling_rate=16000)
            timestamps = get_speech_timestamps(
                audio, model,
                threshold=vad_threshold,
                min_speech_duration_ms=min_speech_ms,
                min_silence_duration_ms=min_silence_ms,
                speech_pad_ms=100,
            )

            regions = [
                (int(t['start'] * 1000 / 16000), int(t['end'] * 1000 / 16000))
                for t in timestamps
            ]

            del model, audio
            flush_gpu_memory()
            return regions

        except Exception as e:
            self.log(f"[VAD] Silero VAD failed ({e}), using energy fallback...")
            return self._detect_singing_regions_energy(vocals_path)

    def _detect_singing_regions_energy(
        self,
        vocals_path: str,
        frame_ms: int = 30,
        min_silence_gap_s: float = 1.5,
        min_region_s: float = 0.4,
    ) -> list[tuple[int, int]]:
        """RMS energy-based fallback when Silero VAD is unavailable."""
        try:
            with wave.open(vocals_path, 'rb') as wf:
                sr = wf.getframerate()
                n_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            dtype = np.int16 if sw == 2 else np.int32
            audio = np.frombuffer(raw, dtype=dtype).astype(np.float32)
            audio /= float(2 ** (8 * sw - 1))
            if n_ch > 1:
                audio = audio.reshape(-1, n_ch).mean(axis=1)
        except Exception:
            return []

        frame_size = int(sr * frame_ms / 1000)
        n_frames = len(audio) // frame_size
        if n_frames == 0:
            return []

        energy = np.array([
            np.sqrt(np.mean(audio[i * frame_size:(i + 1) * frame_size] ** 2))
            for i in range(n_frames)
        ])

        sorted_e = np.sort(energy)
        noise_floor = sorted_e[int(len(sorted_e) * 0.45)]
        threshold = max(0.015, noise_floor * 5.0)
        is_singing = energy > threshold

        min_gap_frames = int(min_silence_gap_s * 1000 / frame_ms)
        min_region_frames = int(min_region_s * 1000 / frame_ms)

        regions: list[tuple[int, int]] = []
        in_region = False
        start = 0
        gap_count = 0

        for i in range(len(is_singing)):
            if is_singing[i]:
                if not in_region:
                    start = i
                    in_region = True
                gap_count = 0
            else:
                if in_region:
                    gap_count += 1
                    if gap_count >= min_gap_frames:
                        end = i - gap_count
                        if end - start >= min_region_frames:
                            regions.append((start * frame_ms, end * frame_ms))
                        in_region = False
                        gap_count = 0

        if in_region:
            end = n_frames
            if end - start >= min_region_frames:
                regions.append((start * frame_ms, end * frame_ms))

        return regions

    @staticmethod
    def _get_audio_duration_ms(path: str) -> int:
        """Get audio file duration in ms."""
        try:
            with wave.open(path, 'rb') as wf:
                return int(wf.getnframes() / wf.getframerate() * 1000)
        except Exception:
            return 0


class VADTagger:
    """
    Converts raw lyrics to (VAD)-tagged format based on singing regions.

    Input:  ['你說呢 明知你不在還是會問', '空氣 卻不能代替你出聲']
    Output: ['(VAD)你說呢(VAD)明知你不在還是會問(VAD)',
             '(VAD)空氣(VAD)卻不能代替你出聲(VAD)']
    """

    def __init__(self, singing_regions: list[tuple[int, int]]):
        self.regions = singing_regions
        self._ready = False
        self._tagged_lines: list[str] = []
        self._sync_points: list[list[int]] = []

    def tag_lyrics(
        self,
        lines: list[str],
        lrc_anchors: list[tuple[int, str]] | None = None,
    ) -> list[str]:
        """
        Insert (VAD) markers at speech boundary positions.
        Uses LRC timestamps + singing regions to estimate boundaries.

        Returns tagged lines with (VAD) markers.
        """
        self._tagged_lines = []
        self._sync_points = []

        if not self.regions or not lines:
            for line in lines:
                tagged = f"(VAD){line}(VAD)"
                self._tagged_lines.append(tagged)
                self._sync_points.append([0, len(line)])
            self._ready = True
            return self._tagged_lines

        for i, line in enumerate(lines):
            line_anchor_ms = None
            if lrc_anchors and i < len(lrc_anchors):
                line_anchor_ms = lrc_anchors[i][0]

            tagged, sync = self._tag_single_line(line, line_anchor_ms)
            self._tagged_lines.append(tagged)
            self._sync_points.append(sync)

        self._ready = True
        return self._tagged_lines

    def _tag_single_line(
        self, line: str, anchor_ms: int | None
    ) -> tuple[str, list[int]]:
        """Tag a single line. Insert (VAD) at start, end, and natural breaks."""
        sync_points = [0]

        break_positions = []
        for j, ch in enumerate(line):
            if ch in ' \u3000,，、;；':
                break_positions.append(j)

        if not break_positions:
            return f"(VAD){line}(VAD)", [0, len(line)]

        if anchor_ms is not None and len(self.regions) > 0:
            est_dur_ms = len(line) * 150
            line_end_ms = anchor_ms + est_dur_ms

            gap_positions = []
            for reg_idx in range(len(self.regions) - 1):
                gap_start = self.regions[reg_idx][1]
                gap_end = self.regions[reg_idx + 1][0]
                if gap_start > anchor_ms and gap_end < line_end_ms:
                    gap_ratio = (gap_start - anchor_ms) / max(est_dur_ms, 1)
                    char_pos = int(gap_ratio * len(line))
                    best_break = min(break_positions, key=lambda b: abs(b - char_pos),
                                     default=None)
                    if best_break is not None:
                        gap_positions.append(best_break)

            if gap_positions:
                parts = []
                prev = 0
                for pos in sorted(set(gap_positions)):
                    if pos > prev:
                        parts.append(line[prev:pos])
                        sync_points.append(pos)
                    prev = pos
                parts.append(line[prev:])
                sync_points.append(len(line))
                tagged = "(VAD)" + "(VAD)".join(parts) + "(VAD)"
                return tagged, sync_points

        parts = []
        prev = 0
        for bp in break_positions[:2]:
            if bp > prev and bp < len(line) - 1:
                parts.append(line[prev:bp + 1])
                sync_points.append(bp + 1)
                prev = bp + 1
        parts.append(line[prev:])
        sync_points.append(len(line))
        tagged = "(VAD)" + "(VAD)".join(parts) + "(VAD)"
        return tagged, sync_points

    def is_ready(self) -> bool:
        return self._ready

    def get_tagged_lines(self) -> list[str]:
        return self._tagged_lines

    def get_sync_points(self) -> list[list[int]]:
        return self._sync_points


# ══════════════════════════════════════════════════════════════════════════════
# Backward-compatible exports
# ══════════════════════════════════════════════════════════════════════════════

# These are re-exported for backward compatibility with modules that
# previously imported them from lyrics_engine.py or Lyrics_binding.py
convert_to_traditional = TextNormalizer.s2t
normalize_for_compare = TextNormalizer.normalize_for_compare
clean_lyrics = TextNormalizer.clean_lyrics
align_anchors_to_cleaned = TextNormalizer.align_anchors_to_cleaned
