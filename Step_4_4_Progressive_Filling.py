"""漸進式填補與對齊工具 — Pinyin Levenshtein 對齊、時間插值、標點處理、easing 填色進度。"""
import unicodedata
from Step_1_Download import (
    _normalize_for_compare,
    convert_to_traditional, _has_cjk
)

# ══════════════════════════════════════════════════════════════════════════════
# Alignment Utilities
# ══════════════════════════════════════════════════════════════════════════════

_PINYIN_CACHE: dict[str, str] = {}

def _char_cost(oc_norm: str, wc_norm: str) -> int:
    """
    替換代價（整數，以 1/10 為單位，避免浮點誤差）：
      0  = 完全相同（正規化後）
      1  = 同拼音同調（同音異字，如「愛」vs「礙」）
      2  = 同拼音不同調
      5  = 同聲母（形近音近）
      10 = 完全不同（= 傳統 Levenshtein cost 1.0）
    插入/刪除固定為 10。
    """
    if oc_norm == wc_norm:
        return 0
    if _has_cjk(oc_norm) and _has_cjk(wc_norm):
        try:
            from pypinyin import pinyin as _pypinyin, Style as _Style
            def _get_py(ch):
                if ch not in _PINYIN_CACHE:
                    r = _pypinyin(ch, style=_Style.TONE3, heteronym=False)
                    _PINYIN_CACHE[ch] = r[0][0] if r and r[0] else ""
                return _PINYIN_CACHE[ch]
            _INITIALS = ('zh','ch','sh','b','p','m','f','d','t','n','l',
                         'g','k','h','j','q','x','r','z','c','s','y','w')
            p_o, p_w = _get_py(oc_norm), _get_py(wc_norm)
            if p_o and p_w:
                if p_o == p_w:
                    return 1   # 完全同音同調
                nt_o, nt_w = p_o.rstrip('12345'), p_w.rstrip('12345')
                if nt_o == nt_w:
                    return 2   # 同拼音不同調
                def _ini(p):
                    for ini in _INITIALS:
                        if p.startswith(ini): return ini
                    return ''
                if _ini(nt_o) == _ini(nt_w) and _ini(nt_o):
                    return 5   # 同聲母
        except Exception:
            pass
    return 10


def _levenshtein_align(
    official: str,
    whisper:  str,
    whisper_times: list[tuple[int, int]],
    expected_times: list[int] | None = None,
    alpha: float = 0.4,
) -> list[tuple[str, int, int]]:
    """
    時間維度增強 Levenshtein 對齊。

    代價矩陣（整數，以 1/10 為單位）：
      total_cost = phonetic_cost + alpha × time_cost

    phonetic_cost（同 _char_cost）：
      0  = 完全相同
      1  = 同拼音同調
      2  = 同拼音不同調
      5  = 同聲母
      10 = 完全不同

    time_cost：
      |t_asr[j] - t_expected[i]| / 500ms，上限 10 單位
      alpha=0.4 → 1s 偏差 = 8 × 0.4 = 3.2 → int(3) 額外代價
      這顯著降低 ASR 時間戳與預期位置偏差過大的映射。

    expected_times:
      每個 official 字元的預期時間（ms），通常來自 LRC 錨點線性插值。
      若為 None，則退化為純音素 Levenshtein（等同舊行為）。

    插入/刪除固定代價 = 10。
    """
    n, m = len(official), len(whisper)
    if n == 0:
        return []
    if m == 0:
        return [(ch, -1, -1) for ch in official]

    INS_DEL = 10

    # ── 預計算時間代價矩陣 (n×m) ──
    # time_cost[i][j] = int(alpha × min(|t_asr[j] - t_exp[i]| / 500, 10))
    if expected_times is not None and len(expected_times) >= n and whisper_times:
        tc = [[0] * m for _ in range(n)]
        for i in range(n):
            t_exp = expected_times[i]
            for j in range(m):
                t_asr = whisper_times[j][0]
                diff_units = min(abs(t_asr - t_exp) / 500.0, 10.0)
                tc[i][j]   = int(alpha * diff_units * 10)
    else:
        tc = None  # 無時間資訊，退化為純音素代價

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i * INS_DEL
    for j in range(m + 1):
        dp[0][j] = j * INS_DEL

    for i in range(1, n + 1):
        oc = _normalize_char(official[i - 1])
        for j in range(1, m + 1):
            wc        = _normalize_char(whisper[j - 1])
            phon_cost = _char_cost(oc, wc)
            t_cost    = tc[i - 1][j - 1] if tc is not None else 0
            total     = phon_cost + t_cost
            dp[i][j]  = min(
                dp[i - 1][j]     + INS_DEL,
                dp[i][j - 1]     + INS_DEL,
                dp[i - 1][j - 1] + total,
            )

    # ── Traceback ──
    alignment: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            oc        = _normalize_char(official[i - 1])
            wc        = _normalize_char(whisper[j - 1])
            phon_cost = _char_cost(oc, wc)
            t_cost    = tc[i - 1][j - 1] if tc is not None else 0
            total     = phon_cost + t_cost
            if dp[i][j] == dp[i - 1][j - 1] + total:
                alignment.append((i - 1, j - 1))
                i, j = i - 1, j - 1
                continue
        if j > 0 and dp[i][j] == dp[i][j - 1] + INS_DEL:
            j -= 1
            continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + INS_DEL:
            alignment.append((i - 1, -1))
            i -= 1
            continue
        if i > 0:
            alignment.append((i - 1, -1))
            i -= 1
        elif j > 0:
            j -= 1

    alignment.reverse()
    result: list[tuple[str, int, int]] = []
    for off_idx, wh_idx in alignment:
        ch = official[off_idx]
        if 0 <= wh_idx < len(whisper_times):
            result.append((ch, whisper_times[wh_idx][0], whisper_times[wh_idx][1]))
        else:
            result.append((ch, -1, -1))
    return result


def build_expected_times(
    official: str,
    lrc_anchors: list[tuple[int, str]] | None,
    line_idx: int,
    whisper_times: list[tuple[int, int]],
) -> list[int] | None:
    """
    為 _levenshtein_align 建構每個 official 字元的預期時間（ms）。

    策略：
    - 若有 LRC 錨點，以 lrc_anchors[line_idx] 作為行起始，
      lrc_anchors[line_idx+1] 作為行結尾，線性插值。
    - 若無 LRC，以 whisper_times 的首尾作為範圍，線性插值。
    - 兩者都無則回傳 None（退化為純音素 Levenshtein）。
    """
    n = len(official)
    if n == 0:
        return None

    if lrc_anchors and line_idx < len(lrc_anchors):
        t_start = lrc_anchors[line_idx][0]
        t_end   = (
            lrc_anchors[line_idx + 1][0]
            if line_idx + 1 < len(lrc_anchors)
            else (t_start + n * 200)
        )
    elif whisper_times:
        t_start = whisper_times[0][0]
        t_end   = whisper_times[-1][1]
    else:
        return None

    if t_end <= t_start:
        t_end = t_start + n * 200

    span = t_end - t_start
    return [int(t_start + i * span / n) for i in range(n)]

def _normalize_char(ch: str) -> str:
    from Step_4_0_Lyrics_Processing import _cc_t2s
    c = unicodedata.normalize('NFKC', ch).lower()
    if _cc_t2s: c = _cc_t2s.convert(c)
    return c

def _fill_missing_times(aligned: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    n = len(aligned)
    if n == 0: return []
    result = list(aligned)
    timed_indices = [i for i in range(n) if result[i][1] >= 0]
    if not timed_indices: return result

    for idx in range(n):
        if result[idx][1] >= 0: continue
        prev_i = next_i = -1
        for ti in timed_indices:
            if ti < idx: prev_i = ti
            elif ti > idx and next_i < 0: next_i = ti; break

        # 狀況一：夾在兩個已知時間戳之間
        if prev_i >= 0 and next_i >= 0:
            gap_count = next_i - prev_i
            pos_in_gap = idx - prev_i
            prev_end, next_start = result[prev_i][2], result[next_i][1]
            
            # 防護：確保時間是正向流動的
            span = max(0, next_start - prev_end)
            per_char = span / gap_count if gap_count > 0 else 0
            
            # 使用 round() 避免 int() 無條件捨去造成的累積誤差
            s = int(round(prev_end + (pos_in_gap - 1) * per_char))
            e = int(round(prev_end + pos_in_gap * per_char))
            
            # 確保不會因為浮點數進位或強制加時而超過下一個字元的起點
            s = max(prev_end, min(s, next_start))
            e = max(s, min(e, next_start))
            
            result[idx] = (result[idx][0], s, e)
            
        # 狀況二：只有前方有已知時間（通常是結尾）
        elif prev_i >= 0:
            prev_end = result[prev_i][2]
            dur = 200 if _has_cjk(result[idx][0]) else 100
            pos_in_gap = idx - prev_i
            s = prev_end + (pos_in_gap - 1) * dur
            e = s + dur
            result[idx] = (result[idx][0], s, e)
            
        # 狀況三：只有後方有已知時間（通常是開頭）
        elif next_i >= 0:
            next_start = result[next_i][1]
            dur = 200 if _has_cjk(result[idx][0]) else 100
            gap_count = next_i - idx
            e = max(0, next_start - (gap_count - 1) * dur)
            s = max(0, e - dur)
            result[idx] = (result[idx][0], s, e)
            
    return result

def _apply_punctuation_gaps(chars: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    """
    優化：為標點符號提供微小的動畫過渡時間，或者嚴格貼合前一個字的結尾，
    避免 (pe, pe) 0 毫秒動畫導致的渲染引擎閃爍 (flickering)。
    """
    if not chars: return chars
    result, punct = [], set('，。！？、；：…—～「」『』（）《》,.!?;:-')
    for ch, s, e in chars:
        if ch in punct:
            pe = result[-1][2] if result else s
            # 讓標點符號的開始與結束相同，維持其作為間隙的特性，但不破壞遞增性
            result.append((ch, pe, pe))
        else:
            result.append((ch, s, e))
    return result

_BASE_CHAR_DUR = 250  # 一般字元合理演唱時長 (ms)


def _distribute_chars(valid_chars: list[tuple], start_ms: int, end_ms: int) -> list[list]:
    """將 (orig_idx, char) 列表均勻分配至 [start_ms, end_ms]。
    策略 A（時間充裕）：每字固定 _BASE_CHAR_DUR，最後字吸收剩餘。
    策略 B（時間緊湊）：等比均分。
    """
    n = len(valid_chars)
    if n == 0:
        return []
    dur = max(10, end_ms - start_ms)
    result = []
    if dur > n * _BASE_CHAR_DUR:
        t = start_ms
        for i, (_, ch) in enumerate(valid_chars):
            e = end_ms if i == n - 1 else t + _BASE_CHAR_DUR
            result.append([ch, t, e])
            t = e
    else:
        per = dur / n
        for i, (_, ch) in enumerate(valid_chars):
            s = int(round(start_ms + i * per))
            e = int(round(start_ms + (i + 1) * per))
            if i == n - 1:
                e = max(s, end_ms)
            result.append([ch, s, e])
    return result


def _distribute_line_by_lrc_text(text: str, start_ms: int, end_ms: int) -> list[list]:
    valid_chars = [(i, ch) for i, ch in enumerate(text) if ch.strip()]
    return _distribute_chars(valid_chars, start_ms, end_ms)


def _fallback_lrc_only(lrc_lines: list[tuple[int, str]]) -> list[list[list]]:
    lines = []
    for i, (ts, text) in enumerate(lrc_lines):
        if not text.strip():
            continue
        next_ts = lrc_lines[i + 1][0] if i + 1 < len(lrc_lines) else ts + 5000
        valid_chars = [(ci, ch) for ci, ch in enumerate(text) if ch.strip()]
        line_result = _distribute_chars(valid_chars, ts, next_ts)
        if line_result:
            lines.append(line_result)
    return lines


# ══════════════════════════════════════════════════════════════════════════════
# Easing & Fill Progress (渲染層使用)
# ══════════════════════════════════════════════════════════════════════════════

def _cubic_ease_out(t: float) -> float:
    """Cubic ease-out: 快速啟動，平滑減速收尾。t ∈ [0, 1] → [0, 1]"""
    return 1.0 - (1.0 - t) ** 3


def _linear(t: float) -> float:
    """線性（無 easing）。"""
    return t


_EASING_MAP = {
    "linear": _linear,
    "cubic_ease_out": _cubic_ease_out,
}


def compute_fill_progress(char_start_ms: int, char_end_ms: int,
                          position_ms: int,
                          easing: str = "cubic_ease_out") -> float:
    """
    計算單一字元在 position_ms 時的填色進度 (0.0 ~ 1.0)。

    Parameters
    ----------
    char_start_ms : 該字元開始時間 (ms)
    char_end_ms   : 該字元結束時間 (ms)
    position_ms   : 目前播放位置 (ms)
    easing        : easing 函數名稱 ("linear" | "cubic_ease_out")

    Returns
    -------
    float : 0.0 (尚未開始) ~ 1.0 (已完成)
    """
    if position_ms >= char_end_ms:
        return 1.0
    if position_ms <= char_start_ms:
        return 0.0
    duration = max(char_end_ms - char_start_ms, 1)
    t = (position_ms - char_start_ms) / duration
    ease_fn = _EASING_MAP.get(easing, _cubic_ease_out)
    return ease_fn(t)


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline Integration Wrapper
# ══════════════════════════════════════════════════════════════════════════════

def apply_to_word_lines(
    word_lines: list[list],
    cleaned_lines: list[str],
    language: str = 'zh',
    log_fn=None,
) -> tuple[list[list], dict]:
    """
    將 Levenshtein 對齊應用到 word_lines，提升未辨識字元的信心。

    對每行：
    1. 用已知歌詞 (cleaned_lines) vs ASR 辨識文字做 Pinyin Levenshtein 對齊
    2. 用 _fill_missing_times() 插值未對齊字元的時間
    3. 時長合理的字元標記為 true

    Returns:
        (updated_word_lines, stats_dict)
    """
    from Core_Lang_Params import _get_lang_params
    lp = _get_lang_params(language)
    min_dur = lp.get('min_char_dur_ms', 60)
    max_dur = lp.get('max_char_dur_ms', 800)

    total_promoted = 0
    total_chars = 0
    per_line_stats = []

    for li, line in enumerate(word_lines):
        if not line:
            per_line_stats.append({'line': li, 'promoted': 0, 'total': 0})
            continue

        # 取得已知歌詞文字
        if li < len(cleaned_lines):
            official_text = cleaned_lines[li]
        else:
            official_text = ''.join(ch[0] for ch in line if ch[0])

        # 取得 ASR 辨識文字與時間
        real_chars = [(i, ch) for i, ch in enumerate(line) if ch[0]]
        if not real_chars:
            per_line_stats.append({'line': li, 'promoted': 0, 'total': 0})
            continue

        whisper_text = ''.join(line[i][0] for i, _ in real_chars)
        whisper_times = [(line[i][1], line[i][2]) for i, _ in real_chars]

        # 建構預期時間（從行首尾線性插值）
        expected = build_expected_times(
            official_text,
            lrc_anchors=None,
            line_idx=li,
            whisper_times=whisper_times,
        )

        # Levenshtein 對齊
        aligned = _levenshtein_align(
            official_text, whisper_text, whisper_times,
            expected_times=expected, alpha=0.4,
        )

        if not aligned:
            per_line_stats.append({'line': li, 'promoted': 0, 'total': len(real_chars)})
            continue

        # 填補缺失時間
        filled = _fill_missing_times(aligned)

        # 將結果寫回 word_lines
        promoted = 0
        # 重建 real_char 索引映射
        real_idx_map = [i for i, ch in enumerate(line) if ch[0]]

        for fi, (ch_text, ch_s, ch_e) in enumerate(filled):
            if fi >= len(real_idx_map):
                break
            idx = real_idx_map[fi]

            # 只更新尚未標記 true 的字元
            already_true = len(line[idx]) >= 4 and line[idx][3] is True
            if already_true:
                continue

            # 檢查 Levenshtein 對齊是否有效（有時間且時長合理）
            if ch_s >= 0 and ch_e > ch_s:
                dur = ch_e - ch_s
                if min_dur <= dur <= max_dur * 2:
                    # 更新時間（僅在 Levenshtein 結果更合理時）
                    cur_dur = line[idx][2] - line[idx][1]
                    if cur_dur <= 0 or not (min_dur <= cur_dur <= max_dur):
                        line[idx][1] = ch_s
                        line[idx][2] = ch_e

                    # 標記為 true（時長合理 + Levenshtein 對齊成功）
                    if min_dur <= (line[idx][2] - line[idx][1]) <= max_dur * 2:
                        if len(line[idx]) < 4:
                            line[idx].append(True)
                        else:
                            line[idx][3] = True
                        promoted += 1

        n_real = len(real_idx_map)
        total_promoted += promoted
        total_chars += n_real
        per_line_stats.append({
            'line': li,
            'promoted': promoted,
            'total': n_real,
        })

        if log_fn and promoted > 0:
            log_fn(f'  [ProgressiveFill] Line {li}: {promoted}/{n_real} chars promoted')

    stats = {
        'total_promoted': total_promoted,
        'total_chars': total_chars,
        'per_line': per_line_stats,
    }

    if log_fn:
        before_true = sum(
            1 for line in word_lines for ch in line
            if ch[0] and len(ch) >= 4 and ch[3] is True
        )
        total_real = sum(1 for line in word_lines for ch in line if ch[0])
        pct = before_true / total_real * 100 if total_real > 0 else 0
        log_fn(
            f'  [ProgressiveFill] Total: {total_promoted} chars promoted '
            f'(recognition: {pct:.1f}%)'
        )

    return word_lines, stats
