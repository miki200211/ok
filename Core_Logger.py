"""分步驟結構化日誌 — StepLogger。

每個步驟各自建立 StepLogger(song_name, step)，
寫出到 log/<safe_song_name>/<step>/<filename>.json。
"""
import os
import re
import datetime
from typing import Callable


def _safe_name(name: str) -> str:
    return re.sub(r'[\\/*?:"<>|]', "_", name)


class StepLogger:
    """每步驟一個 logger 實例，負責寫出結構化 JSON 與即時 callback。

    參數
    ----
    song_name       : 歌曲名稱（自動安全化為目錄名）
    step            : 步驟目錄名，例如 "Step_1" / "Core" / "UI" / "Playback"
    status_callback : 同時轉發 log(msg) 到 UI 的回呼函式（可為 None）
    base_dir        : log 根目錄（預設 "log"）
    """

    def __init__(
        self,
        song_name: str,
        step: str,
        status_callback: Callable[[str], None] | None = None,
        base_dir: str = "log",
    ):
        self._callback = status_callback or (lambda _: None)
        safe = _safe_name(song_name)
        self._step_dir = os.path.join(base_dir, safe, step)
        os.makedirs(self._step_dir, exist_ok=True)
        self._messages: list[dict] = []

    # ── Public API ────────────────────────────────────────────────

    def log(self, msg: str) -> None:
        """記錄訊息：累積到 _messages 並轉發 status_callback。"""
        self._messages.append({
            "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "message": msg,
        })
        self._callback(msg)

    def save(self, data, filename: str) -> str:
        """將 data 寫成 <step_dir>/<filename>.json，回傳完整路徑。"""
        from Core_Backend import save_compact_json  # lazy import，避免循環
        path = os.path.join(self._step_dir, f"{filename}.json")
        try:
            save_compact_json(data, path)
        except Exception as e:
            self._callback(f"[Logger Warning] 無法寫出 {path}: {e}")
        return path

    def save_messages(self, filename: str = "messages") -> str:
        """將累積訊息列表寫成 JSON，並清空 buffer，回傳路徑。"""
        path = self.save(self._messages, filename)
        self._messages.clear()
        return path

    # ── Properties ────────────────────────────────────────────────

    @property
    def step_dir(self) -> str:
        return self._step_dir

    @property
    def callback(self) -> Callable[[str], None]:
        """讓子引擎可直接取得 callback 函式作為 status_callback 傳入。"""
        return self._callback
