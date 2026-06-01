"""Per-rep CSV export and history loader. SRS F-09 / FR-09.1 - FR-09.3."""

from datetime import datetime
from pathlib import Path

import pandas as pd


class SessionLogger:
    """Buffers per-rep records in memory; writes a CSV at session end."""

    def __init__(self, cfg: dict):
        self.cfg = cfg["session"]
        self.columns = list(self.cfg["csv_columns"])
        self.log_dir = Path(self.cfg["log_dir"])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._rows = []
        self._session_start = datetime.now()

    def log_rep(self, exercise: str, rep_number: int, primary_angle,
                violations, accuracy: float) -> None:
        self._rows.append({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "exercise": exercise,
            "rep_number": rep_number,
            "primary_angle": round(float(primary_angle), 2) if primary_angle is not None else None,
            "violations": ";".join(violations) if violations else "",
            "accuracy": round(float(accuracy), 2),
        })

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self._rows, columns=self.columns)

    def save(self, exercise: str):
        if not self._rows:
            return None
        stamp = self._session_start.strftime("%Y%m%d_%H%M%S")
        path = self.log_dir / f"session_{exercise}_{stamp}.csv"
        self.to_dataframe().to_csv(path, index=False)
        return path

    def load_history(self) -> pd.DataFrame:
        files = sorted(self.log_dir.glob("session_*.csv"))
        if not files:
            return pd.DataFrame(columns=self.columns)
        frames = []
        for f in files:
            try:
                frames.append(pd.read_csv(f))
            except Exception:
                continue
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=self.columns)

    def reset(self) -> None:
        self._rows.clear()
        self._session_start = datetime.now()
