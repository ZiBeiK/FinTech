import hashlib
import json
from pathlib import Path

PUBLIC_KEYS = ("id", "question", "context", "evidence", "question_type")
ROOT = Path(__file__).resolve().parents[1]


def public_sample(sample: dict) -> dict:
    missing = [key for key in PUBLIC_KEYS if key not in sample]
    if missing:
        raise KeyError(f"样本缺少公开字段 {missing}")
    return {key: sample[key] for key in PUBLIC_KEYS}


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            raise ValueError(f"{path}:{line_no} 是空行")
        rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()


def config_hash(*parts: str) -> str:
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    payload = {"config": config, "parts": parts}
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()[:16]
