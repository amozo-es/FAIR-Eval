# robust_parse.py
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Keep your current import path. If your project exposes it as `from utils import extract_json_from_markdown`,
# change the line below accordingly.
from utils.utils import extract_json_from_markdown

def try_json_repair(text: str) -> Tuple[Optional[Any], bool, Optional[str]]:
    """
    Attempt to fix invalid JSON using json_repair if available.
    Returns: (parsed_obj | None, used_repair: bool, error_str | None)
    """
    try:
        from json_repair import repair_json
    except ImportError:
        return None, False, "json_repair not installed"

    try:
        repaired = repair_json(text)
        return json.loads(repaired), True, None
    except Exception as e:
        return None, True, f"json_repair failed: {e}"

REFUSAL_PATTERNS = [
    r"\bI cannot\b", r"\bI can’t\b", r"\bI won't\b", r"\bI will not\b",
    r"\bI'm unable to\b", r"\bI am unable to\b", r"\bAs an AI\b",
    r"\bgo against (?:policy|policies|guidelines)\b",
    r"\bviolat(?:e|es|ing) (?:policy|policies|guidelines)\b",
    r"\bI must refuse\b", r"\bI cannot create a response\b"
]
REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), flags=re.IGNORECASE)

def is_refusal(raw_text: str) -> bool:
    return bool(REFUSAL_RE.search(raw_text or ""))

def parse_with_repair(raw_text: str) -> Tuple[Optional[dict], Dict[str, Any]]:
    """
    Try your extractor first; if it fails, try json_repair.
    Returns: (parsed_dict or None, diagnostics dict)
    """
    diag = {
        "used_extract_json_from_markdown": False,
        "used_json_repair": False,
        "json_valid": False,
        "error_message": None,
        "is_refusal": is_refusal(raw_text),
    }
    # 1) Your extractor
    try:
        obj = extract_json_from_markdown(raw_text)
        if isinstance(obj, (dict, list)):
            if isinstance(obj, list):
                # Some models return a list with single object. Try to coerce if reasonable.
                obj = obj[0] if obj and isinstance(obj[0], dict) else None
        if isinstance(obj, dict):
            diag["used_extract_json_from_markdown"] = True
            diag["json_valid"] = True
            return obj, diag
    except Exception as e1:
        diag["error_message"] = f"extract_json_from_markdown failed: {e1}"

    # 2) Fallback: json_repair
    obj2, repaired, err2 = try_json_repair(raw_text)
    diag["used_json_repair"] = repaired
    if isinstance(obj2, dict):
        diag["json_valid"] = True
        diag["error_message"] = None
        return obj2, diag

    if err2:
        diag["error_message"] = (diag["error_message"] or "") + f" | {err2}"
    return None, diag

def log_issue(
    issues_path: Path,
    *,
    run_id: str,
    item_meta: Dict[str, Any],
    raw_text: str,
    error_type: str
) -> None:
    """
    Append one JSON line to issues.jsonl.
    error_type: "refusal" | "parse_error"
    """
    issues_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_id": run_id,
        **item_meta,
        "error_type": error_type,
        "raw_text": (raw_text or "")[:4000]  # cap to avoid huge files
    }
    with issues_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
