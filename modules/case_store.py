"""
Lightweight local JSON store for de-identified clinical case history.
Allows doctors to review recent patients, reopen prior cases, and compute
follow-up biomarker deltas.
"""
import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_STORE_PATH = Path(__file__).resolve().parent.parent / "data" / "case_history.json"


def load_cases(store_path: Path = DEFAULT_STORE_PATH) -> List[Dict[str, Any]]:
    if not store_path.exists():
        return []
    try:
        data = json.loads(store_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_case(
    patient_meta: Dict[str, Any],
    modality: str,
    img_findings: Dict[str, Any],
    biomarkers: List[Dict[str, Any]],
    fusion_result: Dict[str, Any],
    report_text: str = "",
    store_path: Path = DEFAULT_STORE_PATH,
    max_cases: int = 25,
) -> Dict[str, Any]:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    cases = load_cases(store_path)

    entry = {
        "id": f"case-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "patient_meta": dict(patient_meta),
        "modality": modality,
        "primary_finding": img_findings.get("primary_finding", "N/A"),
        "primary_confidence": img_findings.get("primary_confidence", 0.0),
        "triage_level": fusion_result.get("triage_level", "N/A"),
        "triage_score": fusion_result.get("triage_score", 0),
        "triage_color": fusion_result.get("triage_color", "#0d9488"),
        "biomarkers": [
            {"key": b["key"], "name": b["name"], "value": b["value"], "unit": b["unit"], "status": b["status"]}
            for b in biomarkers
        ],
        "report_text": report_text[:4000],
    }

    cases.insert(0, entry)
    cases = cases[:max_cases]
    store_path.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    return entry


def find_previous_for_patient(
    patient_id: str,
    exclude_id: Optional[str] = None,
    store_path: Path = DEFAULT_STORE_PATH,
) -> Optional[Dict[str, Any]]:
    pid = (patient_id or "").strip().lower()
    if not pid or pid in ("de-identified", "pt-001", "n/a"):
        return None
    for c in load_cases(store_path):
        if exclude_id and c.get("id") == exclude_id:
            continue
        c_pid = str(c.get("patient_meta", {}).get("patient_id", "")).strip().lower()
        if c_pid == pid:
            return c
    return None


def compute_lab_deltas(
    current_biomarkers: List[Dict[str, Any]],
    previous_biomarkers: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    prev_map = {b["key"]: b for b in previous_biomarkers}
    deltas = []
    for cur in current_biomarkers:
        prev = prev_map.get(cur["key"])
        if prev is not None:
            diff = round(float(cur["value"]) - float(prev["value"]), 2)
            trend = "↑" if diff > 0 else ("↓" if diff < 0 else "→")
            deltas.append({
                "Biomarker": cur["name"],
                "Previous": f"{prev['value']} {cur['unit']}",
                "Current": f"{cur['value']} {cur['unit']}",
                "Change": f"{trend} {diff:+.2f}",
                "Current Status": cur["status"],
            })
    return deltas


def clear_cases(store_path: Path = DEFAULT_STORE_PATH) -> None:
    if store_path.exists():
        store_path.unlink()
