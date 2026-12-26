"""
Benchmark / Evaluation script for the sample datasets in sample_data/.

Evaluates:
  1. sample_data/real_xrays/ against labels.json
  2. sample_data/skin_lesions/ against predictions_reference.csv

Usage:
    python scripts/evaluate_samples.py
    python scripts/evaluate_samples.py --pretrained
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.image_analyzer import MedicalImageAnalyzer  # noqa: E402


def _label_matches(pred_label: str, nih_labels: list) -> bool:
    pred_l = pred_label.lower()
    for nih in nih_labels:
        n = nih.lower()
        if n == "no finding" and "normal" in pred_l:
            return True
        if n in pred_l or any(tok in pred_l for tok in n.split() if len(tok) > 4):
            return True
        if n == "consolidation" and "pneumonia" in pred_l:
            return True
    return False


def evaluate_xrays(analyzer: MedicalImageAnalyzer, use_pretrained: bool = False) -> dict:
    xray_dir = ROOT / "sample_data" / "real_xrays"
    labels_path = xray_dir / "labels.json"
    if not labels_path.exists():
        print("[X-Ray] labels.json not found.")
        return {}

    records = json.loads(labels_path.read_text(encoding="utf-8"))
    top1_hits = 0
    top3_hits = 0
    total = 0

    print(f"\n=== Real Chest X-Ray Evaluation (pretrained={use_pretrained}) ===")
    for rec in records:
        img_path = xray_dir / rec["file"]
        if not img_path.exists():
            continue
        img_rgb = np.array(Image.open(img_path).convert("RGB"))
        res = analyzer.classify_image_pathology(img_rgb, "chest_xray", use_pretrained=use_pretrained)
        preds = res.get("all_predictions", [])
        top1 = preds[0]["condition"] if preds else "None"
        top3 = [p["condition"] for p in preds[:3]]

        hit1 = _label_matches(top1, rec["nih_labels"])
        hit3 = any(_label_matches(p, rec["nih_labels"]) for p in top3)
        top1_hits += int(hit1)
        top3_hits += int(hit3)
        total += 1

        status = "HIT" if hit1 else ("TOP3" if hit3 else "MISS")
        print(f"  [{status:4s}] {rec['file']:32s} | truth={rec['nih_labels']} | pred={top1} ({preds[0]['confidence'] if preds else 0}%)")

    acc1 = (top1_hits / total * 100.0) if total else 0.0
    acc3 = (top3_hits / total * 100.0) if total else 0.0
    print(f"Summary: Top-1 = {top1_hits}/{total} ({acc1:.1f}%), Top-3 = {top3_hits}/{total} ({acc3:.1f}%)")
    return {"total": total, "top1_hits": top1_hits, "top3_hits": top3_hits, "top1_acc": acc1, "top3_acc": acc3}


def evaluate_skin(analyzer: MedicalImageAnalyzer, use_pretrained: bool = False) -> dict:
    skin_dir = ROOT / "sample_data" / "skin_lesions"
    ref_path = skin_dir / "predictions_reference.csv"
    if not ref_path.exists():
        print("[Skin] predictions_reference.csv not found.")
        return {}

    hits = 0
    total = 0
    print(f"\n=== Skin Lesion Evaluation (pretrained={use_pretrained}) ===")
    with ref_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = skin_dir / row["file"]
            if not img_path.exists():
                continue
            img_rgb = np.array(Image.open(img_path).convert("RGB"))
            res = analyzer.classify_image_pathology(img_rgb, "skin_dermoscopy", use_pretrained=use_pretrained)
            preds = res.get("all_predictions", [])
            top1 = preds[0]["condition"] if preds else "None"
            match = top1.lower() == row["top_prediction"].lower()
            hits += int(match)
            total += 1
            print(f"  [{'MATCH' if match else 'DIFF ':5s}] {row['file']:14s} | ref={row['top_prediction']:26s} | pred={top1}")

    acc = (hits / total * 100.0) if total else 0.0
    print(f"Summary: Agreement with reference = {hits}/{total} ({acc:.1f}%)")
    return {"total": total, "hits": hits, "agreement_pct": acc}


def main():
    parser = argparse.ArgumentParser(description="Evaluate image analyzer on sample_data.")
    parser.add_argument("--pretrained", action="store_true", help="Use pretrained models (downloads weights if needed).")
    args = parser.parse_args()

    analyzer = MedicalImageAnalyzer()
    evaluate_xrays(analyzer, use_pretrained=args.pretrained)
    evaluate_skin(analyzer, use_pretrained=args.pretrained)


if __name__ == "__main__":
    main()
