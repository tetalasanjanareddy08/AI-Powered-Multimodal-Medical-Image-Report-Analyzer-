import re
import io
import os
import pandas as pd
from typing import Dict, List, Any, Optional
from modules.constants import (
    LAB_REFERENCE_RANGES,
    SEX_SPECIFIC_REFERENCE_RANGES,
    UNIT_CONVERSIONS_TO_STANDARD,
)

# Try importing parsing packages safely
try:
    import pypdf
except ImportError:
    pypdf = None

try:
    import docx
except ImportError:
    docx = None

try:
    import pytesseract
    from PIL import Image
except ImportError:
    pytesseract = None

class MedicalReportParser:
    """
    Parses and extracts structured lab biomarkers from PDF, DOCX, XLSX, CSV, Text, and OCR Images.
    Computes anomaly classifications, reference interval comparisons, and severity scorings.
    """

    def __init__(self, tesseract_cmd: Optional[str] = None):
        if tesseract_cmd and pytesseract:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    def extract_text_from_file(self, uploaded_file) -> str:
        """
        Extracts raw text from various file formats.
        """
        filename = getattr(uploaded_file, "name", "document.txt").lower()
        file_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
        
# 1. Plain Text / Markdown
        if filename.endswith((".txt", ".md", ".log")):
            try:
                return file_bytes.decode("utf-8")
            except Exception:
                return file_bytes.decode("latin-1", errors="ignore")

# 2. PDF Document
        elif filename.endswith(".pdf"):
            if pypdf is None:
                return "Error: pypdf is not installed."
            try:
                pdf_reader = pypdf.PdfReader(io.BytesIO(file_bytes))
                text_pages = [page.extract_text() or ""for page in pdf_reader.pages]
                return "\n\n".join(text_pages)
            except Exception as e:
                return f"Error reading PDF: {str(e)}"

# 3. Word Document (DOCX)
        elif filename.endswith(".docx"):
            if docx is None:
                return "Error: python-docx is not installed."
            try:
                doc = docx.Document(io.BytesIO(file_bytes))
                paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
# Also extract table text
                for table in doc.tables:
                    for row in table.rows:
                        row_text = "| ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                        if row_text:
                            paragraphs.append(row_text)
                return "\n".join(paragraphs)
            except Exception as e:
                return f"Error reading DOCX: {str(e)}"

# 4. Excel Spreadsheet (XLSX, XLS)
        elif filename.endswith((".xlsx", ".xls")):
            try:
                df_dict = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None)
                all_text = []
                for sheet_name, df in df_dict.items():
                    all_text.append(f"--- Sheet: {sheet_name} ---")
                    all_text.append(df.to_string(index=False))
                return "\n".join(all_text)
            except Exception as e:
                return f"Error reading Excel file: {str(e)}"

# 5. CSV Document
        elif filename.endswith(".csv"):
            try:
                df = pd.read_csv(io.BytesIO(file_bytes))
                return df.to_string(index=False)
            except Exception as e:
                return f"Error reading CSV file: {str(e)}"

# 6. Image Report (OCR via pytesseract)
        elif filename.endswith((".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp")):
            if pytesseract is None:
                return "OCR Error: pytesseract not installed."
            try:
                img = Image.open(io.BytesIO(file_bytes))
                text = pytesseract.image_to_string(img)
                if not text.strip():
                    return "OCR Notice: No readable text detected in image."
                return text
            except Exception as e:
                return f"OCR Note: Tesseract OCR engine not accessible ({str(e)}). Please ensure Tesseract is installed on your OS if running image-to-text OCR."

        return "Unsupported document format."

    @staticmethod
    def _get_reference_bounds(key: str, gender: Optional[str] = None) -> tuple:
        ref_info = LAB_REFERENCE_RANGES[key]
        min_val, max_val = ref_info["min"], ref_info["max"]
        if gender and key in SEX_SPECIFIC_REFERENCE_RANGES:
            g = str(gender).strip().lower()
            if g.startswith("m") and "male" in SEX_SPECIFIC_REFERENCE_RANGES[key]:
                min_val, max_val = SEX_SPECIFIC_REFERENCE_RANGES[key]["male"]
            elif g.startswith("f") and "female" in SEX_SPECIFIC_REFERENCE_RANGES[key]:
                min_val, max_val = SEX_SPECIFIC_REFERENCE_RANGES[key]["female"]
        return float(min_val), float(max_val)

    @staticmethod
    def _normalize_unit(key: str, value: float, trailing_text: str) -> tuple:
        """
        Checks trailing text right after a matched number for alternate units (e.g. mmol/L, umol/L, g/L)
        and converts to the standard reference unit if known.
        Returns (normalized_value, original_value, detected_unit, was_converted).
        """
        conversions = UNIT_CONVERSIONS_TO_STANDARD.get(key)
        if not conversions or not trailing_text:
            return value, value, None, False

        snippet = trailing_text.lower()[:24]
        for alt_unit, factor in conversions.items():
            if alt_unit in snippet:
                return round(value * factor, 2), value, alt_unit, True
        return value, value, None, False

    def extract_lab_biomarkers(self, raw_text: str, gender: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Parses biomarker numerical values, normalizes common alternate units (e.g., mmol/L -> mg/dL),
        and compares with clinical (optionally sex-specific) reference ranges.
        """
        extracted = []
        text_lower = raw_text.lower()
        
# Regex mappings for clinical test parameters
        regex_patterns = {
            "hemoglobin": [r"\b(hemoglobin|hgb|hb)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "wbc": [r"\b(wbc|white blood cell[s]?|leukocyte[s]?)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "rbc": [r"\b(rbc|red blood cell[s]?|erythrocyte[s]?)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "platelets": [r"\b(platelet[s]?|plt)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "hematocrit": [r"\b(hematocrit|hct)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "glucose": [r"\b(fasting glucose|glucose|blood sugar|fbs)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "hba1c": [r"\b(hba1c|glycated hemoglobin|a1c)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "creatinine": [r"\b(serum creatinine|creatinine|creat)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "bun": [r"\b(blood urea nitrogen|bun|urea)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "egfr": [r"\b(egfr|gfr)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "sodium": [r"\b(sodium|na\+?)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "potassium": [r"\b(potassium|k\+?)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "calcium": [r"\b(calcium|ca\+?)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "alt": [r"\b(alt|sgpt|alanine aminotransferase)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "ast": [r"\b(ast|sgot|aspartate aminotransferase)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "alp": [r"\b(alp|alkaline phosphatase)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "bilirubin_total": [r"\b(total bilirubin|bilirubin total|t\.? bilirubin)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "albumin": [r"\b(albumin|serum albumin)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "total_cholesterol": [r"\b(total cholesterol|cholesterol total|serum cholesterol)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "ldl": [r"\b(ldl cholesterol|ldl-c|ldl)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "hdl": [r"\b(hdl cholesterol|hdl-c|hdl)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "triglycerides": [r"\b(triglycerides|triglyceride|tg)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "crp": [r"\b(c-reactive protein|crp|hs-crp)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "esr": [r"\b(erythrocyte sedimentation rate|esr|sed rate)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "troponin_i": [r"\b(troponin i|troponin-i|trop i)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "d_dimer": [r"\b(d-dimer|d dimer)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"],
            "tsh": [r"\b(thyroid stimulating hormone|tsh)\b\s*[:=\-]?\s*([0-9]+\.?[0-9]*)"]
        }

        matched_keys = set()

        for key, patterns in regex_patterns.items():
            ref_info = LAB_REFERENCE_RANGES[key]
            ref_min, ref_max = self._get_reference_bounds(key, gender=gender)
            for pattern in patterns:
                matches = re.finditer(pattern, text_lower)
                for match in matches:
                    val_str = match.group(2)
                    try:
                        raw_val = float(val_str)
# Sanity filter against crazy false matches (e.g. year numbers like 2024)
                        if raw_val > 5000:
                            continue
                        if key not in matched_keys:
                            trailing = raw_text[match.end():match.end() + 24]
                            val, orig_val, orig_unit, converted = self._normalize_unit(key, raw_val, trailing)
                            status, severity, delta_pct = self._evaluate_value(val, ref_min, ref_max)
                            extracted.append({
                                "key": key,
                                "name": ref_info["name"],
                                "value": val,
                                "unit": ref_info["unit"],
                                "original_value": orig_val,
                                "original_unit": orig_unit or ref_info["unit"],
                                "unit_converted": converted,
                                "ref_min": ref_min,
                                "ref_max": ref_max,
                                "category": ref_info["category"],
                                "status": status,
                                "severity": severity,
                                "delta_pct": delta_pct
                            })
                            matched_keys.add(key)
                            break
                    except ValueError:
                        continue

        return extracted

    def build_trend_dataframe(self, reports: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Builds a wide DataFrame of biomarker values across multiple dated/labeled reports.
        Each item in `reports`: {"label": str, "biomarkers": List[dict]}.
        """
        rows = []
        for rep in reports:
            row = {"Report": rep.get("label", "Snapshot")}
            for b in rep.get("biomarkers", []):
                row[b["name"]] = b["value"]
            rows.append(row)
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def _evaluate_value(self, val: float, min_val: float, max_val: float) -> tuple:
        """
        Classifies status into Normal, Low, Critical Low, High, Critical High.
        """
        if val < min_val:
            delta = round(((min_val - val) / (min_val + 1e-5)) * 100, 1)
            if val < min_val * 0.70:
                return "Critical Low", "Critical", -delta
            return "Low", "Moderate", -delta
        elif val > max_val:
            delta = round(((val - max_val) / (max_val + 1e-5)) * 100, 1)
            if val > max_val * 1.35:
                return "Critical High", "Critical", delta
            return "High", "Moderate", delta
        else:
            return "Normal", "Normal", 0.0

    def compute_overall_lab_summary(self, biomarkers: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Computes an aggregated summary and abnormality score across all extracted biomarkers.
        """
        if not biomarkers:
            return {
                "total_biomarkers": 0,
                "abnormal_count": 0,
                "critical_count": 0,
                "health_index": 100.0,
                "risk_tier": "Undetermined / No Biomarkers Extracted",
                "abnormalities": []
            }

        total = len(biomarkers)
        abnormal = [b for b in biomarkers if b["status"] != "Normal"]
        critical = [b for b in biomarkers if b["severity"] == "Critical"]
        
# Risk score calculation
        penalty = (len(abnormal) * 12) + (len(critical) * 25)
        health_index = max(10.0, 100.0 - penalty)
        
        if len(critical) > 0 or health_index < 50:
            risk_tier = "High Risk / Acute Medical Attention Indicated"
        elif len(abnormal) > 1 or health_index < 75:
            risk_tier = "Moderate Risk / Follow-up Recommended"
        elif len(abnormal) == 1:
            risk_tier = "Mild Abnormality / Routine Review"
        else:
            risk_tier = "Normal / Within Reference Ranges"

        return {
            "total_biomarkers": total,
            "abnormal_count": len(abnormal),
            "critical_count": len(critical),
            "health_index": round(health_index, 1),
            "risk_tier": risk_tier,
            "abnormalities": abnormal
        }
