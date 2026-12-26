"""
Generates clean, de-identified sample clinical report files (.txt, .png, .pdf)
for Chest X-Ray and Dermoscopic Skin Lesion cases in sample_data/clinical_reports/.
"""
from pathlib import Path
import textwrap
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "sample_data" / "clinical_reports"

CASES = {
    "chest_pneumonia_report": """========================================================================
                DE-IDENTIFIED CLINICAL LABORATORY REPORT
========================================================================
Patient ID : PT-CXR-8021             Age / Sex : 45 / Male
Department : Emergency / Pulmonology
Chief Complaint: 4-day fever (39.1 C), productive cough, pleuritic pain
Vitals     : BP 128/82 mmHg | HR 104 bpm | Temp 39.1 C | SpO2 93%
------------------------------------------------------------------------
COMPLETE BLOOD COUNT (CBC):
  WBC (White Blood Cells)     : 14.8   x10^3/uL   [Ref: 4.0 - 11.0]  HIGH
  RBC (Red Blood Cells)       : 4.65   x10^6/uL   [Ref: 4.2 - 5.9]   NORMAL
  Hemoglobin                  : 14.1   g/dL       [Ref: 12.0 - 17.5] NORMAL
  Hematocrit                  : 42.8   %          [Ref: 36.0 - 50.0] NORMAL
  Platelets                   : 285    x10^3/uL   [Ref: 150 - 450]   NORMAL

INFLAMMATORY & METABOLIC PANEL:
  CRP (C-Reactive Protein)    : 28.4   mg/L       [Ref: 0.0 - 3.0]   CRITICAL
  ESR (Sedimentation Rate)    : 42     mm/hr      [Ref: 0 - 20]      HIGH
  Fasting Glucose             : 92     mg/dL      [Ref: 70 - 99]     NORMAL
  Serum Creatinine            : 0.95   mg/dL      [Ref: 0.6 - 1.3]   NORMAL
  BUN                         : 14     mg/dL      [Ref: 7 - 20]      NORMAL
  Sodium                      : 139    mEq/L      [Ref: 135 - 145]   NORMAL
  Potassium                   : 4.1    mEq/L      [Ref: 3.5 - 5.2]   NORMAL

IMPRESSION:
  Leukocytosis and marked CRP elevation consistent with acute bacterial
  pulmonary infection. Correlate with PA Chest Radiograph.
========================================================================
""",
    "chest_cardiomegaly_report": """========================================================================
                DE-IDENTIFIED CLINICAL LABORATORY REPORT
========================================================================
Patient ID : PT-CXR-9104             Age / Sex : 64 / Female
Department : Cardiology & Internal Medicine
Chief Complaint: Exertional dyspnea, orthopnea, bilateral leg edema
Vitals     : BP 158/94 mmHg | HR 88 bpm | Temp 36.8 C | SpO2 94%
------------------------------------------------------------------------
CARDIAC & LIPID PANEL:
  Troponin I                  : 0.08   ng/mL      [Ref: 0.0 - 0.04]  HIGH
  Total Cholesterol           : 235    mg/dL      [Ref: 100 - 200]   HIGH
  LDL Cholesterol             : 148    mg/dL      [Ref: 0 - 100]     HIGH
  HDL Cholesterol             : 42     mg/dL      [Ref: 40 - 60]     NORMAL
  Triglycerides               : 195    mg/dL      [Ref: 0 - 150]     HIGH

RENAL & ELECTROLYTES:
  Serum Creatinine            : 1.48   mg/dL      [Ref: 0.6 - 1.3]   HIGH
  BUN                         : 26     mg/dL      [Ref: 7 - 20]      HIGH
  eGFR                        : 48     mL/min     [Ref: 60 - 120]    LOW
  Sodium                      : 133    mEq/L      [Ref: 135 - 145]   LOW
  Potassium                   : 4.8    mEq/L      [Ref: 3.5 - 5.2]   NORMAL
  WBC                         : 6.8    x10^3/uL   [Ref: 4.0 - 11.0]  NORMAL
  Hemoglobin                  : 11.8   g/dL       [Ref: 12.0 - 17.5] LOW

IMPRESSION:
  Mild Troponin I elevation with renal impairment (eGFR 48). Correlate
  with chest radiograph for cardiomegaly / congestive heart failure.
========================================================================
""",
    "skin_melanoma_report": """========================================================================
            DE-IDENTIFIED DERMATOPATHOLOGY & LAB RECORD
========================================================================
Patient ID : PT-SKN-4519             Age / Sex : 38 / Female
Department : Dermatology & Cutaneous Oncology
Chief Complaint: Irregular dark mole on upper back enlarging over 3 months
Vitals     : BP 118/76 mmHg | HR 72 bpm | Temp 36.6 C | SpO2 99%
------------------------------------------------------------------------
DERMOSCOPIC CLINICAL OBSERVATIONS:
  - Location : Left subscapular upper back
  - Asymmetry: High (biaxial asymmetry)
  - Border   : Irregular, scalloped and notched margins
  - Color    : Multi-pigmented (tan, dark brown, black, slate-gray)
  - Diameter : 7.2 mm major axis; recent evolution documented

BASELINE LABORATORY PANEL:
  WBC                         : 5.9    x10^3/uL   [Ref: 4.0 - 11.0]  NORMAL
  Hemoglobin                  : 13.4   g/dL       [Ref: 12.0 - 15.5] NORMAL
  Platelets                   : 240    x10^3/uL   [Ref: 150 - 450]   NORMAL
  Fasting Glucose             : 88     mg/dL      [Ref: 70 - 99]     NORMAL
  ALT                         : 18     U/L        [Ref: 7 - 56]      NORMAL
  AST                         : 22     U/L        [Ref: 10 - 40]     NORMAL
  Serum Creatinine            : 0.80   mg/dL      [Ref: 0.6 - 1.1]   NORMAL

RECOMMENDATION:
  High-risk ABCDE dermoscopic features; urgent excisional biopsy advised.
========================================================================
""",
    "skin_benign_nevus_report": """========================================================================
            DE-IDENTIFIED DERMATOPATHOLOGY & LAB RECORD
========================================================================
Patient ID : PT-SKN-2210             Age / Sex : 29 / Male
Department : General Dermatology
Chief Complaint: Routine skin check for stable pigmented nevus on forearm
Vitals     : BP 116/74 mmHg | HR 68 bpm | Temp 36.7 C | SpO2 99%
------------------------------------------------------------------------
DERMOSCOPIC CLINICAL OBSERVATIONS:
  - Location : Right ventral forearm
  - Asymmetry: Symmetric along both axes
  - Border   : Smooth, regular, well-circumscribed
  - Color    : Uniform medium brown pigment network
  - Diameter : 4.0 mm; no change over 24 months

BASELINE LABORATORY PANEL:
  WBC                         : 6.2    x10^3/uL   [Ref: 4.0 - 11.0]  NORMAL
  Hemoglobin                  : 14.9   g/dL       [Ref: 13.5 - 17.5] NORMAL
  Platelets                   : 225    x10^3/uL   [Ref: 150 - 450]   NORMAL
  Fasting Glucose             : 85     mg/dL      [Ref: 70 - 99]     NORMAL
  Serum Creatinine            : 0.95   mg/dL      [Ref: 0.7 - 1.3]   NORMAL

RECOMMENDATION:
  Benign melanocytic nevus pattern. Routine annual skin surveillance.
========================================================================
""",
}


def _load_mono_font(size: int = 18):
    for name in ("consola.ttf", "cour.ttf", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def save_report_png(text: str, out_path: Path):
    lines = text.strip().splitlines()
    font = _load_mono_font(18)
    width = 1080
    line_h = 26
    height = max(720, 90 + len(lines) * line_h)

    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Subtle header bar
    draw.rectangle([(0, 0), (width, 14)], fill=(13, 148, 136))
    y = 36
    for line in lines:
        color = (185, 28, 28) if ("CRITICAL" in line or "HIGH" in line or "LOW" in line) else (15, 23, 42)
        draw.text((36, y), line, fill=color, font=font)
        y += line_h
    img.save(out_path, format="PNG")


def save_report_pdf(text: str, out_path: Path):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0.06, 0.05, 0.88, 0.90])
    ax.axis("off")
    ax.text(0.0, 0.98, text.strip(), family="monospace", fontsize=8.5, color="#0f172a", va="top")
    with PdfPages(out_path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for stem, content in CASES.items():
        (OUT_DIR / f"{stem}.txt").write_text(content.strip() + "\n", encoding="utf-8")
        save_report_png(content, OUT_DIR / f"{stem}.png")
        save_report_pdf(content, OUT_DIR / f"{stem}.pdf")
        print(f"Created {stem}.txt / .png / .pdf")


if __name__ == "__main__":
    main()
