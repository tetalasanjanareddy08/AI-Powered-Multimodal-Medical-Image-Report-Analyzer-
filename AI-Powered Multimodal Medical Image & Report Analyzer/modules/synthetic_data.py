import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import io

def generate_synthetic_chest_xray(pathology: str = "pneumonia") -> Image.Image:
    """
    Generates a realistic synthetic chest radiograph (X-ray) using procedural computer vision.
    Includes rib cage shadows, lung fields, mediastinal cardiac silhouette, and focal pathology.
    """
    w, h = 512, 512
    # Base dark background with slight noise
    base = np.random.normal(25, 5, (h, w)).astype(np.float32)
    
    # Outer body contour (thorax soft tissue)
    y, x = np.ogrid[:h, :w]
    thorax_mask = ((x - w/2)**2 / (w*0.44)**2 + (y - h*0.55)**2 / (h*0.48)**2) <= 1.0
    base[thorax_mask] += 30
    
    # Left and Right Lung Fields (translucent/darker)
    # Right lung (left side of image in radiological PA view)
    right_lung = ((x - w*0.33)**2 / (w*0.14)**2 + (y - h*0.48)**2 / (h*0.28)**2) <= 1.0
    # Left lung
    left_lung = ((x - w*0.67)**2 / (w*0.14)**2 + (y - h*0.48)**2 / (h*0.28)**2) <= 1.0
    
    base[right_lung] = np.maximum(base[right_lung] - 35, 12)
    base[left_lung] = np.maximum(base[left_lung] - 35, 12)
    
    # Cardiac silhouette (mediastinum & heart)
    heart_radius_x = w * 0.16 if pathology != "cardiomegaly" else w * 0.24
    heart_mask = ((x - w*0.52)**2 / (heart_radius_x)**2 + (y - h*0.56)**2 / (h*0.18)**2) <= 1.0
    base[heart_mask] = np.minimum(base[heart_mask] + 120, 240)
    
    # Spine & mediastinum column
    spine_mask = (np.abs(x - w*0.5) <= w*0.04) & (y <= h*0.8)
    base[spine_mask] += 80
    
    # Rib cage arches
    for rib_y in range(int(h*0.25), int(h*0.75), 35):
        rib_mask = (np.abs((y - rib_y) - 0.001 * (x - w/2)**2) <= 4) & thorax_mask
        base[rib_mask] = np.minimum(base[rib_mask] + 45, 230)
        
    # Clavicles
    clavicle_left = (np.abs((y - h*0.22) - 0.08*(x - w*0.3)) <= 5) & (x >= w*0.15) & (x <= w*0.48)
    clavicle_right = (np.abs((y - h*0.22) + 0.08*(x - w*0.7)) <= 5) & (x >= w*0.52) & (x <= w*0.85)
    base[clavicle_left | clavicle_right] += 90
    
    # Add Pathology Specific Artifacts
    if pathology == "pneumonia":
        # Focal consolidation in right lower/mid lung zone
        consol_mask = ((x - w*0.34)**2 / (w*0.08)**2 + (y - h*0.58)**2 / (h*0.09)**2) <= 1.0
        fuzzy_noise = np.random.normal(70, 15, (h, w)).astype(np.float32)
        base[consol_mask] += fuzzy_noise[consol_mask]
        
    elif pathology == "cardiomegaly":
        # Enlarged cardiac silhouette already applied above
        pass
        
    elif pathology == "effusion":
        # Blunted right costophrenic angle
        effusion_mask = (x <= w*0.38) & (y >= h*0.68) & thorax_mask
        base[effusion_mask] += 110

    # Gaussian smoothing & realistic radiographic texture
    base = cv2.GaussianBlur(base, (5, 5), 0)
    base = np.clip(base, 0, 255).astype(np.uint8)
    
    # Convert to RGB image
    pil_img = Image.fromarray(base).convert("RGB")
    draw = ImageDraw.Draw(pil_img)
    # Add radiological orientation markers
    draw.text((w - 30, 20), "L", fill=(200, 200, 200))
    draw.text((20, 20), "R", fill=(200, 200, 200))
    draw.text((20, h - 30), "PA UPRIGHT (SYNTHETIC)", fill=(140, 140, 140))
    
    return pil_img

def generate_synthetic_brain_mri(pathology: str = "lesion") -> Image.Image:
    """
    Generates a synthetic axial T2/FLAIR Brain MRI slice.
    """
    w, h = 512, 512
    base = np.zeros((h, w), dtype=np.float32)
    y, x = np.ogrid[:h, :w]
    
    # Skull bone (high intensity ring)
    skull_outer = ((x - w/2)**2 / (w*0.38)**2 + (y - h/2)**2 / (h*0.42)**2) <= 1.0
    skull_inner = ((x - w/2)**2 / (w*0.36)**2 + (y - h/2)**2 / (h*0.40)**2) <= 1.0
    skull_bone = skull_outer & (~skull_inner)
    base[skull_bone] = 200
    
    # Brain parenchyma (gray/white matter)
    base[skull_inner] = 95
    # Sulci & gyri texture
    noise = np.random.normal(0, 12, (h, w)).astype(np.float32)
    base[skull_inner] += noise[skull_inner]
    
    # Cerebral ventricles (dark CSF on T1 or bright on T2)
    ventricle_left = ((x - w*0.46)**2 / (w*0.035)**2 + (y - h*0.50)**2 / (h*0.12)**2) <= 1.0
    ventricle_right = ((x - w*0.54)**2 / (w*0.035)**2 + (y - h*0.50)**2 / (h*0.12)**2) <= 1.0
    base[ventricle_left | ventricle_right] = 25 # dark CSF
    
    # Interhemispheric fissure
    fissure = (np.abs(x - w/2) <= 1) & skull_inner
    base[fissure] = 25
    
    # Focal hyperintense lesion
    if pathology == "lesion":
        lesion_mask = ((x - w*0.36)**2 / (w*0.06)**2 + (y - h*0.42)**2 / (h*0.07)**2) <= 1.0
        base[lesion_mask] = 225
        # Perilesional edema
        edema_mask = (((x - w*0.36)**2 / (w*0.09)**2 + (y - h*0.42)**2 / (h*0.10)**2) <= 1.0) & (~lesion_mask)
        base[edema_mask] = 160

    base = cv2.GaussianBlur(base, (3, 3), 0)
    base = np.clip(base, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(base).convert("RGB")
    
    draw = ImageDraw.Draw(pil_img)
    draw.text((20, 20), "AXIAL T2-FLAIR (SYNTHETIC)", fill=(160, 160, 160))
    return pil_img

def generate_synthetic_dermoscopy(pathology: str = "melanoma") -> Image.Image:
    """
    Generates a synthetic dermoscopic skin lesion image.
    """
    w, h = 512, 512
    # Skin tone background (tan/pinkish)
    img_rgb = np.full((h, w, 3), [220, 190, 175], dtype=np.float32)
    
    # Skin pore texture
    texture = np.random.normal(0, 6, (h, w, 3)).astype(np.float32)
    img_rgb = np.clip(img_rgb + texture, 0, 255)
    
    y, x = np.ogrid[:h, :w]
    if pathology == "melanoma":
        # Asymmetrical, scalloped multi-chromatic lesion
        r1 = 0.22 * w * (1 + 0.25*np.sin(3 * np.arctan2(y - h/2, x - w/2)))
        dist = np.sqrt((x - w/2)**2 + (y - h/2)**2)
        lesion_mask = dist <= r1
        
        # Multi-color gradient (dark brown, black, reddish edge)
        img_rgb[lesion_mask, 0] = 55 + 30 * np.sin(dist[lesion_mask]/15)  # R
        img_rgb[lesion_mask, 1] = 30 + 15 * np.cos(dist[lesion_mask]/20)  # G
        img_rgb[lesion_mask, 2] = 25                                      # B
    else:
        # Benign symmetric round nevus
        dist = np.sqrt((x - w/2)**2 + (y - h/2)**2)
        lesion_mask = dist <= (0.15 * w)
        img_rgb[lesion_mask] = [90, 50, 35]

    img_rgb = cv2.GaussianBlur(img_rgb, (5, 5), 0)
    img_rgb = np.clip(img_rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(img_rgb)

# Preloaded Synthetic Patient Case Library
PRELOADED_DEMO_CASES = {
    "case_1_pneumonia": {
        "title": "Case 1: 45M - Acute Productive Cough & High Fever (Pneumonia)",
        "patient": {
            "age": 45,
            "gender": "Male",
            "patient_id": "SYN-PT-8021 (De-identified)",
            "chief_complaint": "4-day history of worsening fever (39.1°C), productive cough with purulent sputum, and right-sided pleuritic chest pain.",
            "vitals": "BP: 128/82 mmHg | HR: 104 bpm | Temp: 39.1°C | SpO2: 93% on room air"
        },
        "modality": "chest_xray",
        "sample_image_generator": lambda: generate_synthetic_chest_xray("pneumonia"),
        "raw_report_text": """
================================================================================
                    DE-IDENTIFIED CLINICAL LABORATORY REPORT
================================================================================
Patient ID: SYN-PT-8021                 Age: 45       Gender: M
Attending: Dr. S. Patel, MD             Date: Synthetic / Educational Record
Department: Emergency Medicine / Pulmonology
--------------------------------------------------------------------------------
COMPLETE BLOOD COUNT (CBC) WITH DIFFERENTIAL:
WBC (White Blood Cells)       : 14.8   x10^3/uL     [Ref: 4.0 - 11.0]  --> HIGH
RBC (Red Blood Cells)         : 4.65   x10^6/uL     [Ref: 4.2 - 5.9]   --> NORMAL
Hemoglobin                    : 14.1   g/dL         [Ref: 12.0 - 17.5] --> NORMAL
Hematocrit                    : 42.8   %            [Ref: 36.0 - 50.0] --> NORMAL
Platelets                     : 285    x10^3/uL     [Ref: 150 - 450]   --> NORMAL

INFLAMMATORY & METABOLIC BIOMARKERS:
CRP (C-Reactive Protein)      : 28.4   mg/L         [Ref: 0.0 - 3.0]   --> CRITICAL HIGH
ESR (Sedimentation Rate)      : 42     mm/hr        [Ref: 0 - 20]      --> HIGH
Fasting Glucose               : 92     mg/dL        [Ref: 70 - 99]     --> NORMAL
Serum Creatinine              : 0.95   mg/dL        [Ref: 0.6 - 1.3]   --> NORMAL
BUN                           : 14     mg/dL        [Ref: 7 - 20]      --> NORMAL
Sodium                        : 139    mEq/L        [Ref: 135 - 145]   --> NORMAL
Potassium                     : 4.1    mEq/L        [Ref: 3.5 - 5.2]   --> NORMAL

CLINICAL IMPRESSION:
Marked leukocytosis with neutrophilic predominance and significantly elevated CRP.
Strong biochemical evidence of active acute bacterial pulmonary infection.
================================================================================
"""
    },
    "case_2_heart_failure": {
        "title": "Case 2: 64F - Exertional Dyspnea & Bilateral Leg Edema (Cardiomegaly / CHF)",
        "patient": {
            "age": 64,
            "gender": "Female",
            "patient_id": "SYN-PT-9104 (De-identified)",
            "chief_complaint": "Progressive shortness of breath on exertion, orthopnea requiring 3 pillows, and 2+ bilateral pitting pedal edema.",
            "vitals": "BP: 158/94 mmHg | HR: 88 bpm | Temp: 36.8°C | SpO2: 94% on room air"
        },
        "modality": "chest_xray",
        "sample_image_generator": lambda: generate_synthetic_chest_xray("cardiomegaly"),
        "raw_report_text": """
================================================================================
                    DE-IDENTIFIED CLINICAL LABORATORY REPORT
================================================================================
Patient ID: SYN-PT-9104                 Age: 64       Gender: F
Attending: Dr. R. Gomez, MD             Date: Synthetic / Educational Record
Department: Cardiology & Internal Medicine
--------------------------------------------------------------------------------
CARDIAC & COMPREHENSIVE METABOLIC PANEL:
Troponin I                    : 0.08   ng/mL        [Ref: 0.0 - 0.04]  --> HIGH
Total Cholesterol             : 235    mg/dL        [Ref: 100 - 200]   --> HIGH
LDL Cholesterol               : 148    mg/dL        [Ref: 0 - 100]     --> HIGH
HDL Cholesterol               : 42     mg/dL        [Ref: 40 - 60]     --> NORMAL
Triglycerides                 : 195    mg/dL        [Ref: 0 - 150]     --> HIGH

RENAL & ELECTROLYTE PROFILE:
Serum Creatinine              : 1.48   mg/dL        [Ref: 0.6 - 1.3]   --> HIGH
BUN                           : 26     mg/dL        [Ref: 7 - 20]      --> HIGH
eGFR                          : 48     mL/min/1.73m2[Ref: 60 - 120]    --> LOW (Stage 3a)
Sodium                        : 133    mEq/L        [Ref: 135 - 145]   --> LOW
Potassium                     : 4.8    mEq/L        [Ref: 3.5 - 5.2]   --> NORMAL
WBC                           : 6.8    x10^3/uL     [Ref: 4.0 - 11.0]  --> NORMAL
Hemoglobin                    : 11.8   g/dL         [Ref: 12.0 - 17.5] --> LOW

CLINICAL IMPRESSION:
Subtle troponin leakage consistent with myocardial wall stretch/ischemia.
Cardiorenal syndrome secondary to decompensated ventricular strain.
================================================================================
"""
    },
    "case_3_skin_lesion": {
        "title": "Case 3: 38F - Asymmetric Pigmented Skin Mole (Melanoma Suspicion)",
        "patient": {
            "age": 38,
            "gender": "Female",
            "patient_id": "SYN-PT-4519 (De-identified)",
            "chief_complaint": "Noticed an irregularly shaped dark mole on upper back that has enlarged over the past 3 months.",
            "vitals": "BP: 118/76 mmHg | HR: 72 bpm | Temp: 36.6°C | SpO2: 99%"
        },
        "modality": "skin_dermoscopy",
        "sample_image_generator": lambda: generate_synthetic_dermoscopy("melanoma"),
        "raw_report_text": """
================================================================================
                    DE-IDENTIFIED DERMATOPATHOLOGY & LAB RECORD
================================================================================
Patient ID: SYN-PT-4519                 Age: 38       Gender: F
Attending: Dr. L. Chen, MD              Date: Synthetic / Educational Record
Department: Dermatology & Cutaneous Oncology
--------------------------------------------------------------------------------
DERMOSCOPIC CLINICAL OBSERVATIONS:
- Lesion Location: Upper posterior thoracic wall (Left subscapular region)
- Clinical ABCD Criteria:
  * A - Asymmetry: High (Biaxial asymmetry present)
  * B - Border: Irregular, scalloped and notched margins
  * C - Color: Multi-pigmented (tan, dark brown, focal black, slate-gray)
  * D - Diameter: ~7.2 mm major axis
  * E - Evolution: Documented rapid size progression by patient

BASELINE ROUTINE LABS:
WBC                           : 5.9    x10^3/uL     [Ref: 4.0 - 11.0]  --> NORMAL
Hemoglobin                    : 13.4   g/dL         [Ref: 12.0 - 17.5] --> NORMAL
Platelets                     : 240    x10^3/uL     [Ref: 150 - 450]   --> NORMAL
Fasting Glucose               : 88     mg/dL        [Ref: 70 - 99]     --> NORMAL
ALT                           : 18     U/L          [Ref: 7 - 56]      --> NORMAL
AST                           : 22     U/L          [Ref: 10 - 40]     --> NORMAL
Serum Creatinine              : 0.8    mg/dL        [Ref: 0.6 - 1.3]   --> NORMAL

CLINICAL RECOMMENDATION:
Urgent excisional biopsy with 2mm clinical margins for definitive histopathological staging.
================================================================================
"""
    }
}
