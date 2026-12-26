# Medical Reference Ranges and Standards for Lab Report Parser
LAB_REFERENCE_RANGES = {
    # Complete Blood Count (CBC)
    "hemoglobin": {"min": 12.0, "max": 17.5, "unit": "g/dL", "name": "Hemoglobin", "category": "Hematology"},
    "wbc": {"min": 4.0, "max": 11.0, "unit": "x10^3/uL", "name": "White Blood Cell Count (WBC)", "category": "Hematology"},
    "rbc": {"min": 4.2, "max": 5.9, "unit": "x10^6/uL", "name": "Red Blood Cell Count (RBC)", "category": "Hematology"},
    "platelets": {"min": 150, "max": 450, "unit": "x10^3/uL", "name": "Platelet Count", "category": "Hematology"},
    "hematocrit": {"min": 36.0, "max": 50.0, "unit": "%", "name": "Hematocrit", "category": "Hematology"},
    
    # Comprehensive Metabolic Panel (CMP)
    "glucose": {"min": 70, "max": 99, "unit": "mg/dL", "name": "Fasting Blood Glucose", "category": "Metabolic"},
    "hba1c": {"min": 4.0, "max": 5.6, "unit": "%", "name": "HbA1c (Glycated Hemoglobin)", "category": "Metabolic"},
    "creatinine": {"min": 0.6, "max": 1.3, "unit": "mg/dL", "name": "Serum Creatinine", "category": "Renal"},
    "bun": {"min": 7, "max": 20, "unit": "mg/dL", "name": "Blood Urea Nitrogen (BUN)", "category": "Renal"},
    "egfr": {"min": 60, "max": 120, "unit": "mL/min/1.73m2", "name": "eGFR", "category": "Renal"},
    "sodium": {"min": 135, "max": 145, "unit": "mEq/L", "name": "Sodium", "category": "Electrolytes"},
    "potassium": {"min": 3.5, "max": 5.2, "unit": "mEq/L", "name": "Potassium", "category": "Electrolytes"},
    "calcium": {"min": 8.5, "max": 10.5, "unit": "mg/dL", "name": "Calcium", "category": "Metabolic"},
    
    # Liver Function Panel (LFT)
    "alt": {"min": 7, "max": 56, "unit": "U/L", "name": "Alanine Aminotransferase (ALT)", "category": "Hepatic"},
    "ast": {"min": 10, "max": 40, "unit": "U/L", "name": "Aspartate Aminotransferase (AST)", "category": "Hepatic"},
    "alp": {"min": 44, "max": 147, "unit": "U/L", "name": "Alkaline Phosphatase (ALP)", "category": "Hepatic"},
    "bilirubin_total": {"min": 0.2, "max": 1.2, "unit": "mg/dL", "name": "Total Bilirubin", "category": "Hepatic"},
    "albumin": {"min": 3.4, "max": 5.4, "unit": "g/dL", "name": "Serum Albumin", "category": "Hepatic"},
    
    # Lipid Panel
    "total_cholesterol": {"min": 100, "max": 200, "unit": "mg/dL", "name": "Total Cholesterol", "category": "Lipids"},
    "ldl": {"min": 0, "max": 100, "unit": "mg/dL", "name": "LDL Cholesterol (Bad)", "category": "Lipids"},
    "hdl": {"min": 40, "max": 60, "unit": "mg/dL", "name": "HDL Cholesterol (Good)", "category": "Lipids"},
    "triglycerides": {"min": 0, "max": 150, "unit": "mg/dL", "name": "Triglycerides", "category": "Lipids"},
    
    # Inflammatory & Cardiac Markers
    "crp": {"min": 0.0, "max": 3.0, "unit": "mg/L", "name": "C-Reactive Protein (CRP)", "category": "Inflammatory"},
    "esr": {"min": 0, "max": 20, "unit": "mm/hr", "name": "Erythrocyte Sedimentation Rate", "category": "Inflammatory"},
    "troponin_i": {"min": 0.0, "max": 0.04, "unit": "ng/mL", "name": "Troponin I", "category": "Cardiac"},
    "d_dimer": {"min": 0.0, "max": 0.5, "unit": "ug/mL FEU", "name": "D-Dimer", "category": "Coagulation"},
    "tsh": {"min": 0.4, "max": 4.0, "unit": "uIU/mL", "name": "Thyroid Stimulating Hormone (TSH)", "category": "Endocrine"}
}

# Sex-specific reference range overrides (applied when patient gender is provided)
SEX_SPECIFIC_REFERENCE_RANGES = {
    "hemoglobin": {"male": (13.5, 17.5), "female": (12.0, 15.5)},
    "rbc": {"male": (4.5, 5.9), "female": (4.1, 5.1)},
    "hematocrit": {"male": (41.0, 50.0), "female": (36.0, 44.0)},
    "creatinine": {"male": (0.7, 1.3), "female": (0.6, 1.1)},
    "hdl": {"male": (40.0, 60.0), "female": (50.0, 60.0)},
}

# Conversion factors to normalize alternate units into LAB_REFERENCE_RANGES standard units
# Mapping: biomarker_key -> {normalized_unit_token: multiplier}
UNIT_CONVERSIONS_TO_STANDARD = {
    "glucose": {"mmol/l": 18.0182},
    "total_cholesterol": {"mmol/l": 38.67},
    "ldl": {"mmol/l": 38.67},
    "hdl": {"mmol/l": 38.67},
    "triglycerides": {"mmol/l": 88.57},
    "bun": {"mmol/l": 2.801},
    "creatinine": {"umol/l": 1.0 / 88.42, "µmol/l": 1.0 / 88.42, "μmol/l": 1.0 / 88.42},
    "bilirubin_total": {"umol/l": 1.0 / 17.104, "µmol/l": 1.0 / 17.104, "μmol/l": 1.0 / 17.104},
    "hemoglobin": {"g/l": 0.1},
    "albumin": {"g/l": 0.1},
}

# Image Modality Profiles (focused on supported pretrained + clinical modalities)
IMAGE_MODALITIES = {
    "chest_xray": {
        "name": "Chest Radiograph (X-Ray)",
        "target_pathologies": ["Normal", "Pneumonia / Consolidation", "Cardiomegaly", "Pneumothorax", "Pleural Effusion", "Atelectasis", "Pulmonary Infiltrate"],
        "key_metrics": ["Cardiothoracic Ratio (CTR)", "Lung Field Transparency", "Costophrenic Angle Sharpness", "Focal Opacity Index"]
    },
    "skin_dermoscopy": {
        "name": "Dermoscopic Skin Lesion",
        "target_pathologies": ["Benign Melanocytic Nevus", "Melanoma", "Basal Cell Carcinoma", "Seborrheic Keratosis", "Actinic Keratosis"],
        "key_metrics": ["ABCD Asymmetry Score", "Border Irregularity Factor", "Color Variance Index", "Diameter (mm)"]
    }
}

CLINICAL_DISCLAIMER_TEXT = """
**IMPORTANT REGULATORY & MEDICAL DISCLAIMER**
This system is an AI-powered experimental prototype developed exclusively for **educational, demonstration, and academic research purposes**.
- **NOT FOR MEDICAL USE:** This application does NOT provide formal medical advice, medical diagnosis, treatment plans, or clinical decision support.
- **NO DOCTOR-PATIENT RELATIONSHIP:** Any output, assessment, confidence score, or suggestion generated by this software must NOT be relied upon for real clinical workflows.
- **DE-IDENTIFICATION COMPLIANCE:** Only synthetic or de-identified, anonymized educational datasets should be analyzed.
- Always seek the advice of a board-certified physician or qualified healthcare provider for any medical questions or clinical assessments.
"""
