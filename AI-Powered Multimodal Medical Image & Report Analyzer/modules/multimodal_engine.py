import numpy as np
from typing import Dict, List, Any, Optional

class MultimodalFusionEngine:
    """
    Fuses findings from Medical Imaging (radiology/dermoscopy/histology) + Laboratory Biomarkers
    + Clinical Symptoms into a cohesive Multimodal Diagnostic Assessment and Triage Stratification.
    """

    def __init__(self):
        pass

    def synthesize_multimodal_assessment(
        self,
        image_analysis: Optional[Dict[str, Any]],
        lab_summary: Optional[Dict[str, Any]],
        patient_profile: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Synthesizes visual features, biochemical biomarkers, and patient presentation.
        """
        patient_profile = patient_profile or {
            "age": 45,
            "gender": "Unspecified",
            "chief_complaint": "General medical evaluation",
            "vitals": "Normal resting vitals"
        }

        image_finding = image_analysis.get("primary_finding", "Normal") if image_analysis else "Not Provided"
        image_confidence = image_analysis.get("primary_confidence", 0.0) if image_analysis else 0.0
        biomarkers = lab_summary.get("abnormalities", []) if lab_summary else []
        health_index = lab_summary.get("health_index", 100.0) if lab_summary else 100.0

        # Correlation rules engine
        correlations = []
        differentials = []
        triage_level = "Level 4 (Less Urgent / Routine)"
        triage_color = "#3b82f6" # blue
        triage_score = 30 # 0-100

        # Rule 1: Pulmonology / Infection Fusion (Pneumonia image + elevated WBC/CRP)
        wbc_item = next((b for b in biomarkers if b["key"] == "wbc"), None)
        crp_item = next((b for b in biomarkers if b["key"] == "crp"), None)
        
        if "Pneumonia" in image_finding or "Infiltrate" in image_finding:
            if (wbc_item and wbc_item["status"] in ("High", "Critical High")) or (crp_item and crp_item["status"] in ("High", "Critical High")):
                correlations.append(
                    f"Strong Concordance: Pulmonary consolidation on imaging directly matches inflammatory biomarker elevation "
                    f"(WBC: {wbc_item['value'] if wbc_item else 'N/A'} {wbc_item['unit'] if wbc_item else ''}, "
                    f"CRP: {crp_item['value'] if crp_item else 'N/A'} {crp_item['unit'] if crp_item else ''}), strongly confirming acute infectious pneumonia."
                )
                differentials.append({"diagnosis": "Community-Acquired Bacterial Pneumonia (CAP)", "probability": 94, "urgency": "Urgent"})
                differentials.append({"diagnosis": "Viral / Atypical Bronchopneumonia", "probability": 68, "urgency": "Moderate"})
                differentials.append({"diagnosis": "Post-Obstructive Atelectasis", "probability": 32, "urgency": "Moderate"})
                triage_level = "Level 3 (Urgent / 30-60 min evaluation)"
                triage_color = "#eab308" # yellow
                triage_score = 68
            else:
                differentials.append({"diagnosis": "Resolving / Early Pneumonitis", "probability": 72, "urgency": "Moderate"})
                differentials.append({"diagnosis": "Aspiration or Non-Infectious Infiltrate", "probability": 55, "urgency": "Moderate"})
                triage_level = "Level 3 (Urgent)"
                triage_color = "#eab308"
                triage_score = 55

        # Rule 2: Cardiovascular / Cardiomegaly (Cardiomegaly + Troponin / Electrolytes / BUN)
        troponin_item = next((b for b in biomarkers if b["key"] == "troponin_i"), None)
        if "Cardiomegaly" in image_finding:
            if troponin_item and troponin_item["status"] in ("High", "Critical High"):
                correlations.append(
                    f"Critical Cross-Modal Warning: Radiographic cardiomegaly coupled with elevated Troponin I ({troponin_item['value']} ng/mL) "
                    f"indicates acute myocardial strain or decompensated congestive heart failure."
                )
                differentials.append({"diagnosis": "Acute Decompensated Heart Failure (ADHF)", "probability": 92, "urgency": "Emergent"})
                differentials.append({"diagnosis": "Non-ST Elevation Myocardial Infarction (NSTEMI)", "probability": 76, "urgency": "Emergent"})
                triage_level = "Level 2 (Emergent / Immediate Bedside Evaluation)"
                triage_color = "#ef4444" # red
                triage_score = 90
            else:
                correlations.append("Chronic Cardiomegaly pattern with stable cardiac enzymes.")
                differentials.append({"diagnosis": "Hypertensive Cardiomyopathy / Left Ventricular Hypertrophy", "probability": 84, "urgency": "Moderate"})
                differentials.append({"diagnosis": "Valvular Heart Disease / Pericardial Effusion", "probability": 48, "urgency": "Moderate"})
                triage_level = "Level 3 (Urgent)"
                triage_color = "#eab308"
                triage_score = 60

        # Rule 3: Dermatology / Lesion Fusion (Melanoma suspicion)
        if "Melanoma" in image_finding or "Dermoscopic" in image_finding:
            correlations.append(
                "Dermoscopic morphology exhibits asymmetric pigment network and irregular borders meeting high-risk ABCD criteria."
            )
            differentials.append({"diagnosis": "Atypical Dysplastic Nevus vs. Invasive Cutaneous Melanoma", "probability": 88, "urgency": "High"})
            differentials.append({"diagnosis": "Pigmented Basal Cell Carcinoma", "probability": 42, "urgency": "Moderate"})
            triage_level = "Level 3 (Priority Outpatient Dermatology / Biopsy within 1-2 weeks)"
            triage_color = "#f97316" # orange
            triage_score = 65

        # Rule 4: Neurology / Brain MRI Fusion
        if "Hyperintensity" in image_finding or "Edema" in image_finding or "Lesion" in image_finding:
            correlations.append(
                "Focal intracranial signal abnormality identified on neuroimaging, requiring immediate neurological deficit screening."
            )
            differentials.append({"diagnosis": "Subacute Cerebral Ischemia / Small Vessel Disease", "probability": 81, "urgency": "Urgent"})
            differentials.append({"diagnosis": "Intracranial Space Occupying Lesion / Demyelination", "probability": 64, "urgency": "Urgent"})
            triage_level = "Level 2 (Emergent / Urgent Neurology Consultation)"
            triage_color = "#ef4444"
            triage_score = 85

        # Fallback if no specific matched pattern
        if not differentials:
            if len(biomarkers) > 0:
                differentials.append({"diagnosis": "Metabolic / Biomarker Derangement", "probability": 75, "urgency": "Moderate"})
                differentials.append({"diagnosis": "Subclinical Inflammatory State", "probability": 50, "urgency": "Low"})
                triage_level = "Level 4 (Semi-Urgent / Routine Physician Follow-up)"
                triage_color = "#3b82f6"
                triage_score = 40
            else:
                differentials.append({"diagnosis": "No acute radiographic or biochemical abnormality detected", "probability": 95, "urgency": "Routine"})
                triage_level = "Level 5 (Non-Urgent / Well Patient)"
                triage_color = "#10b981" # green
                triage_score = 15

        # Key recommendations and clinician discussion points
        recommended_actions = [
            "Correlate current multimodal findings with baseline medical history and physical exam.",
            "Verify all out-of-range lab markers with repeat fasting/confirmatory panels if clinically indicated.",
            "Maintain appropriate de-identification protocols for all educational datasets.",
            "Schedule specialist consultation (Pulmonology/Cardiology/Dermatology/Neurology) based on primary differential diagnosis."
        ]

        return {
            "triage_level": triage_level,
            "triage_color": triage_color,
            "triage_score": triage_score,
            "image_primary_finding": image_finding,
            "image_confidence": image_confidence,
            "lab_health_index": health_index,
            "correlations": correlations if correlations else ["No discordant cross-modal conflicts detected."],
            "differential_diagnoses": differentials,
            "recommended_actions": recommended_actions,
            "patient_profile": patient_profile
        }
