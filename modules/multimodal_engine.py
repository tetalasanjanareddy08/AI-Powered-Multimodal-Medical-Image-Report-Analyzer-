import re
from typing import Dict, List, Any, Optional


def _parse_vitals(vitals_text: str) -> Dict[str, float]:
    """Extracts common vitals (SpO2, Temp °C, HR, SBP, DBP) from free-text vitals strings."""
    if not vitals_text:
        return {}
    text = vitals_text.lower()
    out: Dict[str, float] = {}

    m = re.search(r"spo2\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)", text)
    if m:
        out["spo2"] = float(m.group(1))

    m = re.search(r"(?:temp|temperature|t)\s*[:=]?\s*(\d{2}(?:\.\d+)?)", text)
    if m:
        out["temp"] = float(m.group(1))

    m = re.search(r"(?:hr|heart rate|pulse)\s*[:=]?\s*(\d{2,3})", text)
    if m:
        out["hr"] = float(m.group(1))

    m = re.search(r"(?:bp|blood pressure)\s*[:=]?\s*(\d{2,3})\s*/\s*(\d{2,3})", text)
    if m:
        out["sbp"] = float(m.group(1))
        out["dbp"] = float(m.group(2))

    return out


class MultimodalFusionEngine:
    """
    Fuses findings from Medical Imaging (radiology/dermoscopy/CT/MRI/histology)
    + Laboratory Biomarkers + Clinical Vitals & Symptoms into a cohesive
    Multimodal Diagnostic Assessment and Triage Stratification.
    """

    def __init__(self):
        pass

    def _score_vitals(self, vitals: Dict[str, float], age: int) -> tuple:
        """Returns (extra_score, vital_notes_list)."""
        extra = 0
        notes: List[str] = []

        spo2 = vitals.get("spo2")
        if spo2 is not None:
            if spo2 < 90:
                extra += 30
                notes.append(f"Critical Hypoxemia (SpO2 {spo2:.0f}%): immediate supplemental O2 / airway assessment.")
            elif spo2 < 94:
                extra += 14
                notes.append(f"Mild Hypoxemia (SpO2 {spo2:.0f}%): monitor oxygenation closely.")

        temp = vitals.get("temp")
        if temp is not None:
            if temp >= 39.5 or temp < 35.5:
                extra += 18
                notes.append(f"Significant Temperature Derangement ({temp:.1f}°C): screen for sepsis / severe infection.")
            elif temp >= 38.0:
                extra += 8
                notes.append(f"Febrile ({temp:.1f}°C): supports infectious or inflammatory process.")

        hr = vitals.get("hr")
        if hr is not None:
            if hr >= 120 or hr < 50:
                extra += 16
                notes.append(f"Marked Heart Rate Abnormality ({hr:.0f} bpm): hemodynamic evaluation indicated.")
            elif hr >= 100:
                extra += 7
                notes.append(f"Tachycardia ({hr:.0f} bpm): correlate with fever, pain, dehydration, or cardiac strain.")

        sbp = vitals.get("sbp")
        if sbp is not None:
            if sbp < 90:
                extra += 28
                notes.append(f"Hypotension (SBP {sbp:.0f} mmHg): urgent shock / resuscitation screening.")
            elif sbp >= 180:
                extra += 20
                notes.append(f"Severe Hypertension (SBP {sbp:.0f} mmHg): evaluate for hypertensive emergency.")

        if age >= 75:
            extra += 6
            notes.append(f"Age risk modifier ({age} yrs): lower threshold for inpatient observation.")

        return extra, notes

    @staticmethod
    def _triage_from_score(score: int) -> tuple:
        score = max(10, min(100, int(score)))
        if score >= 80:
            return "Level 2 (Emergent / Immediate Bedside Evaluation)", "#ef4444", score
        if score >= 60:
            return "Level 3 (Urgent / 30-60 min evaluation)", "#f97316", score
        if score >= 40:
            return "Level 4 (Semi-Urgent / Routine Physician Follow-up)", "#eab308", score
        return "Level 5 (Non-Urgent / Routine Monitoring)", "#10b981", score

    def _optional_gemini_synthesis(
        self,
        image_finding: str,
        image_confidence: float,
        biomarkers: List[Dict[str, Any]],
        patient_profile: Dict[str, Any],
        gemini_api_key: str,
    ) -> Optional[str]:
        try:
            from google import genai
            client = genai.Client(api_key=gemini_api_key.strip())
            abn_text = ", ".join(
                f"{b['name']}={b['value']} {b['unit']} ({b['status']})" for b in biomarkers[:10]
            ) or "None"
            prompt = (
                "You are a clinical decision-support assistant (educational only, not a diagnosis). "
                "Write a concise 3-bullet cross-modal synthesis connecting the imaging finding, abnormal labs, "
                "and patient vitals/complaint.\n"
                f"Patient: {patient_profile.get('age')}yo {patient_profile.get('gender')} | "
                f"Vitals: {patient_profile.get('vitals')} | Complaint: {patient_profile.get('chief_complaint')}\n"
                f"Imaging: {image_finding} ({image_confidence}% confidence)\n"
                f"Abnormal Labs: {abn_text}"
            )
            resp = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
            return resp.text.strip() if resp and resp.text else None
        except Exception:
            return None

    def synthesize_multimodal_assessment(
        self,
        image_analysis: Optional[Dict[str, Any]],
        lab_summary: Optional[Dict[str, Any]],
        patient_profile: Optional[Dict[str, Any]] = None,
        gemini_api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Synthesizes visual features, biochemical biomarkers, vitals, and patient presentation.
        """
        patient_profile = patient_profile or {
            "age": 45,
            "gender": "Unspecified",
            "chief_complaint": "General medical evaluation",
            "vitals": "Normal resting vitals",
        }

        image_finding = image_analysis.get("primary_finding", "Normal") if image_analysis else "Not Provided"
        image_confidence = float(image_analysis.get("primary_confidence", 0.0)) if image_analysis else 0.0
        biomarkers = lab_summary.get("abnormalities", []) if lab_summary else []
        health_index = lab_summary.get("health_index", 100.0) if lab_summary else 100.0

        bio_map = {b["key"]: b for b in biomarkers}
        finding_l = image_finding.lower()

        correlations: List[str] = []
        differentials: List[Dict[str, Any]] = []
        recommended_actions: List[str] = []
        base_score = 20

        # ---- 1. Pulmonology / Chest X-Ray Rules ----
        wbc_item = bio_map.get("wbc")
        crp_item = bio_map.get("crp")
        esr_item = bio_map.get("esr")
        d_dimer_item = bio_map.get("d_dimer")

        if "pneumonia" in finding_l or "infiltrate" in finding_l or "consolidation" in finding_l:
            infl_high = any(
                item and item["status"] in ("High", "Critical High")
                for item in (wbc_item, crp_item, esr_item)
            )
            if infl_high:
                correlations.append(
                    f"Strong Concordance: Pulmonary opacity ({image_finding}) matches elevated inflammatory markers "
                    f"(WBC: {wbc_item['value'] if wbc_item else 'N/A'}, CRP: {crp_item['value'] if crp_item else 'N/A'}), "
                    "strongly supporting acute infectious pneumonia."
                )
                differentials.extend([
                    {"diagnosis": "Community-Acquired Bacterial Pneumonia (CAP)", "probability": 94, "urgency": "Urgent"},
                    {"diagnosis": "Viral / Atypical Bronchopneumonia", "probability": 68, "urgency": "Moderate"},
                    {"diagnosis": "Post-Obstructive Atelectasis", "probability": 32, "urgency": "Moderate"},
                ])
                recommended_actions.append("Consider CURB-65 / PSI severity scoring, blood cultures if febrile, and empiric antibiotic review.")
                base_score = max(base_score, 66)
            else:
                correlations.append(f"Pulmonary opacity ({image_finding}) noted without marked leukocytosis or CRP surge.")
                differentials.extend([
                    {"diagnosis": "Resolving / Early Pneumonitis", "probability": 72, "urgency": "Moderate"},
                    {"diagnosis": "Aspiration or Non-Infectious Infiltrate", "probability": 55, "urgency": "Moderate"},
                ])
                base_score = max(base_score, 52)

        if "pneumothorax" in finding_l:
            correlations.append(
                "Critical Thoracic Finding: Radiographic pneumothorax requires immediate bedside respiratory and tension-physiology assessment."
            )
            differentials.extend([
                {"diagnosis": "Spontaneous or Secondary Pneumothorax", "probability": 91, "urgency": "Emergent"},
                {"diagnosis": "Tension Pneumothorax (rule out clinically)", "probability": 55, "urgency": "Emergent"},
            ])
            recommended_actions.append("Immediate oxygenation monitoring and urgent thoracic / emergency consultation for decompression vs observation.")
            base_score = max(base_score, 84)

        if "effusion" in finding_l:
            albumin_low = bio_map.get("albumin") and bio_map["albumin"]["status"] in ("Low", "Critical Low")
            if albumin_low or (crp_item and crp_item["status"] in ("High", "Critical High")):
                correlations.append(
                    "Pleural effusion correlated with biochemical abnormalities (hypoalbuminemia or elevated CRP) — consider transudative vs exudative etiology."
                )
            else:
                correlations.append("Pleural effusion detected on imaging; evaluate for cardiac, renal, or infectious causes.")
            differentials.extend([
                {"diagnosis": "Pleural Effusion (Congestive vs Parapneumonic)", "probability": 86, "urgency": "Urgent"},
                {"diagnosis": "Compressive Atelectasis", "probability": 48, "urgency": "Moderate"},
            ])
            recommended_actions.append("Evaluate for bedside ultrasound and diagnostic thoracentesis (Light's criteria) if clinically indicated.")
            base_score = max(base_score, 64)

        if "atelectasis" in finding_l:
            correlations.append("Volume loss / atelectasis pattern detected; correlate with postoperative status, mucus plugging, or pleural effusion.")
            differentials.extend([
                {"diagnosis": "Subsegmental / Post-Obstructive Atelectasis", "probability": 78, "urgency": "Moderate"},
                {"diagnosis": "Mucus Plugging or Hypoventilation", "probability": 52, "urgency": "Moderate"},
            ])
            base_score = max(base_score, 46)

        # ---- 2. Cardiovascular Rules ----
        troponin_item = bio_map.get("troponin_i")
        if "cardiomegaly" in finding_l:
            if troponin_item and troponin_item["status"] in ("High", "Critical High"):
                correlations.append(
                    f"Critical Cross-Modal Warning: Radiographic cardiomegaly coupled with elevated Troponin I ({troponin_item['value']} ng/mL) "
                    "indicates acute myocardial strain or decompensated congestive heart failure."
                )
                differentials.extend([
                    {"diagnosis": "Acute Decompensated Heart Failure (ADHF)", "probability": 92, "urgency": "Emergent"},
                    {"diagnosis": "Non-ST Elevation Myocardial Infarction (NSTEMI)", "probability": 76, "urgency": "Emergent"},
                ])
                recommended_actions.append("Obtain serial ECGs, repeat troponins, BNP/NT-proBNP, and urgent cardiology evaluation.")
                base_score = max(base_score, 86)
            else:
                correlations.append("Chronic cardiomegaly pattern with stable cardiac enzymes.")
                differentials.extend([
                    {"diagnosis": "Hypertensive Cardiomyopathy / Left Ventricular Hypertrophy", "probability": 84, "urgency": "Moderate"},
                    {"diagnosis": "Valvular Heart Disease / Pericardial Effusion", "probability": 48, "urgency": "Moderate"},
                ])
                base_score = max(base_score, 58)
        elif troponin_item and troponin_item["status"] in ("High", "Critical High"):
            correlations.append(
                f"Elevated Troponin I ({troponin_item['value']} ng/mL) detected independently of radiographic cardiomegaly — evaluate for ACS/myocardial injury."
            )
            differentials.append({"diagnosis": "Acute Coronary Syndrome / Myocardial Injury", "probability": 82, "urgency": "Emergent"})
            base_score = max(base_score, 80)

        if d_dimer_item and d_dimer_item["status"] in ("High", "Critical High"):
            correlations.append(
                f"Elevated D-Dimer ({d_dimer_item['value']} {d_dimer_item['unit']}): consider thromboembolic risk stratification (Wells score)."
            )
            differentials.append({"diagnosis": "Venous Thromboembolism / Pulmonary Embolism (rule out)", "probability": 68, "urgency": "Urgent"})
            base_score = max(base_score, 66)

        # ---- 3. Dermatology Rules ----
        if "melanoma" in finding_l or "basal cell" in finding_l or "dermoscopic" in finding_l:
            correlations.append(
                "Dermoscopic morphology exhibits atypical pigmented features warranting structured ABCDE evaluation and biopsy consideration."
            )
            differentials.extend([
                {"diagnosis": "Atypical Dysplastic Nevus vs. Invasive Cutaneous Melanoma", "probability": 88, "urgency": "High"},
                {"diagnosis": "Pigmented Basal Cell Carcinoma", "probability": 45, "urgency": "Moderate"},
            ])
            recommended_actions.append("Arrange urgent outpatient dermatology referral for excisional biopsy evaluation.")
            base_score = max(base_score, 62)

        # ---- 4. Neurology / Brain MRI Rules ----
        if "hyperintensity" in finding_l or "edema" in finding_l or "lesion" in finding_l or "ischemic" in finding_l:
            correlations.append(
                "Focal intracranial signal abnormality identified on neuroimaging, requiring prompt neurological deficit screening."
            )
            differentials.extend([
                {"diagnosis": "Subacute Cerebral Ischemia / Small Vessel Disease", "probability": 81, "urgency": "Urgent"},
                {"diagnosis": "Intracranial Space-Occupying Lesion / Demyelination", "probability": 64, "urgency": "Urgent"},
            ])
            recommended_actions.append("Obtain urgent neurology consultation, coagulation profile, and vascular imaging as indicated.")
            base_score = max(base_score, 82)

        # ---- 5. CT Scan Rules ----
        if any(k in finding_l for k in ("hyperdense", "nodule", "fracture", "fluid collection", "acute inflammation")):
            if "fracture" in finding_l:
                correlations.append("CT finding suggests cortical disruption / fracture — correlate with point tenderness and neurovascular status.")
                differentials.append({"diagnosis": "Acute Osseous Fracture / Trauma", "probability": 86, "urgency": "Urgent"})
                base_score = max(base_score, 70)
            elif "nodule" in finding_l or "hyperdense" in finding_l:
                correlations.append("CT hyperdense focus / nodule detected; correlate with prior imaging and clinical risk factors (Fleischner criteria).")
                differentials.append({"diagnosis": "Indeterminate Pulmonary/Tissue Nodule", "probability": 74, "urgency": "Moderate"})
                base_score = max(base_score, 54)
            else:
                correlations.append(f"CT abnormality ({image_finding}) detected; correlate with inflammatory and organ-specific labs.")
                differentials.append({"diagnosis": "Focal Inflammatory / Fluid Collection Process", "probability": 72, "urgency": "Moderate"})
                base_score = max(base_score, 58)

        # ---- 6. Histopathology Rules ----
        if any(k in finding_l for k in ("dysplasia", "atypical cellular", "histopath")):
            correlations.append(
                f"Histopathology pattern ({image_finding}) indicates atypical cellular architecture requiring formal pathologist grading and staging."
            )
            differentials.extend([
                {"diagnosis": "High-Grade Dysplasia / Neoplastic Transformation", "probability": 84, "urgency": "High"},
                {"diagnosis": "Reactive Atypia Secondary to Chronic Inflammation", "probability": 46, "urgency": "Moderate"},
            ])
            recommended_actions.append("Request multidisciplinary tumor board / senior pathologist review and immunohistochemistry panel.")
            base_score = max(base_score, 66)

        # ---- 7. Cross-Modal Lab-Driven Organ Rules ----
        creat = bio_map.get("creatinine")
        egfr = bio_map.get("egfr")
        if (creat and creat["status"] in ("High", "Critical High")) or (egfr and egfr["status"] in ("Low", "Critical Low")):
            correlations.append(
                f"Renal Impairment Signal: Creatinine={creat['value'] if creat else 'N/A'}, eGFR={egfr['value'] if egfr else 'N/A'} "
                "— adjust renally cleared medications and screen for cardiorenal or diabetic nephropathy."
            )
            if not any("Renal" in d["diagnosis"] or "Kidney" in d["diagnosis"] for d in differentials):
                differentials.append({"diagnosis": "Acute Kidney Injury (AKI) vs Chronic Kidney Disease (CKD)", "probability": 76, "urgency": "Moderate"})
            base_score = max(base_score, 56 if (egfr and egfr["value"] < 45) else 46)

        alt = bio_map.get("alt")
        ast = bio_map.get("ast")
        bili = bio_map.get("bilirubin_total")
        if any(x and x["status"] in ("High", "Critical High") for x in (alt, ast, bili)):
            correlations.append(
                "Hepatic Injury Signal: Elevated transaminases or bilirubin detected — evaluate viral, drug-induced, metabolic, or obstructive etiologies."
            )
            differentials.append({"diagnosis": "Hepatocellular Injury / Cholestatic Process", "probability": 72, "urgency": "Moderate"})
            base_score = max(base_score, 52)

        glu = bio_map.get("glucose")
        hba1c = bio_map.get("hba1c")
        if (glu and glu["status"] in ("High", "Critical High")) or (hba1c and hba1c["status"] in ("High", "Critical High")):
            correlations.append("Glycemic Derangement: Elevated glucose/HbA1c supports screening for diabetes mellitus and metabolic syndrome.")
            differentials.append({"diagnosis": "Hyperglycemia / Possible Diabetes Mellitus", "probability": 74, "urgency": "Moderate"})
            base_score = max(base_score, 44)

        hb = bio_map.get("hemoglobin")
        if hb and hb["status"] in ("Low", "Critical Low"):
            correlations.append(f"Anemia Signal: Hemoglobin {hb['value']} {hb['unit']} ({hb['status']}). Evaluate MCV, iron studies, and bleeding risk.")
            base_score = max(base_score, 72 if hb["severity"] == "Critical" else 48)

        # ---- 8. Vitals & Age Modifier ----
        vitals = _parse_vitals(str(patient_profile.get("vitals", "")))
        try:
            age = int(patient_profile.get("age", 45))
        except (TypeError, ValueError):
            age = 45
        vitals_extra, vitals_notes = self._score_vitals(vitals, age)
        correlations.extend(vitals_notes)

        # ---- 9. Fallback if no specific pattern matched ----
        if not differentials:
            if len(biomarkers) > 0:
                differentials.extend([
                    {"diagnosis": "Metabolic / Biomarker Derangement", "probability": 75, "urgency": "Moderate"},
                    {"diagnosis": "Subclinical Inflammatory State", "probability": 50, "urgency": "Low"},
                ])
                base_score = max(base_score, 40)
            else:
                differentials.append({
                    "diagnosis": "No acute radiographic or biochemical abnormality detected",
                    "probability": 95,
                    "urgency": "Routine",
                })
                base_score = 15

        triage_level, triage_color, triage_score = self._triage_from_score(base_score + vitals_extra)

        # Deduplicate & sort differentials by probability descending
        seen = set()
        dedup_diffs = []
        for d in sorted(differentials, key=lambda x: x["probability"], reverse=True):
            if d["diagnosis"] not in seen:
                seen.add(d["diagnosis"])
                dedup_diffs.append(d)

        # Optional Gemini synthesis
        ai_narrative = None
        if gemini_api_key and len(gemini_api_key.strip()) > 10:
            ai_narrative = self._optional_gemini_synthesis(
                image_finding, image_confidence, biomarkers, patient_profile, gemini_api_key
            )

        recommended_actions.extend([
            "Correlate current multimodal findings with baseline medical history and physical exam.",
            "Verify all out-of-range lab markers with repeat fasting/confirmatory panels if clinically indicated.",
            "Maintain appropriate de-identification protocols for all educational datasets.",
            "Schedule specialist consultation (Pulmonology/Cardiology/Dermatology/Neurology) based on primary differential diagnosis.",
        ])

        return {
            "triage_level": triage_level,
            "triage_color": triage_color,
            "triage_score": triage_score,
            "vitals_parsed": vitals,
            "image_primary_finding": image_finding,
            "image_confidence": image_confidence,
            "lab_health_index": health_index,
            "correlations": correlations if correlations else ["No discordant cross-modal conflicts detected."],
            "differential_diagnoses": dedup_diffs,
            "recommended_actions": recommended_actions,
            "ai_narrative": ai_narrative,
            "patient_profile": patient_profile,
        }
