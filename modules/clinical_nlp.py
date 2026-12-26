"""
Lightweight clinical language helpers - no ML models, pure lookup tables.

- MEDICAL_TERMS: plain-English explanations of terms the app can output.
- severity_from_confidence(): rule-based concern tiering.
- build_voice_summary(): patient-friendly spoken summary text.
"""

# Plain-language explanations for every term the app can surface.
MEDICAL_TERMS = {
# Imaging findings
    "normal": "No significant abnormality was detected in this image.",
    "pneumonia": "An infection of the lungs causing inflammation and fluid in the air sacs.",
    "consolidation": "Lung tissue filled with fluid or pus instead of air - often seen in pneumonia.",
    "cardiomegaly": "The heart silhouette appears enlarged on the image - may indicate heart strain or failure.",
    "enlarged cardiomediastinum": "The central chest structures (heart and great vessels) appear wider than normal.",
    "pneumothorax": "Air trapped between the lung and chest wall, partially collapsing the lung.",
    "pleural effusion": "Fluid buildup in the space around the lung, which can compress breathing.",
    "effusion": "Fluid accumulation in a body cavity - here, around the lung.",
    "atelectasis": "Partial collapse or incomplete inflation of a section of the lung.",
    "infiltrate": "A hazy area in the lung suggesting inflammation, infection, or fluid.",
    "infiltration": "Spread of cells or fluid into surrounding tissue - on X-ray appears as a hazy lung area.",
    "pulmonary infiltrate": "An abnormal substance (fluid, cells, or material) seen inside the lung on imaging.",
    "lung opacity": "Any area in the lung that appears whiter/denser than normal air-filled tissue.",
    "lung lesion": "A focal abnormal area in the lung that may need further evaluation.",
    "nodule": "A small, rounded growth or spot in the lung - usually evaluated by size and stability.",
    "mass": "A larger, defined abnormal growth in the lung requiring further workup.",
    "hernia": "Protrusion of an organ or tissue through an abnormal opening - on chest X-ray may indicate diaphragm eventration.",
    "emphysema": "Chronic lung condition where air sacs are damaged, reducing lung elasticity.",
    "fibrosis": "Scarring of lung tissue, which can reduce lung function.",
    "edema": "Swelling caused by excess fluid - in the lungs (pulmonary edema) it impairs oxygen exchange.",
    "fracture": "A break in a bone - on chest X-ray may involve ribs or spine.",
    "pleural thickening": "Thickening of the membrane lining the lung and chest wall.",
    "melanoma": "The most serious type of skin cancer, arising from pigment-producing cells.",
    "nevus": "A benign (non-cancerous) mole or birthmark.",
    "basal cell carcinoma": "The most common and least aggressive type of skin cancer.",
    "seborrheic keratosis": "A common, harmless skin growth that looks waxy or stuck-on.",
    "actinic keratosis": "A rough, scaly patch caused by sun damage - considered pre-cancerous.",
    "lesion": "Any abnormal area of tissue, either on the skin surface or inside the body.",
    "hyperintensity": "An area that appears brighter than surrounding tissue on MRI - can indicate fluid, tumor, or inflammation.",
    "mass effect": "Pressure exerted by a lesion on surrounding brain structures.",
    "ventricular asymmetry": "The brain's fluid-filled spaces appear unequal in size - may suggest hydrocephalus.",
    "gliosis": "Scarring or hardening of brain tissue, often from prior injury or stroke.",
    "ischemic": "Related to reduced blood flow - ischemic changes suggest stroke or poor circulation.",
    "edema / mass effect": "Brain swelling with pressure on surrounding structures - a potentially serious finding.",
    "hyperdense focus": "An area appearing whiter (denser) than surroundings on CT - could be calcification, bone, or acute blood.",
    "inflammation": "The body's response to injury or infection - shows as swelling, redness, or heat.",
    "fluid collection": "An enclosed pocket of fluid in the body - may be a cyst, abscess, or effusion.",
    "fracture / disruption": "A break or interruption in normal bone or tissue structure.",
    "dysplasia": "Abnormal development of cells - mild dysplasia is often reversible, high-grade may progress to cancer.",
    "proliferation": "Increased growth or multiplication of cells beyond normal rates.",
    "inflammatory infiltrate": "An accumulation of immune cells in tissue, indicating inflammation or infection.",
# Biomarkers
    "wbc": "White Blood Cell count - elevated suggests infection or inflammation.",
    "hemoglobin": "The protein in red blood cells that carries oxygen - low values suggest anemia.",
    "rbc": "Red Blood Cell count - carries oxygen throughout the body.",
    "platelets": "Cell fragments that help blood clot - low values increase bleeding risk.",
    "hematocrit": "The proportion of blood volume made up of red blood cells.",
    "glucose": "Blood sugar level - elevated may indicate diabetes or stress response.",
    "hba1c": "Average blood sugar over the past ~3 months - used to diagnose and monitor diabetes.",
    "creatinine": "A waste product filtered by the kidneys - elevated levels suggest reduced kidney function.",
    "bun": "Blood Urea Nitrogen - another marker of kidney function.",
    "egfr": "Estimated Glomerular Filtration Rate - a calculated measure of kidney function.",
    "sodium": "A key electrolyte - imbalances affect nerve and muscle function.",
    "potassium": "A key electrolyte - abnormal levels can affect heart rhythm.",
    "calcium": "A mineral essential for bones, muscles, and nerve function.",
    "alt": "Alanine Aminotransferase - a liver enzyme; elevated suggests liver stress.",
    "ast": "Aspartate Aminotransferase - a liver/heart enzyme marker.",
    "alp": "Alkaline Phosphatase - elevated in liver or bone conditions.",
    "bilirubin": "A bile pigment - elevated causes jaundice and suggests liver or bile duct issues.",
    "albumin": "A protein made by the liver - low levels suggest liver disease or malnutrition.",
    "total cholesterol": "Total fat-like substance in blood - a cardiovascular risk marker.",
    "ldl": "Low-Density Lipoprotein ('bad'cholesterol) - builds up in arteries.",
    "hdl": "High-Density Lipoprotein ('good'cholesterol) - helps remove artery plaque.",
    "triglycerides": "A type of blood fat - high levels increase heart disease risk.",
    "crp": "C-Reactive Protein - a marker of inflammation anywhere in the body.",
    "esr": "Erythrocyte Sedimentation Rate - a non-specific marker of inflammation.",
    "troponin": "A protein released when heart muscle is damaged - key marker for heart attack.",
    "d-dimer": "A clot breakdown product - elevated suggests possible blood clot formation.",
    "tsh": "Thyroid Stimulating Hormone - regulates thyroid hormone levels.",
}


def explain_term(term: str):
    """
    Returns a plain-language explanation for a term, or None if unknown.
    Matching is case-insensitive and tolerant of punctuation/underscores.
    """
    if not term:
        return None
    key = term.lower().replace("_", "").replace("/", "").strip()
    key = "".join(key.split())
    if key in MEDICAL_TERMS:
        return MEDICAL_TERMS[key]
# try substring match for compound labels like "Pneumonia / Consolidation"
    for k, v in MEDICAL_TERMS.items():
        if k in key or key in k:
            return v
    return None


def severity_from_confidence(confidence_pct: float):
    """
    Rule-based concern tier from a model confidence percentage.
    Returns (label, badge_css_class).
    """
    if confidence_pct >= 50:
        return "High Concern", "badge-critical"
    if confidence_pct >= 25:
        return "Moderate", "badge-high"
    return "Low", "badge-normal"


def build_voice_summary(fusion_result: dict, img_findings: dict,
                        lab_summary: dict, abnormal_biomarkers: list) -> str:
    """
    Builds a plain-English spoken summary for the browser SpeechSynthesis API.
    """
    parts = ["Clinical analysis summary."]

    triage = fusion_result.get("triage_level", "Unknown")
    parts.append(f"Triage stratification: {triage}.")

    primary = img_findings.get("primary_finding")
    conf = img_findings.get("primary_confidence", 0)
    if primary and primary != "No Image Provided":
        parts.append(f"Primary imaging finding: {primary}, at {conf} percent confidence.")

    diffs = fusion_result.get("differential_diagnoses", [])[:3]
    if diffs:
        names = ", ".join(d["diagnosis"] for d in diffs)
        parts.append(f"Top differential diagnoses: {names}.")

    corr = fusion_result.get("correlations", [])
    if corr:
        parts.append("Key correlations: "+ corr[0] + ".")

    if abnormal_biomarkers:
        names = ", ".join(b["name"] for b in abnormal_biomarkers[:4])
        parts.append(f"Abnormal biomarkers requiring attention: {names}.")

    return " ".join(parts)


def speech_html(text: str, button_label: str = "Listen to Summary") -> str:
    """
    Returns self-contained HTML/JS for a browser SpeechSynthesis button.
    Uses the device's built-in voices - no downloads, no server load.
    """
    import json
    safe_text = json.dumps(text)
    return f"""
    <button id="voice-btn"style="
        background:#0d9488;color:#fff;border:none;border-radius:8px;
        padding:10px 18px;font-weight:600;cursor:pointer;font-size:14px;">
        {button_label}
    </button>
    <span id="voice-status"style="margin-left:10px;font-size:13px;color:#64748b;"></span>
    <script>
    (function() {{
        var btn = document.getElementById('voice-btn');
        var status = document.getElementById('voice-status');
        var speaking = false;
        btn.onclick = function() {{
            if (speaking) {{
                speechSynthesis.cancel();
                speaking = false;
                status.textContent = '';
                btn.textContent = '{button_label}';
                return;
            }}
            var u = new SpeechSynthesisUtterance({safe_text});
            u.rate = 0.95;
            u.onend = function() {{ speaking = false; status.textContent=''; btn.textContent='{button_label}'; }};
            u.onerror = function() {{ speaking = false; status.textContent='Voice unavailable in this browser.'; btn.textContent='{button_label}'; }};
            speaking = true;
            btn.textContent = 'Stop';
            status.textContent = 'Speaking...';
            speechSynthesis.speak(u);
        }};
    }})();
    </script>
    """


BIOMARKER_MEANINGS = {
    "hemoglobin": ("Low oxygen-carrying capacity (anemia)", "Elevated red cell mass (polycythemia/dehydration)"),
    "wbc": ("Low immune cell count (leukopenia)", "Active infection, inflammation, or stress response"),
    "rbc": ("Reduced red blood cells (anemia)", "Elevated red blood cell count"),
    "platelets": ("Increased bleeding risk (thrombocytopenia)", "Reactive thrombocytosis / clotting risk"),
    "hematocrit": ("Low red cell proportion / anemia", "Hemoconcentration or polycythemia"),
    "glucose": ("Low blood sugar (hypoglycemia)", "Hyperglycemia / diabetes screening indicated"),
    "hba1c": ("Below typical glycemic range", "Elevated 3-month average glucose (prediabetes/diabetes)"),
    "creatinine": ("Low muscle mass / overhydration", "Impaired kidney filtration (AKI/CKD screen)"),
    "bun": ("Low protein / overhydration", "Azotemia, dehydration, or renal impairment"),
    "egfr": ("Reduced kidney filtration rate", "Normal/high filtration"),
    "sodium": ("Hyponatremia (fluid overload / SIADH / loss)", "Hypernatremia (free water deficit)"),
    "potassium": ("Hypokalemia (arrhythmia / cramp risk)", "Hyperkalemia (cardiac rhythm risk — check ECG)"),
    "calcium": ("Hypocalcemia", "Hypercalcemia (parathyroid / malignancy screen)"),
    "alt": ("Normal/low transaminase", "Hepatocellular injury / liver inflammation"),
    "ast": ("Normal/low transaminase", "Liver, cardiac, or muscle cellular injury"),
    "alp": ("Low alkaline phosphatase", "Biliary obstruction / cholestasis or bone turnover"),
    "bilirubin_total": ("Normal bilirubin", "Hyperbilirubinemia (cholestasis, hemolysis, or liver disease)"),
    "albumin": ("Hypoalbuminemia (malnutrition, liver, or nephrotic loss)", "Dehydration"),
    "total_cholesterol": ("Low cholesterol", "Elevated cardiovascular lipid burden"),
    "ldl": ("Optimal LDL", "Elevated atherogenic cholesterol (ASCVD risk)"),
    "hdl": ("Low protective HDL (increased CV risk)", "Cardioprotective HDL level"),
    "triglycerides": ("Normal triglycerides", "Hypertriglyceridemia (metabolic / pancreatitis risk)"),
    "crp": ("No significant systemic inflammation", "Active acute inflammation or bacterial infection"),
    "esr": ("Normal sedimentation rate", "Systemic inflammatory or autoimmune activity"),
    "troponin_i": ("Normal cardiac troponin", "Myocardial injury / strain (rule out ACS/CHF)"),
    "d_dimer": ("Low thrombosis likelihood", "Fibrin degradation (rule out VTE/PE or inflammation)"),
    "tsh": ("Possible hyperthyroidism", "Possible hypothyroidism"),
}


def explain_biomarker(key: str, status: str) -> str:
    """Returns a concise 1-line clinical meaning for a biomarker given its status."""
    if status == "Normal":
        return "Within reference range"
    pair = BIOMARKER_MEANINGS.get(key)
    if not pair:
        return "Out of reference range — correlate clinically"
    low_msg, high_msg = pair
    return low_msg if "Low" in status else high_msg
