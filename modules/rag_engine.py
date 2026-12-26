import os
import numpy as np
from typing import List, Dict, Any, Optional

# Clinical knowledge documents for default indexing
DEFAULT_CLINICAL_GUIDELINES = [
    {
        "id": "nih-cxr-pneumonia",
        "title": "NIH / ATS Guidelines on Community-Acquired Pneumonia (CAP)",
        "modality": "chest_xray",
        "category": "Pulmonology",
        "content": (
            "Community-Acquired Pneumonia is characterized on chest radiography by focal consolidation, "
            "air bronchograms, or patchy alveolar infiltrates typically localized to one or more lobes. "
            "Laboratory hallmarks include leukocytosis (WBC > 11.0 x 10^3/uL), elevated C-reactive protein (CRP > 10 mg/L), "
            "and elevated ESR. First-line management includes empirical macrolide or beta-lactam therapy depending on severity "
            "stratified by CURB-65 or PSI scores."
        )
    },
    {
        "id": "aha-cardiomegaly-chf",
        "title": "AHA/ACC Heart Failure & Cardiomegaly Diagnostic Criteria",
        "modality": "chest_xray",
        "category": "Cardiology",
        "content": (
            "Cardiomegaly on a standard posteroanterior (PA) chest radiograph is defined by a cardiothoracic ratio (CTR) "
            "exceeding 0.50 (50%). Radiographic signs of congestive failure include pulmonary vascular cephalization, "
            "Kerley B lines (interstitial edema), and bilateral pleural effusions. Laboratory evaluation warrants serum Troponin, "
            "NT-proBNP, Comprehensive Metabolic Panel, and renal function markers (BUN, Creatinine)."
        )
    },
    {
        "id": "ada-diabetes-nephropathy",
        "title": "ADA Standards of Medical Care in Diabetes & Diabetic Nephropathy",
        "modality": "lab_report",
        "category": "Endocrinology / Nephrology",
        "content": (
            "Type 2 Diabetes Mellitus is diagnosed with Fasting Plasma Glucose >= 126 mg/dL or HbA1c >= 6.5%. "
            "Target HbA1c for non-pregnant adults is generally < 7.0%. Diabetic Kidney Disease (DKD) is screened via urinary "
            "albumin-to-creatinine ratio (uACR) and estimated GFR (eGFR). An eGFR < 60 mL/min/1.73m2 or serum creatinine > 1.3 mg/dL "
            "indicates progressive renal compromise requiring SGLT2 inhibitors or ACEi/ARB therapy."
        )
    },
    {
        "id": "aad-dermoscopy-melanoma",
        "title": "American Academy of Dermatology (AAD) Dermoscopy & ABCD Criteria",
        "modality": "skin_dermoscopy",
        "category": "Dermatology",
        "content": (
            "Melanocytic skin lesions must be evaluated using the dermatologic ABCD rule: "
            "A - Asymmetry in 1 or 2 axes; B - Border irregularity or scalloping; C - Color variegation (>=3 shades of brown, black, red, white); "
            "D - Diameter > 6 mm; E - Evolution or rapid change. Dermoscopic structures including atypical pigment network, "
            "blue-white veil, and irregular streaks warrant urgent excisional biopsy with 1-2 mm margins for histopathological staging."
        )
    },
    {
        "id": "aan-brain-mri-stroke",
        "title": "AAN Guidelines on Acute Ischemic Stroke & Brain Lesions",
        "modality": "brain_mri",
        "category": "Neurology",
        "content": (
            "Magnetic Resonance Imaging (MRI) is the gold standard for acute cerebral ischemia (Diffusion Weighted Imaging / DWI hyperintensity) "
            "and intracranial space-occupying lesions. Signal abnormalities with surrounding vasogenic edema, midline shift > 5 mm, "
            "or ventricular effacement require emergent neurosurgical or neurocritical consultation. Routine labs must include Coagulation panel (PT/INR, aPTT), "
            "electrolytes, lipid profile, and blood glucose to rule out metabolic mimics."
        )
    },
    {
        "id": "kdigo-ckd-stages",
        "title": "KDIGO Clinical Practice Guideline for Chronic Kidney Disease",
        "modality": "lab_report",
        "category": "Nephrology",
        "content": (
            "CKD is classified based on Cause, GFR category (G1: >=90, G2: 60-89, G3a: 45-59, G3b: 30-44, G4: 15-29, G5: <15 mL/min/1.73m2), "
            "and Albuminuria category. Serum creatinine and BUN monitoring are essential. Potassium management is critical in Stage 3b-5 "
            "to prevent fatal hyperkalemia arrhythmias."
        )
    },
    {
        "id": "easl-liver-disease",
        "title": "EASL Guidelines on Elevated Transaminases & Hepatic Dysfunction",
        "modality": "lab_report",
        "category": "Gastroenterology / Hepatology",
        "content": (
            "Elevations in ALT and AST (> 3x upper limit of normal) signify acute hepatocellular injury, viral hepatitis, toxic ingestions, "
            "or nonalcoholic steatohepatitis (NASH). An AST/ALT ratio > 2.0 frequently suggests alcoholic liver disease, whereas AST/ALT < 1.0 "
            "is typical in non-alcoholic fatty liver disease. Total bilirubin > 2.0 mg/dL accompanied by ALP elevation indicates biliary obstruction or cholestasis."
        )
    },
    {
        "id": "anemia-cbc-interpretation",
        "title": "Anemia Evaluation & CBC Interpretation (ASH Guidelines)",
        "modality": "lab_report",
        "category": "Hematology",
        "content": (
            "Anemia is defined as hemoglobin below 12.0 g/dL in women and 13.0 g/dL in men (WHO thresholds vary by age). "
            "Classification is microcytic (low MCV: iron deficiency, thalassemia), normocytic (acute blood loss, chronic disease, hemolysis), "
            "or macrocytic (B12/folate deficiency, alcohol, hypothyroidism). Workup includes reticulocyte count, iron studies (ferritin, TIBC), "
            "B12, folate, and peripheral smear. Symptomatic anemia (Hb < 7-8 g/dL) or hemodynamic compromise warrants transfusion evaluation."
        )
    },
    {
        "id": "electrolyte-disturbances",
        "title": "Electrolyte Disorders - Sodium & Potassium (UpToDate / Nephrology Consensus)",
        "modality": "lab_report",
        "category": "Nephrology / Critical Care",
        "content": (
            "Hyponatremia (Na < 135 mEq/L) causes cerebral edema and seizures if acute (< 48h); correction must not exceed 8-10 mEq/L per 24h "
            "to avoid osmotic demyelination. Hypernatremia (Na > 145) reflects water deficit. Hyperkalemia (K > 5.2 mEq/L) is cardiotoxic - "
            "ECG changes (peaked T waves, widened QRS) require emergent calcium gluconate, insulin-dextrose, and dialysis evaluation. "
            "Hypokalemia (K < 3.5) predisposes to arrhythmias and requires repletion guided by magnesium status."
        )
    },
    {
        "id": "aha-lipid-ascvd",
        "title": "AHA/ACC Cholesterol Guidelines & ASCVD Risk",
        "modality": "lab_report",
        "category": "Cardiology",
        "content": (
            "The lipid panel comprises Total Cholesterol, LDL-C, HDL-C, and Triglycerides. LDL-C is the primary treatment target: "
            "<100 mg/dL for primary prevention, <70 mg/dL for established ASCVD or very high risk. HDL-C > 40 mg/dL (men) / >50 mg/dL (women) "
            "is protective; low HDL is an independent risk factor. Triglycerides > 150 mg/dL indicate hypertriglyceridemia; severe elevation "
            "(>500 mg/dL) risks pancreatitis. 10-year ASCVD risk should be calculated to guide statin therapy intensity."
        )
    },
    {
        "id": "thyroid-tsh-interpretation",
        "title": "Thyroid Function Testing & TSH Interpretation (ATA Guidelines)",
        "modality": "lab_report",
        "category": "Endocrinology",
        "content": (
            "TSH (reference ~0.4-4.0 uIU/mL) is the most sensitive screening test for thyroid dysfunction. TSH elevated with low free T4 indicates "
            "primary hypothyroidism; TSH suppressed with elevated free T4/T3 indicates hyperthyroidism (Graves disease, toxic nodules). "
            "Subclinical hypothyroidism (high TSH, normal T4) warrants repeat testing in 2-3 months before treatment unless symptomatic, "
            "pregnant, or TSH > 10 uIU/mL. Confirmatory testing includes Free T4, Free T3, and thyroid peroxidase antibodies."
        )
    },
    {
        "id": "coagulation-d-dimer-vte",
        "title": "Coagulation Markers & Venous Thromboembolism (ASH Guidelines)",
        "modality": "lab_report",
        "category": "Hematology / Emergency",
        "content": (
            "D-Dimer is a fibrin degradation product elevated in thrombosis but also in infection, inflammation, malignancy, and pregnancy - "
            "a normal D-Dimer (< 0.5 ug/mL) helps exclude VTE in low-probability patients. Elevated D-Dimer mandates compression ultrasound "
            "or CT angiography. Other coagulation markers: PT/INR (warfarin monitoring, liver synthetic function), aPTT (heparin monitoring, "
            "intrinsic pathway), fibrinogen (consumption in DIC). Wells score guides pretest probability for DVT/PE."
        )
    },
    {
        "id": "hypoxemia-spo2-interpretation",
        "title": "Oxygenation Assessment - SpO2, ABG & Hypoxemia (ATS Guidelines)",
        "modality": "chest_xray",
        "category": "Pulmonology / Critical Care",
        "content": (
            "Normal SpO2 is 95-100% on room air. SpO2 90-94% indicates mild hypoxemia, 86-89% moderate (requires supplemental oxygen), "
            "and < 85% severe (respiratory failure risk). The A-a gradient helps distinguish hypoventilation from V/Q mismatch or shunt. "
            "PaO2/FiO2 ratio < 300 defines ARDS severity. Chest imaging findings must be correlated with oxygenation: consolidation with "
            "hypoxemia suggests pneumonia; effusion with hypoxemia suggests compressive atelectasis."
        )
    }
]

class MedicalRAGEngine:
    """
    RAG (Retrieval-Augmented Generation) Knowledge Engine for Clinical Guidelines and Protocols.
    Uses ChromaDB and Sentence-Transformers with graceful vector/semantic fallback.
    """

    def __init__(self, persist_dir: str = "./chroma_db"):
        self.persist_dir = persist_dir
        self.collection = None
        self.encoder = None
        self.documents = DEFAULT_CLINICAL_GUIDELINES
        self._initialize_retriever()

    def _initialize_retriever(self):
        """Initializes ChromaDB collection and sentence embeddings."""
        try:
            import chromadb
            from chromadb.config import Settings
            
            client = chromadb.Client(Settings(anonymized_telemetry=False, is_persistent=False))
            self.collection = client.create_collection(
                name="clinical_knowledge_base",
                metadata={"hnsw:space": "cosine"}
            )
            
# Load documents into ChromaDB
            ids = [doc["id"] for doc in self.documents]
            texts = [f"{doc['title']}\nCategory: {doc['category']}\nModality: {doc['modality']}\n{doc['content']}"for doc in self.documents]
            metadatas = [{"title": doc["title"], "category": doc["category"], "modality": doc["modality"]} for doc in self.documents]
            
            self.collection.add(
                documents=texts,
                ids=ids,
                metadatas=metadatas
            )
        except Exception:
            self.collection = None

    def query_guidelines(self, query_text: str, n_results: int = 3, filter_modality: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Retrieves top relevant clinical guidelines for a query.
        """
        if self.collection:
            try:
                where_clause = {"modality": filter_modality} if filter_modality else None
                results = self.collection.query(
                    query_texts=[query_text],
                    n_results=min(n_results, len(self.documents)),
                    where=where_clause
                )
                
                retrieved = []
                if results and "documents"in results and results["documents"]:
                    docs = results["documents"][0]
                    metas = results["metadatas"][0] if "metadatas"in results else [{}]*len(docs)
                    distances = results["distances"][0] if "distances"in results and results["distances"] else [0.2]*len(docs)
                    
                    for doc_text, meta, dist in zip(docs, metas, distances):
                        sim_score = max(0.0, min(1.0, 1.0 - (dist if dist is not None else 0.5)))
                        retrieved.append({
                            "title": meta.get("title", "Clinical Protocol"),
                            "category": meta.get("category", "General Medicine"),
                            "modality": meta.get("modality", "all"),
                            "content": doc_text,
                            "relevance_score": round(float(sim_score * 100), 1)
                        })
                    return retrieved
            except Exception:
                pass

# Fallback keyword matching
        q_words = set(query_text.lower().split())
        scored_docs = []
        for doc in self.documents:
            if filter_modality and doc["modality"] not in (filter_modality, "all", "lab_report"):
                continue
            doc_words = set((doc["title"] + ""+ doc["content"]).lower().split())
            intersection = len(q_words.intersection(doc_words))
            score = (intersection / (len(q_words) + 1e-5)) * 100
            scored_docs.append((score, doc))
            
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "title": doc["title"],
                "category": doc["category"],
                "modality": doc["modality"],
                "content": doc["content"],
                "relevance_score": round(min(98.0, max(55.0, score * 1.5 + 40)), 1)
            }
            for score, doc in scored_docs[:n_results]
        ]

    def add_custom_document(
        self,
        title: str,
        content: str,
        category: str = "Custom Guideline",
        modality: str = "all",
    ) -> Dict[str, Any]:
        """
        Adds a user-uploaded clinical guideline document into both the in-memory store
        and ChromaDB collection (if active).
        """
        clean_content = (content or "").strip()
        if not clean_content:
            raise ValueError("Document content is empty.")

        doc_id = f"custom-{len(self.documents) + 1}"
        # Keep chunk size reasonable for embedding/retrieval
        chunk = clean_content[:4000]
        doc = {
            "id": doc_id,
            "title": title.strip() or f"Custom Guideline {len(self.documents) + 1}",
            "modality": modality,
            "category": category,
            "content": chunk,
        }
        self.documents.append(doc)

        if self.collection is not None:
            try:
                text = f"{doc['title']}\nCategory: {doc['category']}\nModality: {doc['modality']}\n{doc['content']}"
                self.collection.add(
                    documents=[text],
                    ids=[doc_id],
                    metadatas=[{"title": doc["title"], "category": doc["category"], "modality": doc["modality"]}],
                )
            except Exception:
                pass
        return doc

    @staticmethod
    def _normalize_query(text: str) -> str:
        """Expands common shorthand in user questions for better semantic/keyword matching."""
        import re
        replacements = {
            r"\bwt\b": "what",
            r"\bwht\b": "what",
            r"\bsld\b": "should",
            r"\bshd\b": "should",
            r"\bmeds\b": "medication treatment",
            r"\bmedicines?\b": "medication treatment therapy",
            r"\bdrugs?\b": "medication treatment therapy",
            r"\bu\b": "you",
            r"\br\b": "are",
            r"\bplz\b": "please",
        }
        out = text.lower()
        for pat, rep in replacements.items():
            out = re.sub(pat, rep, out)
        return out

    def ask_ai_assistant(self, query: str, context_findings: str = "", gemini_api_key: Optional[str] = None) -> str:
        """
        Answers clinical inquiries using RAG retrieval + Gemini API (if key provided) or local deterministic synthesis.
        """
        norm_query = self._normalize_query(query)
        # Extract clinical signal from context (imaging, complaint, abnormal labs) without noisy boilerplate
        signal_parts = []
        for line in context_findings.replace(". ", "\n").splitlines():
            low = line.lower()
            if any(k in low for k in ("imaging:", "complaint:", "abnormal labs:")):
                signal_parts.append(line)
        retrieval_query = f"{norm_query} {' '.join(signal_parts) if signal_parts else context_findings}".strip()

        # Retrieve relevant clinical context
        guidelines = self.query_guidelines(retrieval_query, n_results=3)
        guideline_context = "\n\n".join([f"### {g['title']} ({g['category']})\n{g['content']}"for g in guidelines])

# If Gemini API Key is provided, call Google GenAI / Gemini
        if gemini_api_key and len(gemini_api_key.strip()) > 10:
            try:
                from google import genai
                client = genai.Client(api_key=gemini_api_key.strip())
                prompt = (
                    "You are an AI Clinical Decision Support Assistant. Answer the following medical inquiry "
                    "based on the provided patient findings and clinical practice guidelines.\n"
                    "Always include a brief disclaimer that this is for educational purposes only.\n\n"
                    f"PATIENT FINDINGS CONTEXT:\n{context_findings}\n\n"
                    f"CLINICAL GUIDELINES CONTEXT:\n{guideline_context}\n\n"
                    f"USER QUESTION:\n{query}\n\n"
                    "Provide a structured, evidence-based response with bullet points and clinical rationale:"
                )
                response = client.models.generate_content(
                    model="gemini-2.0-flash",
                    contents=prompt,
                )
                if response and response.text:
                    return response.text
            except Exception:
                pass

# Intelligent structured local synthesis
        return self._generate_local_rag_response(query, context_findings, guidelines)

    def _generate_local_rag_response(self, query: str, context_findings: str, guidelines: List[Dict[str, Any]]) -> str:
        """
        Generates a clinical knowledge response without external API keys.
        Tries to directly answer the question using the terminology dictionary
        and lab reference ranges before falling back to guideline synthesis.
        """
        import re
        from modules.clinical_nlp import explain_term, MEDICAL_TERMS
        from modules.constants import LAB_REFERENCE_RANGES

        ql = self._normalize_query(query)
        ctx_l = (context_findings or "").lower()
        res = [
            "### Clinical Knowledge Assistant Response",
            f"**Query:** *{query}*\n"
        ]

        # --- 1. Direct definition / biomarker / treatment answers
        term_hits = []
        for term in sorted(MEDICAL_TERMS.keys(), key=len, reverse=True):
            if re.search(rf"\b{re.escape(term)}\b", ql) and term not in term_hits:
                term_hits.append(term)
            if len(term_hits) >= 3:
                break

        biomarker_hits = []
        for key, ref in LAB_REFERENCE_RANGES.items():
            if re.search(rf"\b{re.escape(key)}\b", ql) or ref["name"].lower() in ql:
                biomarker_hits.append((key, ref))

        is_treatment_q = any(w in ql for w in ("medication", "treatment", "therapy", "antibiotic", "prescribe", "manage", "cure"))

        if term_hits or biomarker_hits or is_treatment_q:
            res.append("#### Direct Answer")
            for term in term_hits[:3]:
                res.append(f"- **{term.title()}**: {MEDICAL_TERMS[term]}")
            for key, ref in biomarker_hits[:3]:
                res.append(
                    f"- **{ref['name']}**: reference range {ref['min']} - {ref['max']} {ref['unit']} "
                    f"({ref['category']}). Values outside this range are flagged as abnormal."
                )
            if is_treatment_q:
                res.append(
                    "- **Educational Notice:** This prototype cannot prescribe medications; a licensed clinician must confirm any prescription based on allergies, renal/hepatic function, and cultures."
                )
                if any(k in ctx_l for k in ("pneumonia", "infiltrate", "consolidation", "cough", "fever")):
                    res.append(
                        "- **Community-Acquired Pneumonia (ATS/IDSA Guideline Reference):** Typical outpatient empiric options include amoxicillin, doxycycline, or a macrolide (e.g., azithromycin) where local resistance is low; inpatient/higher-severity cases typically use a beta-lactam (e.g., ceftriaxone) plus a macrolide or a respiratory fluoroquinolone, along with antipyretics/hydration and supplemental oxygen if SpO2 drops."
                    )
                elif any(k in ctx_l for k in ("cardiomegaly", "heart failure", "troponin")):
                    res.append(
                        "- **Heart Failure / Cardiomegaly (AHA/ACC Guideline Reference):** Guideline-directed medical therapy typically includes an ACEi/ARB/ARNI, an evidence-based beta-blocker, an MRA, and an SGLT2 inhibitor, with loop diuretics (e.g., furosemide) for volume overload/edema."
                    )
                elif any(k in ctx_l for k in ("melanoma", "nevus", "skin", "basal cell")):
                    res.append(
                        "- **Suspicious Skin Lesion (AAD Guideline Reference):** Medications/creams are **not** used before tissue diagnosis; management is prompt excisional biopsy with appropriate clinical margins."
                    )
                elif any(k in ctx_l for k in ("creatinine", "egfr", "kidney")):
                    res.append(
                        "- **Renal Impairment (KDIGO Guideline Reference):** Prioritize nephrotoxin avoidance (e.g., avoid NSAIDs), renal dose adjustment of medications, and ACEi/ARB or SGLT2i review with nephrology."
                    )
                else:
                    res.append(
                        "- **General Guidance:** Management depends on the confirmed etiology; correlate imaging and abnormal labs with a physician before starting targeted therapy."
                    )
            res.append("")

        # --- 2. Patient case integration (no premature 280-char cutoff)
        res.append("#### Patient Case Integration")
        if context_findings:
            res.append(f"- {context_findings}")
        else:
            res.append("- No patient findings were provided with this query. Run a Multimodal Assessment first for case-specific reasoning.")
        res.append("")

# --- 3. Relevant guidelines
        res.append("#### Relevant Clinical Practice Guidelines")
        for g in guidelines:
            res.append(f"- **{g['title']}** [{g['category']}] (Relevance: {g['relevance_score']}%):")
            res.append(f" > {g['content'][:200]}...")
        res.append("")

# --- 4. Tailored next steps
        res.append("#### Suggested Next Steps")
        if biomarker_hits:
            res.append("- Compare the observed values against the reference ranges above and trend them over time.")
        if term_hits:
            res.append("- Correlate the imaging/clinical finding with the patient's symptoms and laboratory results.")
        res.append("- Confirm borderline abnormalities with repeat testing before drawing conclusions.")
        res.append("- Escalate to the appropriate specialist if high-risk criteria are present.")

        return "\n".join(res)
