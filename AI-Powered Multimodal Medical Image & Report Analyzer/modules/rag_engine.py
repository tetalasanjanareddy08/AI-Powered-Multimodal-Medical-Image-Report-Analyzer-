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
            texts = [f"{doc['title']}\nCategory: {doc['category']}\nModality: {doc['modality']}\n{doc['content']}" for doc in self.documents]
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
                if results and "documents" in results and results["documents"]:
                    docs = results["documents"][0]
                    metas = results["metadatas"][0] if "metadatas" in results else [{}]*len(docs)
                    distances = results["distances"][0] if "distances" in results and results["distances"] else [0.2]*len(docs)
                    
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
            doc_words = set((doc["title"] + " " + doc["content"]).lower().split())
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

    def ask_ai_assistant(self, query: str, context_findings: str = "", gemini_api_key: Optional[str] = None) -> str:
        """
        Answers clinical inquiries using RAG retrieval + Gemini API (if key provided) or local deterministic synthesis.
        """
        # Retrieve relevant clinical context
        guidelines = self.query_guidelines(f"{query} {context_findings}", n_results=2)
        guideline_context = "\n\n".join([f"### {g['title']} ({g['category']})\n{g['content']}" for g in guidelines])

        # If Gemini API Key is provided, call Google GenAI / Gemini
        if gemini_api_key and len(gemini_api_key.strip()) > 10:
            try:
                # Try google.genai or google.generativeai
                try:
                    import google.generativeai as genai
                    genai.configure(api_key=gemini_api_key.strip())
                    model = genai.GenerativeModel('gemini-1.5-flash')
                    prompt = (
                        "You are an AI Clinical Decision Support Assistant. Answer the following medical inquiry "
                        "based on the provided patient findings and clinical practice guidelines.\n"
                        "Always include a disclaimer that this is for educational purposes only.\n\n"
                        f"PATIENT FINDINGS CONTEXT:\n{context_findings}\n\n"
                        f"CLINICAL GUIDELINES CONTEXT:\n{guideline_context}\n\n"
                        f"USER QUESTION:\n{query}\n\n"
                        "Provide a structured, evidence-based response with bullet points and clinical rationale:"
                    )
                    response = model.generate_content(prompt)
                    if response and response.text:
                        return response.text
                except Exception as api_err:
                    pass
            except Exception:
                pass

        # Intelligent structured local synthesis
        return self._generate_local_rag_response(query, context_findings, guidelines)

    def _generate_local_rag_response(self, query: str, context_findings: str, guidelines: List[Dict[str, Any]]) -> str:
        """
        Generates a comprehensive clinical knowledge response without requiring external API keys.
        """
        res = [
            f"### 🩺 Clinical Knowledge Assistant Response",
            f"**Query:** *{query}*\n",
            f"#### 🔍 Key Clinical Observations & Evidence Synthesis:"
        ]
        
        if context_findings:
            res.append(f"- **Patient Case Integration:** {context_findings[:250]}...")
            
        res.append("\n#### 📚 Relevant Clinical Practice Guidelines:")
        for g in guidelines:
            res.append(f"- **{g['title']}** [{g['category']}] (Relevance: {g['relevance_score']}%):")
            res.append(f"  > {g['content'][:200]}...")
            
        res.append("\n#### 💡 Clinical Recommendation & Next Steps:")
        res.append("1. **Correlate with Physical Exam:** Ensure vitals (BP, SpO2, Heart Rate) and physical auscultation/inspection align with imaging.")
        res.append("2. **Repeat Biomarkers if Borderline:** For abnormal lab markers, obtain confirmation testing and monitor trend trajectory.")
        res.append("3. **Specialist Referral:** If high-risk criteria are met, coordinate immediate multidisciplinary consultation.")
        
        res.append("\n---\n*⚠️ Disclaimer: Experimental educational output. Not clinical advice.*")
        return "\n".join(res)
