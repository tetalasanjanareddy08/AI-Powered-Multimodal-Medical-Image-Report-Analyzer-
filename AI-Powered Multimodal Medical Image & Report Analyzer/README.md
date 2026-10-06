# 🩺 AI-Powered Multimodal Medical Image & Report Analyzer

An advanced, multimodal clinical decision-support and educational analytics platform that bridges Medical Computer Vision, Natural Language Document Extraction, Out-of-Range Biomarker Intelligence, and Retrieval-Augmented Generation (RAG).

> ⚠️ **REGULATORY & MEDICAL DISCLAIMER:**  
> This software is an experimental prototype developed exclusively for **academic, demonstration, and educational research purposes**. It does **NOT** provide medical diagnosis, treatment plans, or clinical decision support. Always use synthetic/de-identified data.

---

## 🌟 Key Architecture & Capabilities

### 1. 🖼️ Medical Computer Vision & Image Analytics
- **Modality Support:** Chest X-Rays, Brain MRI (T1/T2/FLAIR), Dermoscopic Skin Lesions, CT Scans, Histopathology.
- **OpenCV Filtering & Morphometry:**
  - CLAHE (Contrast Limited Adaptive Histogram Equalization) for dense radiographic structures.
  - Canny Edge Detection & Sobel Gradient Magnitude maps.
  - Morphological contour extraction & biometric measurement (Cardiothoracic Ratio, ABCD asymmetry, lesion perimeter).
- **Explainable AI (XAI):** Grad-CAM / Saliency Region-of-Interest activation heatmaps.
- **Deep Pathology Classifier:** Multi-class disease probability distribution with confidence metrics.

### 2. 🧪 Multi-Format Report & Biomarker Parser
- **File Ingestion:** PDF (`pypdf`), Word (`python-docx`), Excel/CSV (`openpyxl`, `pandas`), Scanned Images (`pytesseract` OCR).
- **Intelligent Regex & NLP Extractor:** Automatically detects and extracts hematology, metabolic, lipid, hepatic, renal, and cardiac biomarkers (WBC, Hb, Glucose, HbA1c, Creatinine, eGFR, ALT, AST, Troponin I, CRP, D-Dimer).
- **Reference Range Evaluation:** Automatic deviation delta (%) calculation and severity tiering (`Normal`, `High`, `Critical High`, `Low`, `Critical Low`).

### 3. 🏥 Cross-Modal Multimodal Fusion
- **Joint Analysis Engine:** Correlates radiographic anomalies directly with biochemical markers (e.g. consolidation + leukocytosis/CRP -> Confirmed Acute Bacterial Pneumonia).
- **Clinical Triage Stratification:** Assigns Emergency Severity Index (ESI) score (1 to 5) and urgency classification.
- **Differential Diagnoses Ranking:** Multi-hypothesis probabilistic differential diagnosis list.
- **Printable Clinical Summary:** One-click HTML and structured report generator.

### 4. 📚 Dr. AI Knowledge & RAG Assistant
- **Vector Knowledge Base:** ChromaDB + Sentence Transformers embeddings indexing NIH, AHA, ADA, AAD, EASL, and KDIGO clinical guidelines.
- **Interactive Medical Q&A:** Grounded context retrieval with similarity confidence scores and citations.
- **Google Gemini Integration:** Optional API key hook for live multimodal generative reasoning.

### 5. 🔬 Procedural Synthetic Case Generator
- Generate synthetic Chest X-rays, Brain MRIs, and Dermoscopy lesions on the fly.
- Preloaded demo cases for Pneumonia, Decompensated Heart Failure, and Melanoma.

---

## 🚀 Getting Started

### 1. Virtual Environment Setup
```bash
# Using Python 3.10
python -m venv .venv

# Activate Virtual Environment
# On Windows:
.venv\Scripts\activate

# On Linux/macOS:
source .venv/bin/activate
```

### 2. Dependency Installation
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Running the Application
```bash
streamlit run app.py
```

### 4. Optional OCR Setup
If you wish to run OCR on scanned report images, install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) and specify the path in the sidebar (default: `C:\Program Files\Tesseract-OCR\tesseract.exe`).
