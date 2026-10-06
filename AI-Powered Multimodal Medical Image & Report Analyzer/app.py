import os
import io
import time
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# Import custom core modules
from modules.constants import (
    IMAGE_MODALITIES,
    LAB_REFERENCE_RANGES,
    CLINICAL_DISCLAIMER_TEXT
)
from modules.image_analyzer import MedicalImageAnalyzer
from modules.report_parser import MedicalReportParser
from modules.rag_engine import MedicalRAGEngine
from modules.multimodal_engine import MultimodalFusionEngine
from modules.synthetic_data import (
    PRELOADED_DEMO_CASES,
    generate_synthetic_chest_xray,
    generate_synthetic_brain_mri,
    generate_synthetic_dermoscopy
)
from modules.export_utils import generate_html_medical_report
from modules.ui_components import (
    apply_custom_css,
    render_disclaimer_banner,
    plot_radar_risk_chart
)

# Set page configuration
st.set_page_config(
    page_title="AI Multimodal Medical Image & Report Analyzer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply UI styling
apply_custom_css()

# Instantiate core engines (cached for performance)
@st.cache_resource
def get_image_analyzer():
    return MedicalImageAnalyzer()

@st.cache_resource
def get_rag_engine():
    return MedicalRAGEngine()

@st.cache_resource
def get_fusion_engine():
    return MultimodalFusionEngine()

image_analyzer = get_image_analyzer()
rag_engine = get_rag_engine()
fusion_engine = get_fusion_engine()

# Initialize session state for interactive workflows
if "current_image" not in st.session_state:
    st.session_state.current_image = None
if "current_report_text" not in st.session_state:
    st.session_state.current_report_text = ""
if "patient_meta" not in st.session_state:
    st.session_state.patient_meta = {
        "age": 45,
        "gender": "Male",
        "patient_id": "SYN-PT-8021",
        "chief_complaint": "Acute productive cough, pleuritic chest discomfort, and fever.",
        "vitals": "BP: 128/82 | HR: 104 bpm | Temp: 39.1°C | SpO2: 93%"
    }
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "selected_modality" not in st.session_state:
    st.session_state.selected_modality = "chest_xray"

# ==========================================
# SIDEBAR CONTROLS & DEMO CASE LOADER
# ==========================================
with st.sidebar:
    st.markdown("### 🩺 Navigation & Controls")
    
    # Preloaded Case Selector
    st.markdown("#### 📂 Load Preloaded Synthetic Case")
    case_choice = st.selectbox(
        "Select Demo Patient Case:",
        options=["None (Upload Custom)"] + list(PRELOADED_DEMO_CASES.keys()),
        format_func=lambda x: PRELOADED_DEMO_CASES[x]["title"] if x in PRELOADED_DEMO_CASES else "✨ Custom / Upload New Case"
    )
    
    if st.button("🚀 Load Selected Case", use_container_width=True) and case_choice in PRELOADED_DEMO_CASES:
        demo = PRELOADED_DEMO_CASES[case_choice]
        st.session_state.current_image = demo["sample_image_generator"]()
        st.session_state.current_report_text = demo["raw_report_text"]
        st.session_state.patient_meta = demo["patient"]
        st.session_state.selected_modality = demo["modality"]
        st.success(f"Loaded: {demo['title']}")
        st.rerun()

    st.markdown("---")
    
    # Modality Selection
    modality_options = list(IMAGE_MODALITIES.keys())
    modality_labels = {k: v["name"] for k, v in IMAGE_MODALITIES.items()}
    current_idx = modality_options.index(st.session_state.selected_modality) if st.session_state.selected_modality in modality_options else 0
    selected_mod = st.selectbox(
        "Imaging Modality:",
        options=modality_options,
        index=current_idx,
        format_func=lambda x: modality_labels.get(x, x)
    )
    st.session_state.selected_modality = selected_mod

    st.markdown("---")
    # OCR & LLM Config
    with st.expander("⚙️ OCR & AI Model Settings"):
        tesseract_path = st.text_input(
            "Tesseract Binary Path (Optional):",
            value=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            help="If pytesseract OCR is used on scanned report images, specify the local tesseract executable path."
        )
        gemini_key = st.text_input(
            "Google Gemini API Key (Optional):",
            type="password",
            help="Enter API key for cloud Gemini 1.5/2.0 multimodal reasoning. If empty, local RAG rule engine is used."
        )
        
    st.markdown("---")
    st.info("🔒 **Data Privacy Guarantee:** All demo files and synthesized records are fully de-identified / synthetic for academic compliance.")

# Instantiate report parser with configured tesseract path
report_parser = MedicalReportParser(tesseract_cmd=tesseract_path if os.path.exists(tesseract_path) else None)

# ==========================================
# MAIN APP HEADER & REGULATORY DISCLAIMER
# ==========================================
st.markdown("""
<div class="main-header">
    <h1>🔬 AI-Powered Multimodal Medical Image & Report Analyzer</h1>
    <p>Clinical Computer Vision • Biomarker Intelligence • Cross-Modal Diagnostic Fusion • RAG Guidelines</p>
</div>
""", unsafe_allow_html=True)

render_disclaimer_banner()

# ==========================================
# WORKFLOW TABS
# ==========================================
tab_multimodal, tab_imaging, tab_reports, tab_rag, tab_generator = st.tabs([
    "🏥 Joint Multimodal Assessment",
    "🖼️ Medical Image Analytics",
    "🧪 Report & Biomarker Parser",
    "📚 Dr. AI Knowledge & RAG",
    "🔬 Synthetic Case Generator"
])

# -----------------------------------------------------------------------------
# TAB 1: JOINT MULTIMODAL ASSESSMENT
# -----------------------------------------------------------------------------
with tab_multimodal:
    st.markdown("### 🏥 Integrated Multimodal Diagnostic Dashboard")
    st.caption("Fuses medical imaging findings with structured laboratory biomarkers and patient clinical presentation.")
    
    col_input1, col_input2 = st.columns([1, 1])
    
    with col_input1:
        st.markdown("#### 1. Medical Image Input")
        uploaded_img = st.file_uploader("Upload Medical Scan (PNG, JPG, TIFF):", type=["png", "jpg", "jpeg", "tif", "bmp"], key="multi_img_uploader")
        if uploaded_img:
            st.session_state.current_image = Image.open(uploaded_img)
            
        if st.session_state.current_image:
            st.image(st.session_state.current_image, caption=f"Active Medical Scan ({IMAGE_MODALITIES[st.session_state.selected_modality]['name']})", use_container_width=True)
        else:
            st.warning("⚠️ No medical image loaded. Select a demo case from the sidebar or upload an image.")

    with col_input2:
        st.markdown("#### 2. Clinical Report & Patient Record")
        uploaded_doc = st.file_uploader("Upload Lab Report (PDF, DOCX, XLSX, TXT, OCR Image):", type=["pdf", "docx", "xlsx", "csv", "txt", "png", "jpg"], key="multi_doc_uploader")
        if uploaded_doc:
            with st.spinner("Extracting clinical text..."):
                extracted_doc_text = report_parser.extract_text_from_file(uploaded_doc)
                st.session_state.current_report_text = extracted_doc_text
                
        report_text_input = st.text_area(
            "Clinical Lab Text & Patient Notes:",
            value=st.session_state.current_report_text,
            height=220,
            placeholder="Paste raw lab results (e.g. WBC: 14.8 x10^3/uL, CRP: 28.4 mg/L, Glucose: 95 mg/dL)..."
        )
        st.session_state.current_report_text = report_text_input

    st.markdown("---")
    
    # Patient Presentation Meta
    with st.expander("👤 Patient Demographic & Presentation Context", expanded=True):
        c_p1, c_p2, c_p3, c_p4 = st.columns(4)
        with c_p1:
            st.session_state.patient_meta["patient_id"] = st.text_input("Patient ID (De-identified):", value=st.session_state.patient_meta.get("patient_id", "SYN-PT-001"))
        with c_p2:
            st.session_state.patient_meta["age"] = st.number_input("Age (Years):", min_value=1, max_value=120, value=int(st.session_state.patient_meta.get("age", 45)))
        with c_p3:
            st.session_state.patient_meta["gender"] = st.selectbox("Gender:", ["Male", "Female", "Other"], index=0 if st.session_state.patient_meta.get("gender") == "Male" else 1)
        with c_p4:
            st.session_state.patient_meta["vitals"] = st.text_input("Vitals Snapshot:", value=st.session_state.patient_meta.get("vitals", "BP: 120/80 | SpO2: 98%"))
        
        st.session_state.patient_meta["chief_complaint"] = st.text_input("Chief Complaint & Symptoms:", value=st.session_state.patient_meta.get("chief_complaint", "Routine clinical checkup"))

    # Run Joint Multimodal Assessment Button
    if st.button("⚡ Run Comprehensive Multimodal Assessment", type="primary", use_container_width=True):
        with st.spinner("Executing Computer Vision, Biomarker Parsing, and Multimodal Fusion..."):
            # 1. Image Analysis
            img_findings = None
            if st.session_state.current_image is not None:
                img_np = np.array(st.session_state.current_image.convert("RGB"))
                img_findings = image_analyzer.classify_image_pathology(img_np, st.session_state.selected_modality)
                overlay, _, _, _ = image_analyzer.generate_attention_heatmap(img_np, st.session_state.selected_modality)
            else:
                img_findings = {"primary_finding": "No Image Provided", "primary_confidence": 0.0, "modality_name": "None"}
                overlay = None

            # 2. Report & Biomarker Analysis
            biomarkers = report_parser.extract_lab_biomarkers(st.session_state.current_report_text)
            lab_summary = report_parser.compute_overall_lab_summary(biomarkers)

            # 3. Multimodal Synthesis
            fusion_result = fusion_engine.synthesize_multimodal_assessment(
                image_analysis=img_findings,
                lab_summary=lab_summary,
                patient_profile=st.session_state.patient_meta
            )

            st.markdown("### 🎯 Multimodal Diagnostic Synthesis & Findings")
            
            # Triage Banner
            triage_bg = fusion_result["triage_color"]
            st.markdown(f"""
            <div class="triage-card" style="background-color: {triage_bg};">
                <h3 style="margin: 0; color: white;">🚨 Clinical Triage Stratification: {fusion_result['triage_level']}</h3>
                <p style="margin: 5px 0 0 0; font-size: 14px; opacity: 0.95;">
                    Overall Clinical Urgency Index: {fusion_result['triage_score']}/100 • Laboratory Health Index: {fusion_result['lab_health_index']}/100
                </p>
            </div>
            """, unsafe_allow_html=True)

            col_res_l, col_res_r = st.columns([1.2, 1])
            
            with col_res_l:
                st.markdown("#### 🔗 Cross-Modal Concordance & Correlations")
                for corr in fusion_result["correlations"]:
                    st.info(f"💡 {corr}")

                st.markdown("#### 📋 Ranked Differential Diagnoses")
                for diff in fusion_result["differential_diagnoses"]:
                    diag_bar = diff["probability"]
                    badge_color = "red" if diff["urgency"] in ("Emergent", "High", "Urgent") else "blue"
                    st.markdown(f"**{diff['diagnosis']}** — *{diff['probability']}% Confidence* `[{diff['urgency']}]`")
                    st.progress(diag_bar / 100.0)

                st.markdown("#### 🛡️ Actionable Next Steps for Clinical Team")
                for action in fusion_result["recommended_actions"]:
                    st.markdown(f"- {action}")

            with col_res_r:
                st.markdown("#### 📊 Multimodal Risk Matrix")
                radar_metrics = {
                    "Imaging Abnormality": min(100, int(img_findings.get("primary_confidence", 20))),
                    "Biomarker Derangement": max(10, int(100 - lab_summary["health_index"])),
                    "Clinical Urgency": fusion_result["triage_score"],
                    "Infection / Inflammatory": 85 if any(b["key"] in ("wbc", "crp", "esr") and b["status"] != "Normal" for b in biomarkers) else 15,
                    "Metabolic Risk": 75 if any(b["key"] in ("glucose", "creatinine", "bun") and b["status"] != "Normal" for b in biomarkers) else 20
                }
                radar_fig = plot_radar_risk_chart(radar_metrics)
                st.pyplot(radar_fig)

            # Out-of-Range Biomarker Summary Table
            st.markdown("#### 🧪 Extracted Lab Biomarker Status")
            if biomarkers:
                df_bio = pd.DataFrame(biomarkers)[["name", "value", "unit", "ref_min", "ref_max", "status", "delta_pct"]]
                df_bio.columns = ["Biomarker", "Observed Value", "Unit", "Min Ref", "Max Ref", "Status", "Deviation %"]
                st.dataframe(df_bio, use_container_width=True)
            else:
                st.caption("No specific structured biomarkers detected in the report text.")

            # Exportable Report Download
            st.markdown("---")
            html_report = generate_html_medical_report(
                patient_info=st.session_state.patient_meta,
                image_findings=img_findings,
                lab_summary=lab_summary,
                multimodal_assessment=fusion_result
            )
            st.download_button(
                label="📥 Download Clinical Summary Report (HTML / Printable)",
                data=html_report,
                file_name=f"Multimodal_Report_{st.session_state.patient_meta.get('patient_id', 'SYN001')}.html",
                mime="text/html",
                use_container_width=True
            )

# -----------------------------------------------------------------------------
# TAB 2: ADVANCED MEDICAL IMAGE ANALYTICS
# -----------------------------------------------------------------------------
with tab_imaging:
    st.markdown("### 🖼️ Computer Vision & Deep Image Analytics")
    st.caption("Perform CLAHE enhancement, edge detection, Grad-CAM attention heatmap mapping, and morphological biometric measurements.")
    
    col_img_ctl, col_img_disp = st.columns([1, 2])
    
    with col_img_ctl:
        st.markdown("#### 🎛️ Image Processing Parameters")
        img_source = st.radio("Image Source:", ["Use Active Image", "Upload New Image", "Generate Synthetic Image"], index=0)
        
        active_img_pil = None
        if img_source == "Use Active Image":
            active_img_pil = st.session_state.current_image
        elif img_source == "Upload New Image":
            up_f = st.file_uploader("Upload Image:", type=["png", "jpg", "jpeg", "tif"], key="tab2_uploader")
            if up_f:
                active_img_pil = Image.open(up_f)
                st.session_state.current_image = active_img_pil
        else:
            synth_type = st.selectbox("Synthetic Modality:", ["Chest X-Ray (Pneumonia)", "Chest X-Ray (Cardiomegaly)", "Brain MRI", "Skin Dermoscopy (Melanoma)"])
            if st.button("Generate Synthetic Scan"):
                if "Pneumonia" in synth_type:
                    active_img_pil = generate_synthetic_chest_xray("pneumonia")
                elif "Cardiomegaly" in synth_type:
                    active_img_pil = generate_synthetic_chest_xray("cardiomegaly")
                elif "Brain" in synth_type:
                    active_img_pil = generate_synthetic_brain_mri("lesion")
                else:
                    active_img_pil = generate_synthetic_dermoscopy("melanoma")
                st.session_state.current_image = active_img_pil

        if active_img_pil is not None:
            clahe_clip = st.slider("CLAHE Clip Limit:", min_value=1.0, max_value=5.0, value=2.5, step=0.1)
            canny_low = st.slider("Canny Lower Threshold:", min_value=10, max_value=150, value=50)
            canny_high = st.slider("Canny Upper Threshold:", min_value=80, max_value=300, value=150)
            heatmap_alpha = st.slider("Grad-CAM Overlay Opacity:", min_value=0.1, max_value=0.9, value=0.45, step=0.05)

    with col_img_disp:
        if active_img_pil is None:
            st.info("Please load or generate an image from the sidebar or left panel.")
        else:
            img_rgb = np.array(active_img_pil.convert("RGB"))
            
            # Execute Processing
            enhanced_clahe = image_analyzer.enhance_contrast_clahe(img_rgb, clip_limit=clahe_clip)
            edge_maps = image_analyzer.compute_edge_maps(img_rgb, low_thresh=canny_low, high_thresh=canny_high)
            gradcam_overlay, heatmap_color, _, bbox = image_analyzer.generate_attention_heatmap(
                img_rgb, modality=st.session_state.selected_modality
            )
            biometric_feats = image_analyzer.calculate_biometric_features(img_rgb, st.session_state.selected_modality)
            pathology_preds = image_analyzer.classify_image_pathology(img_rgb, st.session_state.selected_modality)

            # View tabs
            subtab1, subtab2, subtab3 = st.tabs(["🔥 Grad-CAM & Heatmap", "🩻 CLAHE & Edge Filters", "📊 Quantitative Biometrics"])
            
            with subtab1:
                col_c1, col_c2 = st.columns(2)
                with col_c1:
                    st.image(img_rgb, caption="Original Medical Scan", use_container_width=True)
                with col_c2:
                    st.image(gradcam_overlay, caption="Grad-CAM ROI Activation Overlay", use_container_width=True)
                
                st.markdown("#### 🔬 AI Pathological Prediction Distribution")
                for pred in pathology_preds["all_predictions"]:
                    st.write(f"**{pred['condition']}**: {pred['confidence']}%")
                    st.progress(pred['confidence'] / 100.0)

            with subtab2:
                col_e1, col_e2, col_e3 = st.columns(3)
                with col_e1:
                    st.image(enhanced_clahe, caption="CLAHE Contrast Enhanced", use_container_width=True)
                with col_e2:
                    st.image(edge_maps["canny"], caption="Canny Structural Contours", use_container_width=True)
                with col_e3:
                    st.image(edge_maps["sobel"], caption="Sobel Magnitude Gradient", use_container_width=True)

            with subtab3:
                st.markdown("#### 📐 Photometric & Modality-Specific Feature Measurements")
                df_feats = pd.DataFrame(list(biometric_feats.items()), columns=["Biometric Feature", "Measured Value"])
                st.table(df_feats)

# -----------------------------------------------------------------------------
# TAB 3: REPORT & BIOMARKER PARSER
# -----------------------------------------------------------------------------
with tab_reports:
    st.markdown("### 🧪 Medical Report & Biomarker Extraction Engine")
    st.caption("Parses unstructured clinical text, PDF/Word documents, and scanned tables to categorize biomarkers against reference intervals.")
    
    col_rep_in, col_rep_out = st.columns([1, 1.2])
    
    with col_rep_in:
        st.markdown("#### 📄 Document Input")
        doc_upload = st.file_uploader("Upload Lab Report / Doctor Note:", type=["pdf", "docx", "xlsx", "csv", "txt", "png", "jpg"], key="tab3_doc_uploader")
        
        if doc_upload:
            extracted_text = report_parser.extract_text_from_file(doc_upload)
            st.session_state.current_report_text = extracted_text
            
        custom_text = st.text_area("Or Paste Raw Medical Text:", value=st.session_state.current_report_text, height=280)
        st.session_state.current_report_text = custom_text

    with col_rep_out:
        st.markdown("#### 📋 Extracted Biomarkers & Clinical Severity")
        biomarkers = report_parser.extract_lab_biomarkers(st.session_state.current_report_text)
        lab_summary = report_parser.compute_overall_lab_summary(biomarkers)
        
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Extracted", lab_summary["total_biomarkers"])
        m2.metric("Abnormal Markers", lab_summary["abnormal_count"], delta=-lab_summary["abnormal_count"], delta_color="inverse")
        m3.metric("Critical Alerts", lab_summary["critical_count"], delta=-lab_summary["critical_count"], delta_color="inverse")

        if biomarkers:
            for b in biomarkers:
                badge_class = "badge-normal" if b["status"] == "Normal" else ("badge-critical" if b["severity"] == "Critical" else "badge-high")
                st.markdown(f"""
                <div class="metric-card">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <strong>{b['name']}</strong>
                        <span class="{badge_class}">{b['status']}</span>
                    </div>
                    <div style="font-size: 14px; margin-top: 4px;">
                        Observed: <strong>{b['value']} {b['unit']}</strong> • Reference Range: <em>{b['ref_min']} - {b['ref_max']} {b['unit']}</em>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No numerical biomarkers detected. Ensure lab report contains standard parameter names (e.g., WBC, Hemoglobin, Glucose, Creatinine, CRP).")

# -----------------------------------------------------------------------------
# TAB 4: DR. AI KNOWLEDGE & RAG ASSISTANT
# -----------------------------------------------------------------------------
with tab_rag:
    st.markdown("### 📚 Dr. AI Knowledge & RAG Assistant")
    st.caption("Ground your clinical inquiries in vector-indexed clinical guidelines (NIH, AHA, ADA, AAD, EASL, KDIGO).")
    
    col_chat_main, col_rag_docs = st.columns([1.8, 1.2])
    
    with col_rag_docs:
        st.markdown("#### 🔍 Clinical Guideline Knowledge Base")
        search_q = st.text_input("Search Clinical Protocols:", placeholder="e.g. Pneumonia WBC criteria or Cardiomegaly")
        if search_q:
            guidelines_found = rag_engine.query_guidelines(search_q, n_results=3)
        else:
            guidelines_found = rag_engine.query_guidelines("Pneumonia Cardiomegaly Diabetes", n_results=3)
            
        for g in guidelines_found:
            with st.expander(f"📖 {g['title']} ({g['relevance_score']}% Match)"):
                st.write(f"**Category:** {g['category']}")
                st.write(g["content"])

    with col_chat_main:
        st.markdown("#### 💬 Clinical Case Q&A")
        
        # Display existing chat messages
        for msg in st.session_state.chat_history:
            role = msg["role"]
            with st.chat_message(role):
                st.markdown(msg["content"])
                
        user_query = st.chat_input("Ask about diagnostic criteria, biomarker interpretation, or follow-ups...")
        if user_query:
            st.session_state.chat_history.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)
                
            # Build context from active case
            context_summary = f"Patient: {st.session_state.patient_meta.get('age')}yo {st.session_state.patient_meta.get('gender')}. Complaint: {st.session_state.patient_meta.get('chief_complaint')}. Report: {st.session_state.current_report_text[:300]}"
            
            with st.chat_message("assistant"):
                with st.spinner("Retrieving evidence-based clinical protocols..."):
                    ai_response = rag_engine.ask_ai_assistant(
                        query=user_query,
                        context_findings=context_summary,
                        gemini_api_key=gemini_key if 'gemini_key' in locals() else None
                    )
                    st.markdown(ai_response)
                    st.session_state.chat_history.append({"role": "assistant", "content": ai_response})

# -----------------------------------------------------------------------------
# TAB 5: SYNTHETIC CASE GENERATOR
# -----------------------------------------------------------------------------
with tab_generator:
    st.markdown("### 🔬 Synthetic Patient & Data Generator")
    st.caption("Generate realistic procedural medical imagery and de-identified mock health records for student experimentation.")
    
    col_gen_ctl, col_gen_preview = st.columns([1, 1.5])
    
    with col_gen_ctl:
        gen_modality = st.selectbox("Select Modality to Synthesize:", ["Chest X-Ray", "Brain MRI", "Skin Dermoscopy"])
        gen_pathology = st.selectbox("Select Target Pathology:", ["Pneumonia / Consolidation", "Cardiomegaly", "Focal Brain Lesion", "Malignant Melanoma Pattern", "Normal Baseline"])
        
        gen_age = st.slider("Synthetic Patient Age:", 18, 90, 48)
        gen_gender = st.selectbox("Synthetic Patient Gender:", ["Male", "Female"])
        
        if st.button("✨ Generate New Synthetic Case", type="primary", use_container_width=True):
            if "Chest" in gen_modality:
                path_key = "cardiomegaly" if "Cardiomegaly" in gen_pathology else ("pneumonia" if "Pneumonia" in gen_pathology else "normal")
                synth_img = generate_synthetic_chest_xray(path_key)
                st.session_state.selected_modality = "chest_xray"
            elif "Brain" in gen_modality:
                synth_img = generate_synthetic_brain_mri("lesion" if "Lesion" in gen_pathology else "normal")
                st.session_state.selected_modality = "brain_mri"
            else:
                synth_img = generate_synthetic_dermoscopy("melanoma" if "Melanoma" in gen_pathology else "normal")
                st.session_state.selected_modality = "skin_dermoscopy"
                
            st.session_state.current_image = synth_img
            st.session_state.patient_meta = {
                "age": gen_age,
                "gender": gen_gender,
                "patient_id": f"SYN-{np.random.randint(1000, 9999)} (Synthetic)",
                "chief_complaint": f"Synthesized presentation with findings of {gen_pathology}.",
                "vitals": "BP: 124/80 mmHg | HR: 76 bpm | SpO2: 97%"
            }
            st.success("Synthetic Case Successfully Created! Navigate to Tab 1 to run multimodal assessment.")

    with col_gen_preview:
        if st.session_state.current_image:
            st.image(st.session_state.current_image, caption="Generated Synthetic Medical Image", use_container_width=True)

# ==========================================
# FOOTER & REGULATORY NOTICE
# ==========================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; font-size: 12px; color: #94a3b8; padding: 15px;">
    <strong>AI-Powered Multimodal Medical Image & Report Analyzer</strong> • Academic Research Edition • Python 3.10 Virtual Environment<br>
    ⚠️ <em>Disclaimer: This software is purely an academic prototype and is not certified for medical diagnostic use.</em>
</div>
""", unsafe_allow_html=True)
