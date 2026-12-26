import os
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
from PIL import Image

from modules.constants import IMAGE_MODALITIES, CLINICAL_DISCLAIMER_TEXT
from modules.image_analyzer import MedicalImageAnalyzer
from modules.report_parser import MedicalReportParser
from modules.rag_engine import MedicalRAGEngine
from modules.multimodal_engine import MultimodalFusionEngine
from modules.export_utils import generate_html_medical_report, generate_pdf_medical_report
from modules.clinical_nlp import (
    explain_term,
    explain_biomarker,
    severity_from_confidence,
    build_voice_summary,
    speech_html,
)
from modules.case_store import (
    load_cases,
    save_case,
    find_previous_for_patient,
    compute_lab_deltas,
    clear_cases,
)
from modules.ui_components import apply_custom_css, plot_radar_risk_chart

st.set_page_config(
    page_title="AI Medical Image & Report Analyzer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_custom_css()


def _pretrained_weights_cached() -> bool:
    """Detects whether TorchXRayVision weights are already cached locally."""
    xrv_dir = Path.home() / ".torchxrayvision" / "models_data"
    if xrv_dir.exists() and any(xrv_dir.iterdir()):
        return True
    return False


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

# ==========================================
# SESSION STATE
# ==========================================
PAGES = [
    ("Overview", "🏠 Overview"),
    ("Analyzer", "🩺 Patient Analyzer"),
    ("Assistant", "💬 Dr. AI Chat"),
]

defaults = {
    "active_page": "Overview",
    "current_image": None,
    "prev_image": None,
    "current_report_text": "",
    "patient_meta": {
        "patient_id": "",
        "age": None,
        "gender": None,
        "chief_complaint": "",
        "vitals": "",
    },
    "chat_history": [],
    "selected_modality": "chest_xray",
    "last_case_context": "",
    "last_fusion_result": None,
    "dicom_meta": None,
    "use_pretrained_model": _pretrained_weights_cached(),
    "gemini_api_key": "",
    "tesseract_path": r"C:\Program Files\Tesseract-OCR\tesseract.exe",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def _go(page_key: str):
    st.session_state.active_page = page_key
    st.rerun()


def _reset_patient():
    st.session_state.current_image = None
    st.session_state.prev_image = None
    st.session_state.current_report_text = ""
    st.session_state.patient_meta = {
        "patient_id": "",
        "age": None,
        "gender": None,
        "chief_complaint": "",
        "vitals": "",
    }
    st.session_state.chat_history = []
    st.session_state.last_case_context = ""
    st.session_state.last_fusion_result = None
    st.session_state.dicom_meta = None
    st.rerun()


# ==========================================
# PERSISTENT TOP BAR (SAME ON ALL PAGES)
# ==========================================
top_l, top_m, top_ai, top_new, top_set = st.columns([2.9, 1.35, 0.9, 0.85, 0.65], vertical_alignment="center")

with top_l:
    st.markdown(
        """
        <div class="top-bar">
            <h1>AI Medical Image &amp; Report Analyzer</h1>
            <p>Clinical Decision Support &bull; Chest X-Ray &amp; Dermoscopy &bull; Lab Intelligence</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with top_m:
    modality_options = list(IMAGE_MODALITIES.keys())
    modality_labels = {k: v["name"] for k, v in IMAGE_MODALITIES.items()}
    current_idx = modality_options.index(st.session_state.selected_modality) if st.session_state.selected_modality in modality_options else 0
    st.session_state.selected_modality = st.selectbox(
        "Scan Type",
        options=modality_options,
        index=current_idx,
        format_func=lambda x: modality_labels.get(x, x),
        key="top_modality_select",
    )

with top_ai:
    ai_badge_bg = "#dcfce7" if st.session_state.use_pretrained_model else "#f1f5f9"
    ai_badge_fg = "#15803d" if st.session_state.use_pretrained_model else "#475569"
    ai_badge_txt = "🤖 Deep Learning" if st.session_state.use_pretrained_model else "⚡ Fast Mode"
    st.markdown(
        f"""
        <div style="text-align:center; background:{ai_badge_bg}; color:{ai_badge_fg};
             border:1px solid #cbd5e1; border-radius:8px; padding:8px 10px; font-size:12.5px; font-weight:700;">
            {ai_badge_txt}
        </div>
        """,
        unsafe_allow_html=True,
    )

with top_new:
    if st.button("🔄 New Patient", use_container_width=True, help="Clear current scan, labs, and chat for the next patient"):
        _reset_patient()

with top_set:
    with st.popover("⚙", use_container_width=True):
        st.markdown("**Clinical Workstation Settings**")
        st.session_state.use_pretrained_model = st.checkbox(
            "Use Deep Learning Model",
            value=st.session_state.use_pretrained_model,
            help="DenseNet121 (Chest X-Ray) & EfficientNet-B0 (Skin Lesion).",
        )
        st.session_state.gemini_api_key = st.text_input(
            "Gemini API Key (Optional)",
            value=st.session_state.gemini_api_key,
            type="password",
            placeholder="Paste key...",
        )
        st.session_state.tesseract_path = st.text_input(
            "Tesseract OCR Path (Optional)",
            value=st.session_state.tesseract_path,
        )

# ==========================================
# SECONDARY NAVIGATION HEADER
# ==========================================
nav_cols = st.columns(len(PAGES))
for col, (page_key, page_label) in zip(nav_cols, PAGES):
    with col:
        btn_type = "primary" if st.session_state.active_page == page_key else "secondary"
        if st.button(page_label, key=f"nav_{page_key}", type=btn_type, use_container_width=True):
            _go(page_key)

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

_tess = st.session_state.tesseract_path
report_parser = MedicalReportParser(tesseract_cmd=_tess if (_tess and os.path.exists(_tess)) else None)
gemini_key = st.session_state.gemini_api_key.strip()


def _style_lab_df(df: pd.DataFrame):
    def _row_style(row):
        st_val = str(row.get("Status", ""))
        if "Critical" in st_val:
            return ["background-color: #fee2e2; color: #991b1b; font-weight: 600;"] * len(row)
        if st_val in ("High", "Low"):
            return ["background-color: #fef3c7; color: #92400e; font-weight: 600;"] * len(row)
        return ["background-color: #f0fdf4; color: #166534;"] * len(row)
    return df.style.apply(_row_style, axis=1)


# ==========================================
# PAGE 1: OVERVIEW (WORKFLOW + RECENT PATIENTS)
# ==========================================
if st.session_state.active_page == "Overview":
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">Step 1</div>
                <div class="kpi-value" style="font-size: 17px;">Upload Medical Scan</div>
                <div class="kpi-sub">Select Chest X-Ray or Skin Lesion at the top and upload the image.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">Step 2</div>
                <div class="kpi-value" style="font-size: 17px;">Add Lab Report</div>
                <div class="kpi-sub">Upload PDF, TXT, CSV, or report photo (or paste lab values).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">Step 3</div>
                <div class="kpi-value" style="font-size: 17px;">Triage, Voice &amp; Export</div>
                <div class="kpi-sub">Review heatmap, color-coded labs, audio summary, and PDF report.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Start Patient Analysis →", type="primary", use_container_width=True):
            _go("Analyzer")
    with b2:
        if st.button("Ask Dr. AI Assistant →", use_container_width=True):
            _go("Assistant")

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # Local Case History
    recent_cases = load_cases()
    hdr_l, hdr_r = st.columns([4, 1], vertical_alignment="center")
    with hdr_l:
        st.markdown("#### Recent Patients (Local Case History)")
    with hdr_r:
        if recent_cases and st.button("Clear History", use_container_width=True):
            clear_cases()
            st.rerun()

    if recent_cases:
        for idx, c in enumerate(recent_cases[:6]):
            pm = c.get("patient_meta", {})
            pid = pm.get("patient_id") or "De-identified"
            age = pm.get("age") or "—"
            gen = pm.get("gender") or "—"
            abn_cnt = sum(1 for b in c.get("biomarkers", []) if b.get("status") != "Normal")
            col_info, col_act = st.columns([4.5, 1], vertical_alignment="center")
            with col_info:
                st.markdown(
                    f"""
                    <div class="dash-card" style="padding: 12px 16px;">
                        <strong>{pid}</strong> ({age}y {gen}) &bull; <span style="color:#64748b;">{c.get('timestamp')}</span><br>
                        <span style="font-size:13px;">Finding: <strong>{c.get('primary_finding')}</strong> &bull;
                        Triage: <strong>{c.get('triage_score')}/100</strong> &bull;
                        Abnormal Labs: <strong>{abn_cnt}</strong></span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_act:
                if st.button("Reopen", key=f"reopen_{idx}", use_container_width=True):
                    st.session_state.patient_meta = dict(pm)
                    st.session_state.selected_modality = c.get("modality", "chest_xray")
                    st.session_state.current_report_text = c.get("report_text", "")
                    st.session_state.current_image = None
                    _go("Analyzer")
    else:
        st.info("No analyzed cases saved yet. Run an analysis in **Patient Analyzer** and it will appear here automatically.")


# ==========================================
# PAGE 2: PATIENT ANALYZER (UNIFIED FLOW)
# ==========================================
elif st.session_state.active_page == "Analyzer":
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("#### 1. Medical Scan")
        uploaded_img = st.file_uploader(
            "Upload Chest X-Ray or Skin Lesion (PNG, JPG, DCM)",
            type=["png", "jpg", "jpeg", "tif", "bmp", "dcm"],
            key="analyzer_img_uploader",
        )
        if uploaded_img:
            if uploaded_img.name.lower().endswith(".dcm"):
                try:
                    dcm_rgb, dcm_meta = image_analyzer.load_dicom_with_metadata(uploaded_img)
                    st.session_state.current_image = Image.fromarray(dcm_rgb)
                    st.session_state.dicom_meta = dcm_meta
                except ImportError as exc:
                    st.warning(str(exc))
            else:
                st.session_state.current_image = Image.open(uploaded_img)
                st.session_state.dicom_meta = None

        if st.session_state.current_image is not None:
            st.image(
                st.session_state.current_image,
                caption=IMAGE_MODALITIES[st.session_state.selected_modality]["name"],
                use_container_width=True,
            )
            chk = image_analyzer.detect_modality_mismatch(
                np.array(st.session_state.current_image.convert("RGB")),
                st.session_state.selected_modality,
            )
            if chk["mismatch"]:
                st.error(f"**Wrong Scan Type:** {chk['reason']}")
                sug = chk["suggested_modality"]
                if sug in IMAGE_MODALITIES and st.button(f"Switch to {IMAGE_MODALITIES[sug]['name']}", key="switch_mod_btn"):
                    st.session_state.selected_modality = sug
                    st.rerun()
        else:
            st.info("No scan uploaded yet.")

    with col_r:
        st.markdown("#### 2. Lab Report")
        uploaded_doc = st.file_uploader(
            "Upload Report (PDF, TXT, CSV, DOCX, XLSX, Photo)",
            type=["pdf", "docx", "xlsx", "csv", "txt", "png", "jpg"],
            key="analyzer_doc_uploader",
        )
        if uploaded_doc:
            with st.spinner("Reading report..."):
                st.session_state.current_report_text = report_parser.extract_text_from_file(uploaded_doc)

        st.session_state.current_report_text = st.text_area(
            "Or Paste Lab Values",
            value=st.session_state.current_report_text,
            height=190,
            placeholder="e.g., WBC: 14.8 x10^3/uL, CRP: 28.4 mg/L, Glucose: 92 mg/dL",
        )

    with st.expander("3. Patient Details (Optional)", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.session_state.patient_meta["patient_id"] = st.text_input(
                "Patient ID",
                value=st.session_state.patient_meta.get("patient_id") or "",
                placeholder="e.g., PT-8021",
            )
        with c2:
            curr_age = st.session_state.patient_meta.get("age")
            st.session_state.patient_meta["age"] = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=int(curr_age) if curr_age is not None else None,
                placeholder="e.g., 45",
            )
        with c3:
            gender_opts = ["Male", "Female", "Other"]
            curr_g = st.session_state.patient_meta.get("gender")
            g_idx = gender_opts.index(curr_g) if curr_g in gender_opts else None
            st.session_state.patient_meta["gender"] = st.selectbox(
                "Gender",
                options=gender_opts,
                index=g_idx,
                placeholder="Select...",
            )
        with c4:
            st.session_state.patient_meta["vitals"] = st.text_input(
                "Vitals",
                value=st.session_state.patient_meta.get("vitals") or "",
                placeholder="e.g., BP: 128/82 | SpO2: 93%",
            )

        st.session_state.patient_meta["chief_complaint"] = st.text_input(
            "Symptoms / Chief Complaint",
            value=st.session_state.patient_meta.get("chief_complaint") or "",
            placeholder="e.g., Fever and cough for 4 days",
        )

    with st.expander("4. Follow-Up / Before-and-After Comparison (Optional)", expanded=False):
        prev_up = st.file_uploader(
            "Upload Previous Scan for Side-by-Side Comparison",
            type=["png", "jpg", "jpeg", "tif", "bmp"],
            key="prev_scan_uploader",
        )
        if prev_up:
            st.session_state.prev_image = Image.open(prev_up)
        if st.session_state.prev_image is not None and st.session_state.current_image is not None:
            fc1, fc2 = st.columns(2)
            fc1.image(st.session_state.prev_image, caption="Previous Scan (Baseline)", use_container_width=True)
            fc2.image(st.session_state.current_image, caption="Current Scan", use_container_width=True)

    if st.button("Analyze Patient", type="primary", use_container_width=True):
        if st.session_state.current_image is None and not st.session_state.current_report_text.strip():
            st.warning("Please upload a medical scan or add a lab report first.")
            st.stop()

        with st.spinner("Analyzing scan and lab report..."):
            use_pt = st.session_state.use_pretrained_model
            img_np = None
            overlay = None

            if st.session_state.current_image is not None:
                img_np = np.array(st.session_state.current_image.convert("RGB"))
                img_findings = image_analyzer.classify_image_pathology(
                    img_np, st.session_state.selected_modality, use_pretrained=use_pt
                )
                if img_findings.get("modality_mismatch"):
                    st.error(f"**Cannot Analyze:** {img_findings['mismatch_reason']}")
                    st.stop()
                overlay, _, _, _ = image_analyzer.generate_attention_heatmap(
                    img_np, st.session_state.selected_modality, use_pretrained=use_pt
                )
            else:
                img_findings = {"primary_finding": "No Scan Uploaded", "primary_confidence": 0.0, "all_predictions": [], "modality_name": "None"}

            effective_meta = {
                "patient_id": st.session_state.patient_meta.get("patient_id") or "De-identified",
                "age": st.session_state.patient_meta.get("age") or 45,
                "gender": st.session_state.patient_meta.get("gender") or "Unspecified",
                "vitals": st.session_state.patient_meta.get("vitals") or "Not recorded",
                "chief_complaint": st.session_state.patient_meta.get("chief_complaint") or "General checkup",
            }

            biomarkers = report_parser.extract_lab_biomarkers(
                st.session_state.current_report_text,
                gender=effective_meta["gender"],
            )
            lab_summary = report_parser.compute_overall_lab_summary(biomarkers)

            fusion_result = fusion_engine.synthesize_multimodal_assessment(
                image_analysis=img_findings,
                lab_summary=lab_summary,
                patient_profile=effective_meta,
                gemini_api_key=gemini_key if gemini_key else None,
            )
            st.session_state.last_fusion_result = fusion_result

            # Check prior visit for same Patient ID before saving new entry
            prev_case = find_previous_for_patient(effective_meta["patient_id"])
            save_case(
                patient_meta=effective_meta,
                modality=st.session_state.selected_modality,
                img_findings=img_findings,
                biomarkers=biomarkers,
                fusion_result=fusion_result,
                report_text=st.session_state.current_report_text,
            )

            abn_str = ", ".join(
                f"{b['name']}: {b['value']} {b['unit']} ({b['status']})"
                for b in biomarkers if b.get("status") != "Normal"
            ) or "No abnormal biomarkers"
            st.session_state.last_case_context = (
                f"Patient: {effective_meta['age']}yo {effective_meta['gender']}. "
                f"Vitals: {effective_meta['vitals']}. "
                f"Complaint: {effective_meta['chief_complaint']}. "
                f"Imaging: {img_findings.get('primary_finding')} ({img_findings.get('primary_confidence')}%). "
                f"Triage: {fusion_result.get('triage_level')} ({fusion_result.get('triage_score')}/100). "
                f"Abnormal Labs: {abn_str}."
            )

            # ---- Triage Banner + Compact Voice Button ----
            st.markdown(
                f"""
                <div class="triage-card" style="background-color: {fusion_result['triage_color']}; margin-top: 10px; margin-bottom: 8px;">
                    <h3 style="margin: 0; color: white;">{fusion_result['triage_level']}</h3>
                    <p style="margin: 4px 0 0 0; font-size: 14px; opacity: 0.95;">
                        Urgency Score: {fusion_result['triage_score']}/100 &bull; Lab Health Index: {fusion_result['lab_health_index']}/100
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            abnormal_bios = [b for b in biomarkers if b.get("status") != "Normal"]
            voice_text = build_voice_summary(fusion_result, img_findings, lab_summary, abnormal_bios)
            components.html(speech_html(voice_text, "🔊 Listen to Summary"), height=52)

            res_l, res_r = st.columns([1.2, 1])
            with res_l:
                st.markdown("#### Key Findings")
                for corr in fusion_result["correlations"]:
                    st.info(corr)

                if fusion_result.get("ai_narrative"):
                    st.success(fusion_result["ai_narrative"])

                st.markdown("#### Possible Conditions")
                for diff in fusion_result["differential_diagnoses"][:4]:
                    st.markdown(f"**{diff['diagnosis']}** — {diff['probability']}% `[{diff['urgency']}]`")
                    st.progress(diff["probability"] / 100.0)

            with res_r:
                if overlay is not None:
                    st.image(overlay, caption="AI Focus Heatmap (ROI)", use_container_width=True)
                else:
                    radar_metrics = {
                        "Imaging": min(100, int(img_findings.get("primary_confidence", 20))),
                        "Labs": max(10, int(100 - lab_summary["health_index"])),
                        "Urgency": fusion_result["triage_score"],
                        "Inflammation": 85 if any(b["key"] in ("wbc", "crp", "esr") and b["status"] != "Normal" for b in biomarkers) else 15,
                        "Metabolic": 75 if any(b["key"] in ("glucose", "creatinine", "bun") and b["status"] != "Normal" for b in biomarkers) else 20,
                    }
                    st.pyplot(plot_radar_risk_chart(radar_metrics))

            # Color-Coded Lab Table (Abnormal First + Plain-English Meaning)
            if biomarkers:
                st.markdown("#### Lab Results (Abnormal First)")
                ordered_bios = sorted(
                    biomarkers,
                    key=lambda b: (0 if b["severity"] == "Critical" else (1 if b["status"] != "Normal" else 2)),
                )
                rows = [
                    {
                        "Test": b["name"],
                        "Value": f"{b['value']} {b['unit']}",
                        "Reference": f"{b['ref_min']} - {b['ref_max']}",
                        "Status": b["status"],
                        "What This Means": explain_biomarker(b["key"], b["status"]),
                    }
                    for b in ordered_bios
                ]
                df_bio = pd.DataFrame(rows)
                st.dataframe(_style_lab_df(df_bio), use_container_width=True, hide_index=True)

            # Automatic Follow-Up Lab Delta if same Patient ID existed
            if prev_case and biomarkers:
                deltas = compute_lab_deltas(biomarkers, prev_case.get("biomarkers", []))
                if deltas:
                    st.markdown(f"#### Follow-Up Comparison vs. {prev_case.get('timestamp')}")
                    st.dataframe(pd.DataFrame(deltas), use_container_width=True, hide_index=True)

            # Optional advanced details tucked neatly away
            if img_np is not None:
                with st.expander("Advanced Image Filters & Measurements"):
                    a1, a2, a3 = st.columns(3)
                    clahe_img = image_analyzer.enhance_contrast_clahe(img_np)
                    edges = image_analyzer.compute_edge_maps(img_np)
                    a1.image(clahe_img, caption="Contrast Enhanced (CLAHE)", use_container_width=True)
                    a2.image(edges["canny"], caption="Edge Contours", use_container_width=True)
                    a3.image(edges["sobel"], caption="Gradient Map", use_container_width=True)

                    feats = image_analyzer.calculate_biometric_features(img_np, st.session_state.selected_modality)
                    st.table(pd.DataFrame(list(feats.items()), columns=["Metric", "Value"]))

                    for pred in img_findings.get("all_predictions", [])[:5]:
                        sev_label, _ = severity_from_confidence(pred["confidence"])
                        expl = explain_term(pred["condition"])
                        st.markdown(f"- **{pred['condition']}** ({pred['confidence']}%, {sev_label})" + (f" — {expl}" if expl else ""))

            # Downloads
            radar_fig = plot_radar_risk_chart({
                "Imaging": min(100, int(img_findings.get("primary_confidence", 20))),
                "Labs": max(10, int(100 - lab_summary["health_index"])),
                "Urgency": fusion_result["triage_score"],
                "Inflammation": 85 if any(b["key"] in ("wbc", "crp", "esr") and b["status"] != "Normal" for b in biomarkers) else 15,
                "Metabolic": 75 if any(b["key"] in ("glucose", "creatinine", "bun") and b["status"] != "Normal" for b in biomarkers) else 20,
            })
            html_report = generate_html_medical_report(effective_meta, img_findings, lab_summary, fusion_result, heatmap_overlay=overlay, radar_fig=radar_fig)
            pdf_bytes = generate_pdf_medical_report(effective_meta, img_findings, lab_summary, fusion_result, heatmap_overlay=overlay, radar_fig=radar_fig)

            d1, d2 = st.columns(2)
            with d1:
                st.download_button("Download PDF Report", data=pdf_bytes, file_name=f"Report_{effective_meta['patient_id']}.pdf", mime="application/pdf", use_container_width=True)
            with d2:
                st.download_button("Download HTML Report", data=html_report, file_name=f"Report_{effective_meta['patient_id']}.html", mime="text/html", use_container_width=True)


# ==========================================
# PAGE 3: DR. AI CHAT
# ==========================================
elif st.session_state.active_page == "Assistant":
    st.markdown("#### Ask Dr. AI about the current case or medical guidelines")
    if st.session_state.last_case_context:
        st.caption(f"Active Case: {st.session_state.last_case_context}")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_query = st.chat_input("Ask a question (e.g., What do these lab values mean?)...")
    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        ctx = st.session_state.last_case_context or st.session_state.current_report_text[:300]
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                ai_response = rag_engine.ask_ai_assistant(
                    query=user_query,
                    context_findings=ctx,
                    gemini_api_key=gemini_key if gemini_key else None,
                )
                st.markdown(ai_response)
                st.session_state.chat_history.append({"role": "assistant", "content": ai_response})

    with st.expander("Browse or Add Clinical Guidelines", expanded=False):
        q = st.text_input("Search guidelines", value="", placeholder="e.g., Pneumonia or Melanoma")
        for g in rag_engine.query_guidelines(q if q.strip() else "Pneumonia Cardiomegaly Melanoma", n_results=3):
            st.markdown(f"**{g['title']}** ({g['relevance_score']}% match)")
            st.caption(g["content"])

        g_file = st.file_uploader("Upload Custom Guideline (PDF / TXT)", type=["pdf", "txt", "md"], key="custom_guideline_uploader")
        if g_file and st.button("Add Guideline"):
            rag_engine.add_custom_document(title=g_file.name, content=report_parser.extract_text_from_file(g_file))
            st.success(f"Added '{g_file.name}'.")

with st.expander("Medical Disclaimer", expanded=False):
    st.markdown(CLINICAL_DISCLAIMER_TEXT)
