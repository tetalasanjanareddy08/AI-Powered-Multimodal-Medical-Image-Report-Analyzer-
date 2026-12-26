import base64
import datetime
import io
import textwrap
from typing import Dict, Any, Optional

import numpy as np
from PIL import Image


def _img_array_to_base64(img_rgb: Optional[np.ndarray]) -> Optional[str]:
    if img_rgb is None:
        return None
    buf = io.BytesIO()
    Image.fromarray(img_rgb).convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _fig_to_base64(fig) -> Optional[str]:
    if fig is None:
        return None
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=140)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def generate_html_medical_report(
    patient_info: Dict[str, Any],
    image_findings: Dict[str, Any],
    lab_summary: Dict[str, Any],
    multimodal_assessment: Dict[str, Any],
    heatmap_overlay: Optional[np.ndarray] = None,
    radar_fig=None,
) -> str:
    """
    Generates a clinical-grade printable HTML medical report with optional embedded
    Grad-CAM overlay and multimodal risk radar chart.
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    biomarkers = lab_summary.get("abnormalities", [])

    rows_html = ""
    for b in biomarkers:
        status_color = "#dc2626" if b["severity"] == "Critical" else "#d97706"
        conv_note = f" <small style='color:#64748b'>(from {b.get('original_value')} {b.get('original_unit')})</small>" if b.get("unit_converted") else ""
        rows_html += f"""
        <tr>
            <td style="padding: 8px; border-bottom: 1px solid #e2e8f0; font-weight: 600;">{b['name']}</td>
            <td style="padding: 8px; border-bottom: 1px solid #e2e8f0; font-weight: bold; color: {status_color};">{b['value']} {b['unit']}{conv_note}</td>
            <td style="padding: 8px; border-bottom: 1px solid #e2e8f0;">{b['ref_min']} - {b['ref_max']} {b['unit']}</td>
            <td style="padding: 8px; border-bottom: 1px solid #e2e8f0; color: {status_color}; font-weight: 600;">{b['status']} ({b['delta_pct']:+0.1f}%)</td>
        </tr>
        """

    diff_html = ""
    for d in multimodal_assessment.get("differential_diagnoses", []):
        diff_html += f"""
        <li style="margin-bottom: 6px;">
            <strong>{d['diagnosis']}</strong> - Prob: <em>{d['probability']}%</em> ({d['urgency']})
        </li>
        """

    corr_html = "".join(
        f"<li style='margin-bottom:4px;'>{c}</li>"
        for c in multimodal_assessment.get("correlations", ["No discordant cross-modal conflicts detected."])
    )

    hm_b64 = _img_array_to_base64(heatmap_overlay)
    radar_b64 = _fig_to_base64(radar_fig)
    visuals_html = ""
    if hm_b64 or radar_b64:
        left = f"<div class='card' style='text-align:center;'><strong>Grad-CAM / ROI Overlay</strong><br><img src='data:image/png;base64,{hm_b64}' style='max-width:100%;max-height:280px;margin-top:8px;border-radius:6px;'></div>" if hm_b64 else ""
        right = f"<div class='card' style='text-align:center;'><strong>Multimodal Risk Matrix</strong><br><img src='data:image/png;base64,{radar_b64}' style='max-width:100%;max-height:280px;margin-top:8px;border-radius:6px;'></div>" if radar_b64 else ""
        visuals_html = f"""
        <div class="section">
            <div class="section-title">Diagnostic Visuals</div>
            <div class="grid">{left}{right}</div>
        </div>
        """

    narrative_html = ""
    if multimodal_assessment.get("ai_narrative"):
        narrative_html = f"""
        <div class="section">
            <div class="section-title">AI Cross-Modal Synthesis Narrative</div>
            <div class="card" style="white-space: pre-wrap;">{multimodal_assessment['ai_narrative']}</div>
        </div>
        """

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Multimodal Medical Analysis Report - {patient_info.get('patient_id', 'SYN-001')}</title>
        <style>
            body {{ font-family: 'Segoe UI', Helvetica, Arial, sans-serif; color: #1e293b; margin: 30px; line-height: 1.5; background: #fff; }}
            .header {{ display: flex; justify-content: space-between; border-bottom: 2px solid #0284c7; padding-bottom: 15px; margin-bottom: 20px; }}
            .title {{ font-size: 24px; font-weight: bold; color: #0369a1; }}
            .disclaimer-banner {{ background: #fef2f2; border: 1px solid #f87171; color: #991b1b; padding: 12px; border-radius: 6px; font-size: 12px; margin-bottom: 20px; }}
            .section {{ margin-bottom: 25px; }}
            .section-title {{ font-size: 16px; font-weight: bold; color: #0f172a; border-left: 4px solid #0284c7; padding-left: 8px; margin-bottom: 10px; }}
            .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 15px; }}
            .card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; }}
            table {{ width: 100%; border-collapse: collapse; text-align: left; font-size: 13px; }}
            th {{ background: #f1f5f9; padding: 8px; border-bottom: 2px solid #cbd5e1; }}
            .triage-badge {{ display: inline-block; padding: 4px 10px; border-radius: 20px; font-weight: bold; color: white; background: {multimodal_assessment.get('triage_color', '#0284c7')}; }}
        </style>
    </head>
    <body>
        <div class="header">
            <div>
                <div class="title">MULTIMODAL CLINICAL ANALYSIS REPORT</div>
                <div style="font-size: 13px; color: #64748b;">AI-Assisted Educational Diagnostic Summary</div>
            </div>
            <div style="text-align: right; font-size: 12px; color: #64748b;">
                <strong>Date & Time:</strong> {timestamp}<br>
                <strong>Dataset:</strong> Synthetic / De-identified
            </div>
        </div>

        <div class="disclaimer-banner">
            <strong>EDUCATIONAL PROTOTYPE ONLY:</strong> Not for clinical diagnosis or treatment decisions. Always consult a qualified physician.
        </div>

        <div class="section">
            <div class="section-title">Patient Demographic & Presentation</div>
            <div class="grid">
                <div class="card">
                    <strong>ID:</strong> {patient_info.get('patient_id', 'N/A')}<br>
                    <strong>Age / Gender:</strong> {patient_info.get('age', 'N/A')} yrs / {patient_info.get('gender', 'N/A')}<br>
                    <strong>Vitals:</strong> {patient_info.get('vitals', 'N/A')}
                </div>
                <div class="card">
                    <strong>Chief Complaint:</strong><br>
                    {patient_info.get('chief_complaint', 'None recorded')}
                </div>
            </div>
        </div>

        <div class="section">
            <div class="section-title">Multimodal Triage & Differential Diagnosis</div>
            <div class="card">
                <p><strong>Clinical Triage Stratification:</strong> <span class="triage-badge">{multimodal_assessment.get('triage_level', 'Routine')}</span></p>
                <p><strong>Urgency Score:</strong> {multimodal_assessment.get('triage_score', 'N/A')}/100 | <strong>Lab Health Index:</strong> {multimodal_assessment.get('lab_health_index', 'N/A')}/100</p>
                <strong>Cross-Modal Correlations:</strong>
                <ul>{corr_html}</ul>
                <strong>Ranked Differential Diagnoses:</strong>
                <ul>{diff_html}</ul>
            </div>
        </div>

        {narrative_html}
        {visuals_html}

        <div class="section">
            <div class="section-title">Laboratory Biomarkers & Out-of-Range Flags</div>
            <table class="card">
                <thead>
                    <tr>
                        <th>Biomarker</th>
                        <th>Observed</th>
                        <th>Reference Range</th>
                        <th>Status</th>
                    </tr>
                </thead>
                <tbody>
                    {rows_html if rows_html else '<tr><td colspan="4" style="padding: 10px; text-align: center; color: #64748b;">All extracted biomarkers within normal limits</td></tr>'}
                </tbody>
            </table>
        </div>

        <div class="section">
            <div class="section-title">Imaging Diagnostic Summary</div>
            <div class="card">
                <strong>Primary Finding:</strong> {image_findings.get('primary_finding', 'N/A')} (Confidence: {image_findings.get('primary_confidence', 0)}%)<br>
                <strong>Modality:</strong> {image_findings.get('modality_name', 'Radiograph / Image')}
            </div>
        </div>

        <div style="font-size: 11px; color: #94a3b8; text-align: center; margin-top: 30px; border-top: 1px solid #e2e8f0; padding-top: 10px;">
            Generated by AI-Powered Multimodal Medical Image & Report Analyzer System | Academic Research Edition
        </div>
    </body>
    </html>
    """
    return html


def generate_pdf_medical_report(
    patient_info: Dict[str, Any],
    image_findings: Dict[str, Any],
    lab_summary: Dict[str, Any],
    multimodal_assessment: Dict[str, Any],
    heatmap_overlay: Optional[np.ndarray] = None,
    radar_fig=None,
) -> bytes:
    """
    Generates a printable multi-page PDF clinical summary using Matplotlib PdfPages
    (zero extra dependencies required beyond matplotlib/numpy/PIL).
    """
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    buf = io.BytesIO()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with PdfPages(buf) as pdf:
        # Page 1: Structured Text Summary
        fig = plt.figure(figsize=(8.27, 11.69))  # A4
        ax = fig.add_axes([0.07, 0.05, 0.86, 0.90])
        ax.axis("off")

        y = 0.98
        ax.text(0.0, y, "MULTIMODAL CLINICAL ANALYSIS REPORT", fontsize=15, fontweight="bold", color="#0369a1", va="top")
        y -= 0.032
        ax.text(0.0, y, f"Generated: {timestamp}   |   Educational / De-identified Prototype Only", fontsize=8.5, color="#64748b", va="top")
        y -= 0.025
        ax.plot([0, 1], [y, y], color="#0284c7", linewidth=1.5)
        y -= 0.03

        def write_section(title: str, lines: list):
            nonlocal y
            ax.text(0.0, y, title, fontsize=11, fontweight="bold", color="#0f172a", va="top")
            y -= 0.026
            for line in lines:
                for wrapped in textwrap.wrap(str(line), width=92) or [""]:
                    if y < 0.06:
                        return
                    ax.text(0.015, y, wrapped, fontsize=8.8, color="#1e293b", va="top")
                    y -= 0.019
            y -= 0.015

        write_section("1. Patient Demographics & Presentation", [
            f"Patient ID: {patient_info.get('patient_id', 'N/A')}   |   Age/Gender: {patient_info.get('age', 'N/A')} yrs / {patient_info.get('gender', 'N/A')}",
            f"Vitals: {patient_info.get('vitals', 'N/A')}",
            f"Chief Complaint: {patient_info.get('chief_complaint', 'None recorded')}",
        ])

        write_section("2. Imaging Summary", [
            f"Modality: {image_findings.get('modality_name', 'N/A')}",
            f"Primary Finding: {image_findings.get('primary_finding', 'N/A')} ({image_findings.get('primary_confidence', 0)}% confidence)",
        ])

        write_section("3. Triage & Cross-Modal Correlations", [
            f"Triage Level: {multimodal_assessment.get('triage_level', 'Routine')} (Score: {multimodal_assessment.get('triage_score', 'N/A')}/100)",
            f"Lab Health Index: {multimodal_assessment.get('lab_health_index', 'N/A')}/100",
            *[f"- {c}" for c in multimodal_assessment.get("correlations", [])[:6]],
        ])

        write_section("4. Ranked Differential Diagnoses", [
            f"- {d['diagnosis']} ({d['probability']}%, {d['urgency']})"
            for d in multimodal_assessment.get("differential_diagnoses", [])[:6]
        ])

        abnormal = lab_summary.get("abnormalities", [])
        if abnormal:
            lab_lines = [
                f"- {b['name']}: {b['value']} {b['unit']} [Ref: {b['ref_min']}-{b['ref_max']}] -> {b['status']} ({b['delta_pct']:+0.1f}%)"
                for b in abnormal[:14]
            ]
        else:
            lab_lines = ["All extracted biomarkers are within reference ranges."]
        write_section("5. Out-of-Range Laboratory Biomarkers", lab_lines)

        ax.text(
            0.0, 0.015,
            "DISCLAIMER: Experimental academic prototype only. Not intended for clinical diagnosis or treatment.",
            fontsize=7.5, color="#991b1b", style="italic",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Visuals (if provided)
        if heatmap_overlay is not None or radar_fig is not None:
            fig2 = plt.figure(figsize=(8.27, 11.69))
            fig2.suptitle("Diagnostic Visuals — Grad-CAM & Risk Matrix", fontsize=13, fontweight="bold", color="#0369a1", y=0.96)
            if heatmap_overlay is not None:
                ax_hm = fig2.add_axes([0.12, 0.52, 0.76, 0.38])
                ax_hm.imshow(heatmap_overlay)
                ax_hm.set_title("ROI / Grad-CAM Activation Overlay", fontsize=10)
                ax_hm.axis("off")
            if radar_fig is not None:
                r_buf = io.BytesIO()
                radar_fig.savefig(r_buf, format="png", bbox_inches="tight", dpi=130)
                r_buf.seek(0)
                r_img = Image.open(r_buf).convert("RGB")
                ax_rd = fig2.add_axes([0.12, 0.08, 0.76, 0.38])
                ax_rd.imshow(r_img)
                ax_rd.set_title("Multimodal Risk Matrix", fontsize=10)
                ax_rd.axis("off")
            pdf.savefig(fig2)
            plt.close(fig2)

    return buf.getvalue()
