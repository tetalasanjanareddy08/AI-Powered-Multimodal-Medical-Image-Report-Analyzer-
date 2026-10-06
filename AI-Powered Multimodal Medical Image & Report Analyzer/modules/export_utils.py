import io
import datetime
from typing import Dict, Any, List

def generate_html_medical_report(
    patient_info: Dict[str, Any],
    image_findings: Dict[str, Any],
    lab_summary: Dict[str, Any],
    multimodal_assessment: Dict[str, Any]
) -> str:
    """
    Generates a high-resolution, clinical-grade printable HTML medical report with dark/light themes.
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    biomarkers = lab_summary.get("abnormalities", [])
    
    rows_html = ""
    for b in biomarkers:
        status_color = "#dc2626" if b["severity"] == "Critical" else "#d97706"
        rows_html += f"""
        <tr>
            <td style="padding: 8px; border-bottom: 1px solid #e2e8f0; font-weight: 600;">{b['name']}</td>
            <td style="padding: 8px; border-bottom: 1px solid #e2e8f0; font-weight: bold; color: {status_color};">{b['value']} {b['unit']}</td>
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
                <div class="title">🩺 MULTIMODAL CLINICAL ANALYSIS REPORT</div>
                <div style="font-size: 13px; color: #64748b;">AI-Assisted Educational Diagnostic Summary</div>
            </div>
            <div style="text-align: right; font-size: 12px; color: #64748b;">
                <strong>Date & Time:</strong> {timestamp}<br>
                <strong>Dataset:</strong> Synthetic / De-identified
            </div>
        </div>

        <div class="disclaimer-banner">
            ⚠️ <strong>NOT MEDICAL ADVICE:</strong> This report is algorithmically synthesized for academic & research evaluation only. Not for clinical diagnostic use.
        </div>

        <div class="section">
            <div class="section-title">👤 Patient Demographic & Presentation</div>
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
            <div class="section-title">🚨 Multimodal Triage & Differential Diagnosis</div>
            <div class="card">
                <p><strong>Clinical Triage Stratification:</strong> <span class="triage-badge">{multimodal_assessment.get('triage_level', 'Routine')}</span></p>
                <p><strong>Cross-Modal Correlation Finding:</strong><br>
                {multimodal_assessment.get('correlations', ['None'])[0]}</p>
                <strong>Ranked Differential Diagnoses:</strong>
                <ul>{diff_html}</ul>
            </div>
        </div>

        <div class="section">
            <div class="section-title">🧪 Laboratory Biomarkers & Out-of-Range Flags</div>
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
            <div class="section-title">🖼️ Imaging Diagnostic Summary</div>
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
