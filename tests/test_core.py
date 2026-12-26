"""
Core unit tests for the AI-Powered Multimodal Medical Image & Report Analyzer.

Runnable with either:
    python -m unittest discover -s tests -v
or:
    pytest
"""
import unittest
import numpy as np

from modules.report_parser import MedicalReportParser
from modules.multimodal_engine import MultimodalFusionEngine, _parse_vitals
from modules.image_analyzer import MedicalImageAnalyzer
from modules.synthetic_data import (
    PRELOADED_DEMO_CASES,
    generate_synthetic_chest_xray,
    generate_synthetic_brain_mri,
    generate_synthetic_dermoscopy,
)
from modules.export_utils import generate_html_medical_report, generate_pdf_medical_report
from modules.rag_engine import MedicalRAGEngine


class TestReportParser(unittest.TestCase):
    def setUp(self):
        self.parser = MedicalReportParser()

    def test_extracts_standard_biomarkers(self):
        text = "WBC: 14.8 x10^3/uL\nCRP: 28.4 mg/L\nGlucose: 92 mg/dL\n"
        bios = self.parser.extract_lab_biomarkers(text)
        by_key = {b["key"]: b for b in bios}
        self.assertIn("wbc", by_key)
        self.assertEqual(by_key["wbc"]["status"], "High")
        self.assertIn("crp", by_key)
        self.assertEqual(by_key["crp"]["severity"], "Critical")
        self.assertIn("glucose", by_key)
        self.assertEqual(by_key["glucose"]["status"], "Normal")

    def test_sex_specific_reference_ranges(self):
        text = "Hemoglobin: 12.8 g/dL"
        male_res = self.parser.extract_lab_biomarkers(text, gender="Male")[0]
        female_res = self.parser.extract_lab_biomarkers(text, gender="Female")[0]
        self.assertEqual(male_res["status"], "Low")      # male ref >= 13.5
        self.assertEqual(female_res["status"], "Normal") # female ref 12.0-15.5

    def test_unit_conversion_mmol_to_mg_dl(self):
        text = "Fasting Glucose: 7.0 mmol/L"
        res = self.parser.extract_lab_biomarkers(text)[0]
        self.assertTrue(res["unit_converted"])
        self.assertAlmostEqual(res["value"], 126.13, delta=0.5)
        self.assertEqual(res["status"], "High")

    def test_trend_dataframe(self):
        b1 = self.parser.extract_lab_biomarkers("WBC: 14.0\nCRP: 25.0")
        b2 = self.parser.extract_lab_biomarkers("WBC: 9.0\nCRP: 8.0")
        df = self.parser.build_trend_dataframe([
            {"label": "Day 1", "biomarkers": b1},
            {"label": "Day 3", "biomarkers": b2},
        ])
        self.assertEqual(len(df), 2)
        self.assertIn("Report", df.columns)


class TestMultimodalFusionEngine(unittest.TestCase):
    def setUp(self):
        self.engine = MultimodalFusionEngine()

    def test_vitals_parsing(self):
        vitals = _parse_vitals("BP: 158/94 mmHg | HR: 112 bpm | Temp: 39.2°C | SpO2: 89%")
        self.assertEqual(vitals["sbp"], 158.0)
        self.assertEqual(vitals["hr"], 112.0)
        self.assertAlmostEqual(vitals["temp"], 39.2)
        self.assertEqual(vitals["spo2"], 89.0)

    def test_pneumonia_concordance_and_hypoxemia_escalation(self):
        img = {"primary_finding": "Pneumonia / Consolidation", "primary_confidence": 85.0}
        labs = {
            "health_index": 55.0,
            "abnormalities": [
                {"key": "wbc", "name": "WBC", "value": 15.2, "unit": "x10^3/uL", "status": "High", "severity": "Moderate"},
                {"key": "crp", "name": "CRP", "value": 28.0, "unit": "mg/L", "status": "Critical High", "severity": "Critical"},
            ],
        }
        profile = {"age": 78, "gender": "Male", "vitals": "SpO2: 88% | HR: 122 | Temp: 39.6"}
        res = self.engine.synthesize_multimodal_assessment(img, labs, profile)
        self.assertGreaterEqual(res["triage_score"], 80)
        self.assertIn("Level 2", res["triage_level"])
        self.assertTrue(any("Pneumonia" in d["diagnosis"] for d in res["differential_diagnoses"]))

    def test_pneumothorax_and_histopathology_rules(self):
        ptx = self.engine.synthesize_multimodal_assessment(
            {"primary_finding": "Pneumothorax", "primary_confidence": 80.0},
            {"health_index": 100.0, "abnormalities": []},
            {"age": 30, "gender": "Male", "vitals": "SpO2: 96%"},
        )
        self.assertGreaterEqual(ptx["triage_score"], 80)

        histo = self.engine.synthesize_multimodal_assessment(
            {"primary_finding": "High Grade Dysplasia", "primary_confidence": 75.0},
            {"health_index": 100.0, "abnormalities": []},
            {"age": 55, "gender": "Female", "vitals": ""},
        )
        self.assertTrue(any("Dysplasia" in d["diagnosis"] for d in histo["differential_diagnoses"]))


class TestImageAnalyzerAndExports(unittest.TestCase):
    def setUp(self):
        self.analyzer = MedicalImageAnalyzer()

    def test_synthetic_generators_and_heatmap_alpha(self):
        cxr = np.array(generate_synthetic_chest_xray("pneumonia"))
        mri = np.array(generate_synthetic_brain_mri("lesion"))
        skin = np.array(generate_synthetic_dermoscopy("melanoma"))
        self.assertEqual(cxr.shape, (512, 512, 3))
        self.assertEqual(mri.shape, (512, 512, 3))
        self.assertEqual(skin.shape, (512, 512, 3))

        ov_low, _, _, _ = self.analyzer.generate_attention_heatmap(cxr, "chest_xray", alpha=0.1)
        ov_high, _, _, _ = self.analyzer.generate_attention_heatmap(cxr, "chest_xray", alpha=0.8)
        self.assertFalse(np.array_equal(ov_low, ov_high))

    def test_modality_mismatch_detection(self):
        skin = np.array(generate_synthetic_dermoscopy("melanoma"))
        cxr = np.array(generate_synthetic_chest_xray("pneumonia"))
        # Color skin photo passed as chest_xray -> blocked
        res_bad_cxr = self.analyzer.classify_image_pathology(skin, "chest_xray", use_pretrained=False)
        self.assertTrue(res_bad_cxr.get("modality_mismatch"))
        self.assertEqual(res_bad_cxr.get("suggested_modality"), "skin_dermoscopy")
        # Grayscale chest_xray passed as skin_dermoscopy -> blocked
        res_bad_skin = self.analyzer.classify_image_pathology(cxr, "skin_dermoscopy", use_pretrained=False)
        self.assertTrue(res_bad_skin.get("modality_mismatch"))
        self.assertEqual(res_bad_skin.get("suggested_modality"), "chest_xray")

    def test_html_and_pdf_export(self):
        cxr = np.array(generate_synthetic_chest_xray("pneumonia"))
        ov, _, _, _ = self.analyzer.generate_attention_heatmap(cxr, "chest_xray", alpha=0.45)
        patient = {"patient_id": "PT-TEST", "age": 45, "gender": "Male", "vitals": "BP: 120/80", "chief_complaint": "Cough"}
        img_f = {"primary_finding": "Pneumonia / Consolidation", "primary_confidence": 82.0, "modality_name": "Chest X-Ray"}
        lab_s = {"health_index": 60.0, "abnormalities": []}
        assess = MultimodalFusionEngine().synthesize_multimodal_assessment(img_f, lab_s, patient)

        html = generate_html_medical_report(patient, img_f, lab_s, assess, heatmap_overlay=ov)
        self.assertIn("data:image/png;base64,", html)
        self.assertIn("PT-TEST", html)

        pdf_bytes = generate_pdf_medical_report(patient, img_f, lab_s, assess, heatmap_overlay=ov)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))

    def test_demo_cases_loadable(self):
        self.assertGreaterEqual(len(PRELOADED_DEMO_CASES), 3)
        for key, case in PRELOADED_DEMO_CASES.items():
            img = case["sample_image_generator"]()
            self.assertIsNotNone(img, msg=f"Demo case {key} failed to generate image")


class TestRAGEngine(unittest.TestCase):
    def test_custom_document_ingestion_and_query(self):
        rag = MedicalRAGEngine()
        doc = rag.add_custom_document(
            title="Test Hypothermia Protocol",
            content="Core temperature below 35C requires active external rewarming and cardiac monitoring.",
            category="Emergency",
        )
        self.assertEqual(doc["title"], "Test Hypothermia Protocol")
        hits = rag.query_guidelines("hypothermia rewarming protocol", n_results=3)
        self.assertTrue(any("Hypothermia" in h["title"] or "rewarming" in h["content"].lower() for h in hits))

    def test_shorthand_treatment_query_with_pneumonia_context(self):
        rag = MedicalRAGEngine()
        ctx = (
            "Patient: 45yo Male. Vitals: BP: 128/82 | SpO2: 93%. "
            "Complaint: Acute productive cough, fever. "
            "Imaging: Pulmonary Infiltrate (68.0%). Abnormal Labs: WBC High."
        )
        ans = rag.ask_ai_assistant("wt medicines sld i use", context_findings=ctx)
        self.assertIn("ATS/IDSA", ans)
        self.assertIn("Educational Notice", ans)


if __name__ == "__main__":
    unittest.main()
