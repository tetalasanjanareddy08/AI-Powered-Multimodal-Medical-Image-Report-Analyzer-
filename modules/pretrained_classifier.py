"""
Pretrained Deep Learning Classifiers for Medical Imaging.

- Chest X-Ray : TorchXRayVision DenseNet121 pretrained on CheXpert (Stanford,
                 ~224k frontal chest radiographs, 14 pathology labels).
- All other modalities : OpenAI CLIP (ViT-B/32) zero-shot classifier with
                 modality-specific clinical text prompts.

Both models are loaded lazily and cached for the lifetime of the app. If a
model cannot be downloaded/loaded, the caller falls back to the heuristic
engine in modules.image_analyzer.
"""
import io
import os
import sys
import numpy as np
from PIL import Image

from modules.constants import IMAGE_MODALITIES

# Windows consoles default to cp1252 which crashes tqdm/unicode progress bars
# during weight downloads. Force UTF-8 with replacement so downloads succeed.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# CheXpert (torchxrayvision) label -> app pathology label aggregation
# ---------------------------------------------------------------------------
# App targets for chest_xray:
#   ["Normal", "Pneumonia / Consolidation", "Cardiomegaly", "Pneumothorax",
#    "Pleural Effusion", "Atelectasis", "Pulmonary Infiltrate"]
_CHEXPERT_AGGREGATION = {
    "Pneumonia / Consolidation": ["Pneumonia", "Consolidation", "Lung Opacity"],
    "Cardiomegaly": ["Cardiomegaly", "Enlarged Cardiomediastinum"],
    "Pneumothorax": ["Pneumothorax"],
    "Pleural Effusion": ["Effusion"],
    "Atelectasis": ["Atelectasis"],
    "Pulmonary Infiltrate": ["Infiltration", "Lung Lesion", "Lung Opacity"],
}

# Zero-shot CLIP prompts per modality -> app pathology label.
# Each pathology maps to several natural-language prompts; scores are averaged.
_CLIP_PROMPTS = {
    "skin_dermoscopy": {
        "Benign Melanocytic Nevus": [
            "a benign melanocytic nevus, a symmetric brown skin mole with uniform color",
            "a harmless symmetric pigmented skin spot, regular borders",
        ],
        "Melanoma": [
            "a malignant melanoma skin lesion, asymmetric with irregular borders and multiple colors",
            "a suspicious melanoma, dark irregular skin lesion with color variation",
        ],
        "Basal Cell Carcinoma": [
            "a basal cell carcinoma skin lesion, pearly papule with telangiectasia",
            "a basal cell carcinoma, ulcerated skin nodule",
        ],
        "Seborrheic Keratosis": [
            "a seborrheic keratosis, waxy stuck-on skin lesion with keratotic surface",
            "a benign seborrheic keratosis skin growth, rough verrucous surface",
        ],
        "Actinic Keratosis": [
            "an actinic keratosis, scaly red precancerous sun-damaged skin patch",
            "a solar keratosis lesion, rough erythematous scaly skin patch",
        ],
    },
    "brain_mri": {
        "Normal / Age-appropriate": [
            "a normal brain MRI scan with symmetric hemispheres and normal ventricles",
            "a healthy brain MRI, no abnormal signal intensity",
        ],
        "Focal Hyperintensity / Lesion": [
            "a brain MRI showing a focal hyperintense lesion or tumor",
            "a brain scan with an abnormal bright lesion or mass",
        ],
        "Edema / Mass Effect": [
            "a brain MRI showing cerebral edema and mass effect with midline shift",
            "brain scan with swelling and compression of brain structures",
        ],
        "Ventricular Asymmetry": [
            "a brain MRI showing enlarged or asymmetric ventricles suggesting hydrocephalus",
            "brain scan with dilated ventricles and cerebrospinal fluid accumulation",
        ],
        "Ischemic Gliosis": [
            "a brain MRI showing ischemic gliosis or chronic stroke changes",
            "brain scan with periventricular white matter disease",
        ],
    },
    "ct_scan": {
        "Normal": [
            "a normal CT scan with no abnormal findings",
            "a healthy CT scan image",
        ],
        "Hyperdense Focus / Nodule": [
            "a CT scan showing a hyperdense nodule or calcified focus",
            "a CT image with a dense abnormal opacity or nodule",
        ],
        "Acute Inflammation": [
            "a CT scan showing acute inflammation or ground-glass opacities",
            "a CT image with inflammatory infiltrates",
        ],
        "Fluid Collection": [
            "a CT scan showing a fluid collection, cyst or effusion",
            "a CT image with a hypodense fluid-filled structure",
        ],
        "Bone Fracture / Disruption": [
            "a CT scan showing a bone fracture or cortical disruption",
            "a CT image with a visible bone fracture line",
        ],
    },
    "histopathology": {
        "Benign Tissue Architecture": [
            "a benign histopathology slide with normal tissue architecture",
            "a normal H&E stained tissue section",
        ],
        "Atypical Cellular Proliferation": [
            "a histopathology slide showing atypical cellular proliferation",
            "an H&E slide with abnormal rapidly dividing cells",
        ],
        "High Grade Dysplasia": [
            "a histopathology slide showing high grade dysplasia and nuclear atypia",
            "an H&E section with severe cellular dysplasia",
        ],
        "Inflammatory Infiltrate": [
            "a histopathology slide showing inflammatory cell infiltrate",
            "an H&E section with dense inflammatory cells",
        ],
    },
}


class PretrainedMedicalClassifier:
    """
    Singleton-friendly wrapper that lazily loads pretrained models and returns
    predictions in the same schema used by MedicalImageAnalyzer.
    """

    _instance = None

    def __init__(self):
        self._xrv_model = None
        self._xrv_pathologies = None
        self._xrv_transform = None
        self._clip_model = None
        self._clip_processor = None
        self.engine_status = {"chest_xray": False, "clip_zero_shot": False,
                              "skin_model": False}
        self._skin_model = None
        self._skin_config = None
        self._skin_transform = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
            cls._instance._load_models()
        return cls._instance

    # ------------------------------------------------------------------
    def _load_models(self):
        self._load_torchxrayvision()
        self._load_skin_model()
        # CLIP (~350MB) is intentionally NOT loaded here - it is fetched lazily
        # the first time a non-chest modality is classified, keeping startup fast.

    # ------------------------------------------------------------------
    # Skin lesion: EfficientNet-B0 fine-tuned on ISIC 2018 / HAM10000 (~16MB)
    # ------------------------------------------------------------------
    _SKIN_REPO = "adeIaide/skin-lesion-7class-efficientnet"
    _SKIN_CLASS_MAP = {
        "MEL": "Melanoma",
        "NV": "Benign Melanocytic Nevus",
        "BCC": "Basal Cell Carcinoma",
        "AKIEC": "Actinic Keratosis",
        "BKL": "Seborrheic Keratosis",
        "DF": "Dermatofibroma",
        "VASC": "Vascular Lesion",
    }

    def _load_skin_model(self):
        try:
            import json
            import torch
            import torch.nn as nn
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
            from torchvision import models, transforms

            torch.set_num_threads(min(4, (os.cpu_count() or 4)))
            self._torch = torch

            cfg_path = hf_hub_download(self._SKIN_REPO, "config.json")
            weights_path = hf_hub_download(self._SKIN_REPO, "model.safetensors")
            config = json.loads(open(cfg_path, encoding="utf-8").read())

            class _SkinNet(nn.Module):
                def __init__(self, num_classes: int, dropout: float):
                    super().__init__()
                    network = models.efficientnet_b0(weights=None)
                    emb = network.classifier[1].in_features
                    self.encoder = nn.Sequential(network.features, network.avgpool, nn.Flatten(1))
                    self.dropout = nn.Dropout(dropout)
                    self.classifier = nn.Linear(emb, num_classes)

                def forward(self, x):
                    return self.classifier(self.dropout(self.encoder(x)))

            model = _SkinNet(int(config["num_classes"]), float(config.get("dropout", 0.3)))
            model.load_state_dict(load_file(weights_path, device="cpu"))
            model.eval()

            norm = config["normalization"]
            size = int(config.get("image_size", 320))
            self._skin_transform = transforms.Compose([
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(norm["mean"], norm["std"]),
            ])
            self._skin_model = model
            self._skin_config = config
            self.engine_status["skin_model"] = True
            print("[Pretrained] Loaded EfficientNet-B0 ISIC/HAM10000 skin classifier (~16MB)")
        except Exception as exc:
            print(f"[Pretrained] Skin lesion model unavailable: {exc}")
            self.engine_status["skin_model"] = False

    def _ensure_clip(self) -> bool:
        if self.engine_status["clip_zero_shot"]:
            return True
        self._load_clip()
        return self.engine_status["clip_zero_shot"]

    def _load_torchxrayvision(self):
        try:
            import torch
            import torchxrayvision as xrv  # noqa: F401 - registers model weights

            # Cap CPU threads so inference doesn't peg the laptop
            torch.set_num_threads(min(4, (os.cpu_count() or 4)))
            self._torch = torch
            model = xrv.models.DenseNet(weights="densenet121-res224-all")
            model.eval()
            self._xrv_model = model
            self._xrv_pathologies = list(model.pathologies)

            # CheXpert DenseNet was trained on ~12-bit scaled inputs: map
            # [0,1] -> [-1024,1024]. Other scalings produce degenerate outputs.
            def prep(img_pil):
                g = img_pil.convert("L").resize((224, 224), Image.BILINEAR)
                arr = np.asarray(g, dtype=np.float32) / 255.0
                arr = arr * 2048.0 - 1024.0
                t = self._torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
                return t

            self._xrv_transform = prep
            self.engine_status["chest_xray"] = True
            print(f"[Pretrained] Loaded TorchXRayVision DenseNet121 CheXpert "
                  f"({len(self._xrv_pathologies)} labels)")
        except Exception as exc:  # pragma: no cover - environment dependent
            print(f"[Pretrained] TorchXRayVision unavailable: {exc}")
            self.engine_status["chest_xray"] = False

    def _load_clip(self):
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            torch.set_num_threads(min(4, (os.cpu_count() or 4)))
            name = "openai/clip-vit-base-patch32"
            self._clip_processor = CLIPProcessor.from_pretrained(name)
            self._clip_model = CLIPModel.from_pretrained(name)
            self._clip_model.eval()
            self.engine_status["clip_zero_shot"] = True
            print(f"[Pretrained] Loaded CLIP zero-shot model ({name})")
        except Exception as exc:  # pragma: no cover - environment dependent
            print(f"[Pretrained] CLIP unavailable: {exc}")
            self.engine_status["clip_zero_shot"] = False

    # ------------------------------------------------------------------
    @staticmethod
    def _severity(score: float) -> str:
        if score >= 0.60:
            return "High"
        if score >= 0.25:
            return "Moderate"
        return "Low"

    def _normalise_scores(self, raw: dict) -> list:
        """raw: {app_label: score in [0,1]} -> sorted prediction list."""
        ordered = sorted(raw.items(), key=lambda kv: kv[1], reverse=True)
        total = sum(max(v, 0.0) for _, v in ordered) + 1e-9
        preds = []
        for label, score in ordered:
            pct = score / total
            preds.append({
                "condition": label,
                "confidence": round(float(min(0.99, pct) * 100), 1),
                "severity": self._severity(pct),
            })
        return preds

    # ------------------------------------------------------------------
    def classify_chest_xray(self, img_rgb: np.ndarray) -> dict:
        """Real CheXpert inference via TorchXRayVision DenseNet121."""
        pil_img = Image.fromarray(img_rgb).convert("L")
        tensor = self._xrv_transform(pil_img)
        with self._torch.no_grad():
            logits = self._xrv_model(tensor)
            # CheXpert is multi-label -> sigmoid per-class probabilities
            probs = self._torch.sigmoid(logits)[0].cpu().numpy()

        prob_map = {p: float(probs[i]) for i, p in enumerate(self._xrv_pathologies) if p}

        # Aggregate model outputs into the app's pathology labels.
        # "Normal"has no direct model label - derive it as the complement
        # of the strongest pathology evidence.
        raw = {}
        for app_label, chex_labels in _CHEXPERT_AGGREGATION.items():
            raw[app_label] = max(prob_map.get(l, 0.0) for l in chex_labels)

        # Surface additional strong findings the app's 7 buckets don't cover
        # (Mass, Nodule, Hernia, Emphysema, Fibrosis, Edema, Fracture, ...).
        covered = {l for labels in _CHEXPERT_AGGREGATION.values() for l in labels}
        for label, prob in prob_map.items():
            if label not in covered and prob > 0.55:
                raw[label.replace("_", "")] = prob

        best_pathology = max(raw.values())
        raw["Normal"] = max(0.0, 1.0 - best_pathology * 1.5)

        # CheXpert sigmoid outputs cluster near 0.6 for many labels, so a plain
        # sum-to-1 normalisation looks flat. Convert to logits and apply a
        # low-temperature softmax across the app's labels - preserves ranking
        # while spreading the displayed confidences apart.
        import math
        temperature = 0.2
        eps = 1e-4
        logits = {}
        for k, v in raw.items():
            p = min(max(v, eps), 1 - eps)
            logits[k] = math.log(p / (1 - p)) / temperature
        max_logit = max(logits.values())
        exps = {k: math.exp(v - max_logit) for k, v in logits.items()}
        z = sum(exps.values())
        raw = {k: v / z for k, v in exps.items()}

        preds = self._normalise_scores(raw)
        return {
            "primary_finding": preds[0]["condition"],
            "primary_confidence": preds[0]["confidence"],
            "all_predictions": preds,
            "modality_name": IMAGE_MODALITIES["chest_xray"]["name"],
            "engine": "TorchXRayVision DenseNet121 (CheXpert pretrained)",
            "raw_chexpert": {k: round(v, 4) for k, v in prob_map.items()},
        }

    # ------------------------------------------------------------------
    def classify_skin_lesion(self, img_rgb: np.ndarray) -> dict:
        """Real ISIC/HAM10000 inference via EfficientNet-B0."""
        pil_img = Image.fromarray(img_rgb).convert("RGB")
        tensor = self._skin_transform(pil_img).unsqueeze(0)
        with self._torch.no_grad():
            probs = self._torch.softmax(self._skin_model(tensor), dim=1)[0].cpu().numpy()

        class_names = self._skin_config["class_names"]
        raw = {}
        for i, cls in enumerate(class_names):
            label = self._SKIN_CLASS_MAP.get(cls, cls)
            raw[label] = float(probs[i])

        preds = self._normalise_scores(raw)
        return {
            "primary_finding": preds[0]["condition"],
            "primary_confidence": preds[0]["confidence"],
            "all_predictions": preds,
            "modality_name": IMAGE_MODALITIES["skin_dermoscopy"]["name"],
            "engine": "EfficientNet-B0 (ISIC 2018 / HAM10000 pretrained)",
        }

    # ------------------------------------------------------------------
    def classify_clip_zero_shot(self, img_rgb: np.ndarray, modality: str) -> dict:
        """CLIP zero-shot classification for non-chest modalities."""
        prompts_map = _CLIP_PROMPTS.get(modality)
        if not prompts_map:
            raise ValueError(f"No CLIP prompts defined for modality '{modality}'")

        pil_img = Image.fromarray(img_rgb).convert("RGB")
        labels = list(prompts_map.keys())
        texts = [p for label in labels for p in prompts_map[label]]
        counts = [len(prompts_map[l]) for l in labels]

        import torch
        inputs = self._clip_processor(text=texts, images=pil_img,
                                      return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = self._clip_model(**inputs)
        logits = outputs.logits_per_image[0]
        probs = torch.softmax(logits, dim=0).cpu().numpy()

        raw = {}
        idx = 0
        for label, n in zip(labels, counts):
            raw[label] = float(np.mean(probs[idx:idx + n]))
            idx += n

        preds = self._normalise_scores(raw)
        return {
            "primary_finding": preds[0]["condition"],
            "primary_confidence": preds[0]["confidence"],
            "all_predictions": preds,
            "modality_name": IMAGE_MODALITIES[modality]["name"],
            "engine": "OpenAI CLIP ViT-B/32 zero-shot",
        }

    # ------------------------------------------------------------------
    def classify(self, img_rgb: np.ndarray, modality: str) -> dict:
        """Dispatch to the best available pretrained engine for the modality."""
        if modality == "chest_xray" and self.engine_status["chest_xray"]:
            return self.classify_chest_xray(img_rgb)
        if modality == "skin_dermoscopy" and self.engine_status["skin_model"]:
            return self.classify_skin_lesion(img_rgb)
        if modality in _CLIP_PROMPTS and self._ensure_clip():
            return self.classify_clip_zero_shot(img_rgb, modality)
        # Chest xray fallback: CLIP is better than random if xrv missing
        if modality == "chest_xray" and self._ensure_clip():
            chest_prompts = {
                "Normal": ["a normal chest x-ray with clear lungs",
                           "a healthy frontal chest radiograph"],
                "Pneumonia / Consolidation": [
                    "a chest x-ray showing pneumonia with lung consolidation",
                    "a chest radiograph with airspace opacity in the lung"],
                "Cardiomegaly": ["a chest x-ray showing cardiomegaly, enlarged cardiac silhouette",
                                 "a chest radiograph with an enlarged heart"],
                "Pneumothorax": ["a chest x-ray showing pneumothorax with collapsed lung",
                                 "a chest radiograph with a visible pleural line and absent lung markings"],
                "Pleural Effusion": ["a chest x-ray showing pleural effusion with blunted costophrenic angle",
                                     "a chest radiograph with fluid in the pleural space"],
                "Atelectasis": ["a chest x-ray showing atelectasis, collapsed lung tissue",
                                "a chest radiograph with linear atelectasis"],
                "Pulmonary Infiltrate": ["a chest x-ray showing pulmonary infiltrates",
                                         "a chest radiograph with patchy lung opacities"],
            }
            prompts_map = chest_prompts
            pil_img = Image.fromarray(img_rgb).convert("RGB")
            labels = list(prompts_map.keys())
            texts = [p for l in labels for p in prompts_map[l]]
            counts = [len(prompts_map[l]) for l in labels]
            import torch
            inputs = self._clip_processor(text=texts, images=pil_img,
                                          return_tensors="pt", padding=True)
            with torch.no_grad():
                outputs = self._clip_model(**inputs)
            probs = torch.softmax(outputs.logits_per_image[0], dim=0).cpu().numpy()
            raw, idx = {}, 0
            for label, n in zip(labels, counts):
                raw[label] = float(np.mean(probs[idx:idx + n]))
                idx += n
            preds = self._normalise_scores(raw)
            return {
                "primary_finding": preds[0]["condition"],
                "primary_confidence": preds[0]["confidence"],
                "all_predictions": preds,
                "modality_name": IMAGE_MODALITIES[modality]["name"],
                "engine": "OpenAI CLIP ViT-B/32 zero-shot (xrv fallback)",
            }
        raise RuntimeError("No pretrained image model available")

    def compute_gradcam_chest_xray(self, img_rgb: np.ndarray, target_index: int = None) -> np.ndarray:
        """
        Computes a real Grad-CAM activation map (uint8, shape HxW, 0-255) from the
        final convolutional feature block of TorchXRayVision DenseNet121.
        Returns None if the model is unavailable or backward pass fails.
        """
        if not self.engine_status.get("chest_xray") or self._xrv_model is None:
            return None
        try:
            import cv2
            torch = self._torch
            model = self._xrv_model
            h, w = img_rgb.shape[:2]

            activations = []
            gradients = []

            target_layer = model.features[-1]

            def fwd_hook(_module, _inp, out):
                activations.append(out.detach())

            def bwd_hook(_module, _grad_in, grad_out):
                if grad_out and grad_out[0] is not None:
                    gradients.append(grad_out[0].detach())

            h_fwd = target_layer.register_forward_hook(fwd_hook)
            h_bwd = target_layer.register_full_backward_hook(bwd_hook)
            try:
                pil_img = Image.fromarray(img_rgb).convert("L")
                tensor = self._xrv_transform(pil_img).requires_grad_(True)
                model.zero_grad(set_to_none=True)
                logits = model(tensor)
                if target_index is None:
                    target_index = int(torch.argmax(logits[0]).item())
                score = logits[0, target_index]
                score.backward()
            finally:
                h_fwd.remove()
                h_bwd.remove()

            if not activations or not gradients:
                return None

            act = activations[0][0]   # [C, h', w']
            grad = gradients[0][0]    # [C, h', w']
            weights = grad.mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()

            cam = cam - cam.min()
            if cam.max() > 1e-8:
                cam = cam / cam.max()
            cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
            return np.clip(cam * 255.0, 0, 255).astype(np.uint8)
        except Exception:
            return None
