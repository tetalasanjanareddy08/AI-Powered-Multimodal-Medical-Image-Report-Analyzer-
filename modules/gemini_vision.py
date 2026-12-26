"""
Gemini Vision integration for medical image description.

Sends the image to Google's Gemini multimodal API - all compute happens in
the cloud, so the local laptop does zero heavy lifting. Requires a free API
key from Google AI Studio.
"""
import numpy as np
from PIL import Image


def analyze_image_with_gemini(img_rgb: np.ndarray, modality_label: str,
                              api_key: str) -> str:
    """
    Returns a plain-language Gemini description of findings in the image.
    Raises on failure - caller should handle gracefully.
    """
    from google import genai

    client = genai.Client(api_key=api_key.strip())
    pil_img = Image.fromarray(img_rgb).convert("RGB")

    prompt = (
        f"You are a medical imaging analysis assistant. The attached image is a "
        f"{modality_label}. "
        "Describe what you see in this image for an educational demonstration. "
        "Respond in this exact structure:\n"
        "1. **Visible Findings** - 3-5 bullet points describing observable features\n"
        "2. **Possible Interpretations** - what these findings could suggest (use cautious language like 'may indicate')\n"
        "3. **Recommendation** - what a clinician might typically do next\n"
        "Keep it concise and factual. This is educational only, not a diagnosis."
    )

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=[prompt, pil_img],
    )
    return response.text
