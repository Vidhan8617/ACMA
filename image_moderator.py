import logging
import math
import threading
import time

from functools import lru_cache
from PIL import Image, ImageOps


# ==========================================
# CONFIGURATION
# ==========================================

MODEL = "AdamCodd/vit-base-nsfw-detector"

LOW_THRESHOLD = 0.30
HIGH_THRESHOLD = 0.85

OCR_THRESHOLD = 0.65

lock = threading.Lock()


# ==========================================
# LOAD VISION TRANSFORMER
# ==========================================

@lru_cache(maxsize=1)
def vision():

    from transformers import (
        AutoImageProcessor,
        AutoModelForImageClassification
    )

    print("\nLoading AdamCodd ViT...")

    processor = AutoImageProcessor.from_pretrained(
        MODEL
    )

    model = AutoModelForImageClassification.from_pretrained(
        MODEL
    )

    model.to("cpu")
    model.eval()

    print("ViT loaded successfully.")
    print("Labels:", model.config.id2label)

    return processor, model


# ==========================================
# VISUAL CLASSIFICATION
# ==========================================

def visual_score(image):

    import torch

    processor, model = vision()

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    with torch.inference_mode():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits.float(),
            dim=-1
        )[0]

    nsfw_index = int(
        model.config.label2id["nsfw"]
    )

    nsfw_score = probabilities[
        nsfw_index
    ].item()

    return nsfw_score


# ==========================================
# LOAD PADDLEOCR
# ==========================================

@lru_cache(maxsize=1)
def ocr():

    from paddleocr import PaddleOCR

    print("\nLoading PaddleOCR...")

    engine = PaddleOCR(
        lang="en",
        device="cpu",
        enable_mkldnn=False,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False
    )

    print("PaddleOCR loaded successfully.")

    return engine


# ==========================================
# EXTRACT TEXT FROM IMAGE
# ==========================================

def read_text(image):

    import numpy as np

    engine = ocr()

    # Convert RGB to BGR for PaddleOCR

    image_array = np.asarray(image)

    bgr = image_array[:, :, ::-1].copy()

    prediction = engine.predict(
        bgr,
        text_rec_score_thresh=0.0
    )

    page = next(iter(prediction))

    lines = page["rec_texts"]

    scores = page["rec_scores"]

    if len(lines) != len(scores):

        raise ValueError(
            "Incomplete OCR result"
        )

    uncertain = any(
        not text.strip()
        or not OCR_THRESHOLD <= float(score) <= 1
        for text, score in zip(lines, scores)
    )

    extracted_text = "\n".join(lines).strip()

    return extracted_text, uncertain


# ==========================================
# IMAGE MODERATION PIPELINE
# ==========================================

def analyze_image(file, moderate, force=False):

    start = time.perf_counter()

    # -------------------------------
    # IMAGE VALIDATION
    # -------------------------------

    with Image.open(
        file.stream,
        formats=["JPEG", "PNG", "WEBP", "GIF"]
    ) as source:

        if source.width * source.height > 12000000:

            raise ValueError(
                "Maximum image resolution is 12 megapixels."
            )

        if getattr(source, "is_animated", False):

            raise ValueError(
                "Animated images are not supported yet."
            )

        image = ImageOps.exif_transpose(
            source
        ).convert("RGB")

    # -------------------------------
    # DEFAULT VALUES
    # -------------------------------

    visual = "review"

    text_action = "review"

    score = None

    extracted = None

    details = None

    notes = []

    with lock:

        # ===========================
        # STAGE 1 - VISUAL ANALYSIS
        # ===========================

        try:

            value = visual_score(image)

            if (
                not math.isfinite(value)
                or not 0 <= value <= 1
            ):

                raise ValueError(
                    "Invalid visual score"
                )

            score = value

            print("\n===== VISUAL ANALYSIS =====")

            print(
                f"NSFW: {score * 100:.2f}%"
            )

            print(
                f"SFW: {(1 - score) * 100:.2f}%"
            )

            if score >= HIGH_THRESHOLD:

                visual = "block"

                notes.append(
                    "High explicit-content score."
                )

            elif score >= LOW_THRESHOLD:

                visual = "review"

                notes.append(
                    "Visual classification requires review."
                )

            else:

                visual = "allow"

                notes.append(
                    "Low explicit-content score."
                )

            print("Visual decision:", visual)

        except Exception:

            logging.exception(
                "Visual screening failed"
            )

            notes.append(
                "Visual screening unavailable."
            )

        # ===========================
        # STAGE 2 - OCR
        # ===========================

        try:

            print("\n===== OCR ANALYSIS =====")

            extracted, uncertain = read_text(image)

            print(
                "Characters detected:",
                len(extracted)
            )

            # -----------------------
            # MODERATE EXTRACTED TEXT
            # -----------------------

            if len(extracted) > 4096:

                notes.append(
                    "Extracted text exceeds moderation limit."
                )

            elif extracted:

                print(
                    "Running text moderation on OCR output..."
                )

                # Reuse existing Toxic-BERT
                # and Qwen3Guard pipeline

                details = moderate(
                    extracted,
                    force
                )

                text_action = details["action"]

                notes.append(
                    f"Embedded text decision: "
                    f"{text_action.upper()}."
                )

            else:

                text_action = "allow"

                notes.append(
                    "No text detected."
                )

            if uncertain:

                notes.append(
                    "Some detected text has "
                    "low recognition confidence."
                )

                if text_action != "block":

                    text_action = "review"

        except Exception:

            logging.exception(
                "OCR or text moderation failed"
            )

            notes.append(
                "Embedded text analysis unavailable."
            )

    # ==========================================
    # STAGE 3 - DECISION FUSION
    # ==========================================

    decisions = [
        visual,
        text_action
    ]

    if "block" in decisions:

        action = "block"

    elif "review" in decisions:

        action = "review"

    else:

        action = "allow"

    # ==========================================
    # FINAL RESULT
    # ==========================================

    elapsed = round(
        time.perf_counter() - start,
        3
    )

    print("\n===== FINAL IMAGE RESULT =====")

    print("Visual:", visual)

    print("OCR Text:", text_action)

    print("Final decision:", action)

    print("Processing time:", elapsed)

    print("==============================\n")

    return {

        "type": "image",

        "action": action,

        "toxicity_result": action.upper(),

        "image_model": "AdamCodd ViT",

        "ocr_model": "PaddleOCR",

        "nsfw": score,

        "sfw": (
            1 - score
            if score is not None
            else None
        ),

        "visual": visual,

        "ocr_text": extracted,

        "text_action": text_action,

        "text_result": details,

        "seconds": elapsed,

        "explanation": " ".join(
            notes + [
                "Checks cover explicit imagery "
                "and detected text only."
            ]
        )
    }