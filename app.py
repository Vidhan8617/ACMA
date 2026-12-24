from flask import Flask, request, jsonify, render_template
import re
import os
import json
import base64
import math
import sys
import time
from image_moderator import analyze_image
from PIL import Image
from functools import lru_cache
from threading import Lock

gate = Lock()
SCREEN = "unitary/toxic-bert"
GUARD = "Qwen/Qwen3Guard-Gen-0.6B"


@lru_cache(maxsize=2)
def load_model(name):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
    gpu = name == GUARD and torch.cuda.is_available() and os.getenv("ACMA_DEVICE") != "cpu"
    cls = AutoModelForCausalLM if name == GUARD else AutoModelForSequenceClassification
    print("Loading", name, "on", "CUDA" if gpu else "CPU", flush=True)
    tok = AutoTokenizer.from_pretrained(name)
    model = cls.from_pretrained(name, dtype=torch.float16 if gpu else torch.float32)
    return tok, model.to("cuda" if gpu else "cpu").eval()

def screen(text):

    import torch

    tok, model = load_model(SCREEN)

    inputs = tok(
        text,
        return_tensors="pt",
        truncation=False
    )

    if inputs.input_ids.shape[1] > model.config.max_position_embeddings:
        return None

    with torch.inference_mode():

        outputs = model(**inputs)

        probabilities = torch.sigmoid(
            outputs.logits.float()
        )[0]

    scores = {}

    for i, probability in enumerate(probabilities):

        label = model.config.id2label[i]

        value = probability.item()

        if not math.isfinite(value):
            raise ValueError("Invalid toxicity score")

        scores[label] = round(value, 6)

    return scores


def parse_guard(answer):
    labels = re.findall(r"(?m)^Safety:[ \t]*(Safe|Unsafe|Controversial)[ \t]*$", answer)
    category = re.search(r"(?m)^Categories:[ \t]*(.+)$", answer)
    if len(labels) != 1:
        raise ValueError("Unexpected Qwen3Guard response")
    return labels[0], category.group(1).strip() if category else "Unspecified"


def judge(text):
    import torch
    tok, model = load_model(GUARD)
    prompt = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False)
    inputs = tok([prompt], return_tensors="pt").to(model.device)
    n = inputs.input_ids.shape[1]
    if n > 4096:
        raise ValueError("Please shorten the comment")
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=96, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    answer = tok.decode(ids[0, n:], skip_special_tokens=True).strip()
    return (*parse_guard(answer), str(model.device))


def moderate(text, force=False):

    start = time.perf_counter()

    result = {
        "risk": None,
        "tier": 1,
        "category": "Unspecified",
        "guard": "Skipped",
        "scores": {},
        "tier1_model": "Toxic-BERT",
        "tier2_model": "Qwen3Guard-0.6B"
    }

    def finish(action, reason):

        return dict(
            result,
            action=action,
            toxicity_result=action.upper(),
            explanation=reason,
            seconds=round(
                time.perf_counter() - start, 3
            )
        )

    with gate:

        try:

            # =================================
            # TIER 1 - TOXIC BERT
            # =================================

            scores = screen(text)

            if scores is None:

                reason = "Input exceeds Toxic-BERT token limit"

            else:

                result["scores"] = scores

                toxic = scores.get("toxic", 0)
                severe = scores.get("severe_toxic", 0)
                obscene = scores.get("obscene", 0)
                threat = scores.get("threat", 0)
                insult = scores.get("insult", 0)
                identity = scores.get("identity_hate", 0)

                highest_category = max(
                    scores,
                    key=scores.get
                )

                risk = scores[highest_category]

                result["risk"] = risk

                result["category"] = (
                    highest_category
                    .replace("_", " ")
                    .title()
                )

                print("\n===== TOXIC-BERT RESULTS =====")

                for category, score in scores.items():

                    print(
                        f"{category}: {score * 100:.2f}%"
                    )

                print("==============================")

                # =================================
                # AUTOMATIC ESCALATION RULES
                # =================================

                if force:

                    reason = "Manual contextual analysis"

                elif any(
                    char in text
                    for char in ['"', '“', '”']
                ):

                    reason = "Quoted content detected"

                elif re.search(r"[^\x00-\x7F]", text):

                    reason = "Non-ASCII content detected"

                elif threat >= 0.10:

                    reason = "Potential threat detected"

                elif identity >= 0.15:

                    reason = "Potential identity hate detected"

                elif severe >= 0.20:

                    reason = "Potential severe toxicity detected"

                elif insult >= 0.30:

                    reason = "Potential insult detected"

                elif obscene >= 0.30:

                    reason = "Potential obscene content detected"

                elif toxic >= 0.15:

                    reason = "Elevated toxicity detected"

                else:

                    result["category"] = "Low toxicity"

                    return finish(
                        "allow",
                        "All toxicity scores are below "
                        "the screening thresholds."
                    )

            # =================================
            # TIER 2 - QWEN3GUARD
            # =================================

            result["tier"] = 2

            result["guard"] = "Analyzing"

            print("\nEscalating to Qwen3Guard...")

            label, category, device = judge(text)

            result["guard"] = f"{label} ({device})"

            result["guard_category"] = category

            print("Qwen3Guard verdict:", label)
            print("Category:", category)

            # =================================
            # DECISION FUSION
            # =================================

            if label == "Unsafe":

                result["category"] = category

                return finish(
                    "block",
                    f"{reason}. Qwen3Guard identified "
                    "a safety policy violation."
                )

            if label == "Controversial":

                if category and category != "None":

                    result["category"] = category

                return finish(
                    "review",
                    f"{reason}. Qwen3Guard classified "
                    "the content as controversial."
                )

            if label == "Safe":

                # Prevent a strong Tier 1 warning
                # from being silently overridden.

                if scores is not None:

                    if (
                        toxic >= 0.85
                        or insult >= 0.80
                        or threat >= 0.50
                        or severe >= 0.50
                        or identity >= 0.50
                        or obscene >= 0.80
                    ):

                        return finish(
                            "review",
                            "Toxic-BERT detected high-risk "
                            "content, but Qwen3Guard classified "
                            "it as safe. Manual review required."
                        )

                result["category"] = "Safe"

                return finish(
                    "allow",
                    f"{reason}. Qwen3Guard classified "
                    "the content as safe."
                )

            return finish(
                "review",
                "Unrecognized contextual classification."
            )

        except Exception as error:

            if result["tier"] == 2:
                result["guard"] = "Unavailable"

            app.logger.exception(
                "Text moderation failed"
            )

            return finish(
                "review",
                f"Tier {result['tier']} failed "
                f"({type(error).__name__}). "
                "Manual review required."
            )


from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__, template_folder="template")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024



@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict.html")
def predict():
    return render_template("predict.html")

@app.route("/aboutus.html")
def aboutus():
    return render_template("aboutus.html")


@app.route("/detect_toxicity", methods=["POST"])
def detect_toxicity():

    data = (
        request.get_json(silent=True)
        if request.is_json
        else request.form
    )

    if (
        not isinstance(data, dict)
        or not isinstance(data.get("text", ""), str)
    ):

        return jsonify({
            "error": "Expected a text string."
        }), 400

    text = data.get("text", "").strip()

    file = request.files.get("file")

    force = str(
        data.get("force_guard", "")
    ).lower() in ("1", "true")

    # =====================================
    # IMAGE MODERATION
    # =====================================

    if file and file.filename:

        try:

            image_result = analyze_image(
                file,
                moderate,
                force
            )

            return jsonify(image_result)

        except (
            OSError,
            ValueError,
            Image.DecompressionBombError
        ):

            return jsonify({
                "error": (
                    "Please upload a valid still image "
                    "up to 12 megapixels."
                )
            }), 400

        except Exception:

            app.logger.exception(
                "Image moderation failed"
            )

            return jsonify({

                "type": "image",

                "action": "review",

                "toxicity_result": "REVIEW",

                "explanation": (
                    "Image analysis failed. "
                    "Manual review required."
                )

            }), 500

    # =====================================
    # TEXT MODERATION
    # =====================================

    if not text:

        return jsonify({

            "error": "Enter text or upload an image."

        }), 400

    if len(text) > 4096:

        return jsonify({

            "error": "Maximum 4096 characters allowed."

        }), 400

    return jsonify(

        type="text",

        text=text,

        **moderate(text, force)

    )

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "File is too large. Maximum size is 10 MB."
    }), 413


def demo():
    print("ACMA | Type a comment, /compare to toggle both tiers, or /exit.")
    compare = False
    while True:
        try:
            text = input("ACMA> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/exit":
            break
        if text == "/compare":
            compare = not compare
            print("Always run both tiers" if compare else "Automatic routing")
            continue
        if not 1 <= len(text) <= 4096:
            print("Enter 1 to 4096 characters.")
            continue
        result = moderate(text, compare)
        risk = result["risk"]
        print("DistilBERT:", "No score" if risk is None else f"{risk:.2%} toxicity")
        print("Qwen3Guard:", result["guard"])
        print("Final:", result["toxicity_result"], "|", result["category"])
        print(result["explanation"], "Time:", result["seconds"], "seconds")


if __name__ == "__main__":
    if "--check" in sys.argv:
        sample = "Thank you for your help."
        print("\n===== TOXIC-BERT SCORES =====")
        scores = screen(sample)

        if scores is not None:
            for category, score in scores.items():
                print(
                    f"{category}: {score * 100:.2f}%"
                )
        print("=============================\n")
        print("Qwen3Guard verdict, category and device:", judge(sample))
    elif "--demo" in sys.argv:
        demo()  
    else:
        app.run(host="127.0.0.1", debug=False)
