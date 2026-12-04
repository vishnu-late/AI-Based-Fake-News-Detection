"""
ocr_check.py
------------
Tests the image-upload (OCR) path of the project.

1. Takes the 20 held-out test articles in results/test_samples.csv
   (10 REAL + 10 FAKE, real ISOT articles that were NOT used for training).
2. Renders each one as a newspaper-style clipping image and makes it look like a
   phone photo (slight rotation, blur, noise, uneven lighting, JPEG compression).
   Every image carries a light-coloured label "DEMO IMAGE - text from ISOT test set"
   (readable for people, removed by the black-and-white step before OCR).
3. Runs OCR (ocr.py) on each image.
4. Sends the OCR text through the SAME preprocess -> TF-IDF -> model pipeline and
   compares the prediction with the prediction for the original typed text.

Output:
  sample_images/*.jpg          demo images you can upload in the web app
  results/ocr_check.csv        per-image results
  results/ocr_check_summary.json

Run:  python ocr_check.py
"""

import difflib
import json
import random
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ocr import OCRError, check_ocr_available, extract_text, load_image
from preprocess import ensure_nltk_resources, preprocess_text

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "sample_images"
RESULTS_DIR = BASE_DIR / "results"
MODEL_DIR = BASE_DIR / "models"
random.seed(42)
np.random.seed(42)


def find_font(bold=False):
    names = (["LiberationSerif-Bold.ttf", "DejaVuSerif-Bold.ttf", "timesbd.ttf", "Georgia Bold.ttf"] if bold else
             ["LiberationSerif-Regular.ttf", "DejaVuSerif.ttf", "times.ttf", "Georgia.ttf"])
    folders = ["/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/dejavu",
               "C:/Windows/Fonts", "/Library/Fonts", "/System/Library/Fonts/Supplemental"]
    for folder in folders:
        for n in names:
            p = Path(folder) / n
            if p.exists():
                return str(p)
    return None


def wrap_pixels(text, font, max_width):
    """Wrap text so that no line is wider than max_width pixels."""
    lines, current = [], ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if font.getlength(trial) <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def render_clipping(title, text, max_chars=1800):
    """Draw headline + two-column body text on a paper-coloured background."""
    W, margin, gutter = 1400, 60, 50
    col_w = (W - 2 * margin - gutter) // 2
    f_title_path, f_body_path = find_font(True), find_font(False)
    f_title = ImageFont.truetype(f_title_path, 44) if f_title_path else ImageFont.load_default()
    f_body = ImageFont.truetype(f_body_path, 25) if f_body_path else ImageFont.load_default()
    f_note = ImageFont.truetype(f_body_path, 20) if f_body_path else ImageFont.load_default()

    body = re.sub(r"\s+", " ", str(text)).strip()
    if len(body) > max_chars:
        body = body[:max_chars].rsplit(" ", 1)[0] + " ..."
    title_lines = wrap_pixels(str(title).strip(), f_title, W - 2 * margin)
    body_lines = wrap_pixels(body, f_body, col_w)
    half = (len(body_lines) + 1) // 2
    cols = [body_lines[:half], body_lines[half:]]
    line_h, title_h = 34, 54
    H = margin + len(title_lines) * title_h + 40 + half * line_h + 110
    img = Image.new("RGB", (W, H), (244, 239, 228))
    d = ImageDraw.Draw(img)
    y = margin
    for line in title_lines:
        d.text((margin, y), line, font=f_title, fill=(20, 20, 20))
        y += title_h
    y += 12
    d.line([(margin, y), (W - margin, y)], fill=(60, 60, 60), width=2)
    y += 26
    for c, lines in enumerate(cols):
        x = margin + c * (col_w + gutter)
        yy = y
        for line in lines:
            d.text((x, yy), line, font=f_body, fill=(30, 30, 30))
            yy += line_h
    d.text((margin, H - 55), "DEMO IMAGE - text from ISOT test set, rendered for OCR testing (not a real newspaper)",
           font=f_note, fill=(232, 200, 200))  # light colour: readable for people, removed by OCR thresholding
    return img


def make_photo_like(img):
    """Simulate a phone photo: rotation, uneven lighting, blur, noise, JPEG."""
    img = img.rotate(random.uniform(-2.0, 2.0), resample=Image.BICUBIC, expand=True, fillcolor=(205, 200, 190))
    arr = np.asarray(img).astype(np.float32)
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    light = 0.80 + 0.25 * (xx / w) * (1 - 0.5 * yy / h)          # brighter on one side
    arr = arr * light[..., None]
    arr += np.random.normal(0, 9, arr.shape)                       # sensor noise
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(radius=0.8))
    img = img.resize((int(img.width * 0.8), int(img.height * 0.8)), Image.LANCZOS)
    return img


def word_accuracy(reference, ocr_text):
    """Share of reference words matched in order by the OCR text (difflib)."""
    ref = re.findall(r"[a-z]+", reference.lower())
    hyp = re.findall(r"[a-z]+", ocr_text.lower())
    if not ref:
        return 0.0
    sm = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks()) / len(ref)


def main():
    ok, info = check_ocr_available()
    if not ok:
        print("OCR not available:", info)
        sys.exit(1)
    ensure_nltk_resources(verbose=False)
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
    model = joblib.load(MODEL_DIR / "best_model.joblib")
    samples = pd.read_csv(RESULTS_DIR / "test_samples.csv")
    OUT_DIR.mkdir(exist_ok=True)

    rows = []
    for i, r in samples.iterrows():
        body = re.sub(r"\s+", " ", str(r["text"])).strip()
        clip_body = body if len(body) <= 1800 else body[:1800].rsplit(" ", 1)[0]
        reference = f"{r['title']} {clip_body}"
        name = f"demo_{i + 1:02d}_{r['true_label'].lower()}.jpg"
        photo = make_photo_like(render_clipping(r["title"], r["text"]))
        path = OUT_DIR / name
        photo.save(path, quality=85)

        try:
            res = extract_text(load_image(path.read_bytes(), path.name))
        except OCRError as exc:
            print(f"{name}: OCR failed - {exc}")
            continue
        ocr_text = res["text"].replace("DEMO IMAGE - text from ISOT test set, rendered for OCR testing "
                                       "(not a real newspaper)", "")
        pred_ref = int(model.predict(vectorizer.transform([preprocess_text(reference)]))[0])
        pred_ocr = int(model.predict(vectorizer.transform([preprocess_text(ocr_text)]))[0])
        rows.append({
            "image": name, "dataset_label": r["true_label"],
            "prediction_typed_text": "FAKE" if pred_ref else "REAL",
            "prediction_ocr_text": "FAKE" if pred_ocr else "REAL",
            "same_prediction": pred_ref == pred_ocr,
            "ocr_word_accuracy": round(word_accuracy(reference, ocr_text), 4),
            "tesseract_mean_confidence": res["mean_confidence"],
        })
        print(f"{name}: word accuracy {rows[-1]['ocr_word_accuracy']:.1%}, "
              f"typed -> {rows[-1]['prediction_typed_text']}, OCR -> {rows[-1]['prediction_ocr_text']}")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "ocr_check.csv", index=False)
    summary = {
        "images_tested": int(len(df)),
        "mean_ocr_word_accuracy": round(float(df["ocr_word_accuracy"].mean()), 4),
        "min_ocr_word_accuracy": round(float(df["ocr_word_accuracy"].min()), 4),
        "same_prediction_as_typed_text": int(df["same_prediction"].sum()),
        "ocr_predictions_matching_dataset_label": int((df["prediction_ocr_text"] == df["dataset_label"]).sum()),
        "note": ("Synthetic photo-like images rendered from 20 ISOT test articles (first ~1800 characters). "
                 "Real newspaper photos can be harder to read."),
    }
    (RESULTS_DIR / "ocr_check_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
