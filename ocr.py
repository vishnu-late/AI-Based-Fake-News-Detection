"""
ocr.py
------
Optical Character Recognition (OCR) for newspaper clippings / news article images.

This module ONLY turns an image into text. The extracted text is then sent to the
SAME preprocess_text() -> TF-IDF vectorizer -> trained classifier used for typed text
(see app.py). No separate model is trained for images.

Important: OCR cannot tell whether an image is genuine, edited or which publisher it
came from. It only reads the characters that are visible in the picture.

Engine: Tesseract OCR (via the pytesseract wrapper). Tesseract must be installed
separately - see README.md, Section 11.

Image pre-processing steps (to help Tesseract read the text):
  1. Fix the orientation stored in the photo's EXIF data
  2. Convert to grayscale
  3. Resize (upscale small images so letters are big enough)
  4. Noise reduction (median filter)
  5. Contrast stretching
  6. Skew correction (straighten slightly tilted photos so columns are read correctly)
  7. Optional binarization (Otsu threshold: black text on white background)
  8. Column detection: find empty vertical gaps between newspaper columns and read the
     headline and each column separately, in reading order
"""

import os
import re
import shutil
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SUPPORTED_FORMATS = {"JPEG", "PNG"}
MAX_FILE_MB = 10
MAX_PIXELS = 40_000_000          # refuse absurdly large images (protects memory)
TARGET_MIN_WIDTH = 1800          # upscale images narrower than this
MAX_WIDTH = 3500                 # downscale very large photos to keep OCR fast

# Page segmentation modes offered in the app (Tesseract --psm values)
PSM_OPTIONS = {
    "Automatic page layout (recommended)": 3,
    "Single column of text": 4,
    "Single block of text": 6,
}


class OCRError(Exception):
    """Raised with a user-friendly message when OCR cannot be done."""


# ----------------------------------------------------------------------------
# Tesseract set-up
# ----------------------------------------------------------------------------
def _configure_tesseract():
    """Find the tesseract program. Order: TESSERACT_CMD env variable, PATH,
    then the default Windows install folders."""
    import pytesseract
    cmd = os.environ.get("TESSERACT_CMD")
    if cmd and Path(cmd).exists():
        pytesseract.pytesseract.tesseract_cmd = cmd
        return pytesseract
    if shutil.which("tesseract"):
        return pytesseract
    for candidate in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                      r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
        if Path(candidate).exists():
            pytesseract.pytesseract.tesseract_cmd = candidate
            return pytesseract
    return pytesseract


def check_ocr_available():
    """Return (True, version) if OCR works, else (False, help message)."""
    try:
        pytesseract = _configure_tesseract()
    except ImportError:
        return False, ("The Python package 'pytesseract' is not installed. "
                       "Run:  pip install -r requirements.txt")
    try:
        version = str(pytesseract.get_tesseract_version())
    except Exception:
        return False, ("The Tesseract OCR program was not found. Install it (README.md, Section 11) "
                       "and, on Windows, make sure it is in PATH or set the TESSERACT_CMD variable "
                       r"to e.g. C:\Program Files\Tesseract-OCR\tesseract.exe")
    try:
        if "eng" not in pytesseract.get_languages(config=""):
            return False, "Tesseract is installed but the English language data (eng) is missing."
    except Exception:
        pass  # older Tesseract versions cannot list languages; continue
    return True, version


# ----------------------------------------------------------------------------
# Loading and validating the uploaded file
# ----------------------------------------------------------------------------
def load_image(file_bytes, filename):
    """Validate the upload and return a PIL image. Raises OCRError on problems."""
    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise OCRError(f"Unsupported file type '{ext or 'unknown'}'. Please upload a JPG, JPEG or PNG image.")
    if len(file_bytes) == 0:
        raise OCRError("The uploaded file is empty.")
    if len(file_bytes) > MAX_FILE_MB * 1024 * 1024:
        raise OCRError(f"The image is larger than {MAX_FILE_MB} MB. Please upload a smaller image.")
    try:
        with Image.open(BytesIO(file_bytes)) as probe:
            probe.verify()                       # detects truncated / corrupt files
        img = Image.open(BytesIO(file_bytes))
        img.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise OCRError("The file could not be read as an image. It may be corrupted or not a real JPG/PNG.")
    if img.format not in SUPPORTED_FORMATS:
        raise OCRError(f"The file content is {img.format}, not JPG or PNG. Please upload a JPG, JPEG or PNG image.")
    if img.width * img.height > MAX_PIXELS:
        raise OCRError("The image resolution is too large. Please crop or resize it and try again.")
    if min(img.size) < 50:
        raise OCRError("The image is too small to contain readable text.")
    return img


# ----------------------------------------------------------------------------
# Image pre-processing
# ----------------------------------------------------------------------------
def _otsu_threshold(gray_array):
    """Otsu's method: pick the grey level that best separates text from background."""
    hist = np.bincount(gray_array.ravel(), minlength=256).astype(float)
    total = gray_array.size
    sum_all = np.dot(np.arange(256), hist)
    w_b, sum_b, best, threshold = 0.0, 0.0, -1.0, 127
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b, m_f = sum_b / w_b, (sum_all - sum_b) / w_f
        between = w_b * w_f * (m_b - m_f) ** 2
        if between > best:
            best, threshold = between, t
    return threshold


def estimate_skew(gray, max_angle=5.0, step=0.25):
    """Estimate the text tilt in degrees with a projection profile:
    when the image is rotated so that text lines are horizontal, the row sums of
    dark pixels change most sharply between text lines and gaps."""
    small = gray.copy()
    small.thumbnail((900, 900))
    arr = np.asarray(small)
    dark = Image.fromarray(np.where(arr < _otsu_threshold(arr), 255, 0).astype(np.uint8))
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + step / 2, step):
        rotated = np.asarray(dark.rotate(angle, resample=Image.NEAREST, expand=False, fillcolor=0))
        profile = rotated.sum(axis=1).astype(float)
        score = float(np.sum(np.diff(profile) ** 2))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def preprocess_image(img, binarize=True, deskew=True):
    """Return a cleaned grayscale (or black-and-white) image ready for OCR."""
    img = ImageOps.exif_transpose(img)                   # 1. correct phone-photo rotation
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)    # transparent PNG -> white background
    gray = img.convert("L")                              # 2. grayscale
    w, h = gray.size
    if w < TARGET_MIN_WIDTH:                             # 3. resize
        scale = TARGET_MIN_WIDTH / w
        gray = gray.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    elif w > MAX_WIDTH:
        scale = MAX_WIDTH / w
        gray = gray.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    gray = gray.filter(ImageFilter.MedianFilter(size=3))  # 4. noise reduction
    gray = ImageOps.autocontrast(gray, cutoff=1)          # 5. contrast stretching
    if deskew:                                            # 6. skew correction
        angle = estimate_skew(gray)
        if abs(angle) >= 0.25:
            gray = gray.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=255)
    if binarize:                                          # 7. binarization
        arr = np.asarray(gray)
        t = _otsu_threshold(arr)
        gray = Image.fromarray(np.where(arr > t, 255, 0).astype(np.uint8))
    return gray


# ----------------------------------------------------------------------------
# Column detection (newspapers are usually printed in several columns)
# ----------------------------------------------------------------------------
def _longest_true_run(col_bool):
    """For each column of a boolean matrix: (length, start) of the longest vertical run of True."""
    h, w = col_bool.shape
    best_len = np.zeros(w, dtype=int)
    best_start = np.zeros(w, dtype=int)
    cur = np.zeros(w, dtype=int)
    for y in range(h):
        row = col_bool[y]
        cur = np.where(row, cur + 1, 0)
        better = cur > best_len
        best_len = np.where(better, cur, best_len)
        best_start = np.where(better, y - cur + 1, best_start)
    return best_len, best_start


def find_column_gutter(binary, min_gap_frac=0.012, min_run_frac=0.30):
    """Look for an empty vertical strip (the gap between two text columns).

    binary: 2-D uint8 array, text = 0 (black), background = 255.
    Returns (x, y_top, y_bottom) of the gutter, or None if no clear gutter exists.
    """
    dark = binary < 128
    h, w = dark.shape
    rows = np.where(dark.any(axis=1))[0]
    cols = np.where(dark.any(axis=0))[0]
    if len(rows) < 10 or len(cols) < 10:
        return None
    y_a, y_b, x_a, x_b = rows[0], rows[-1], cols[0], cols[-1]
    content = dark[y_a:y_b + 1, x_a:x_b + 1]
    ch, cw = content.shape
    k = max(3, int(cw * min_gap_frac))
    # a pixel column is "free" at row y if there is no text within k pixels around it
    csum = np.cumsum(np.pad(content.astype(np.int32), ((0, 0), (1, 0))), axis=1)
    window = np.zeros_like(content, dtype=np.int32)
    half = k // 2
    lo = np.clip(np.arange(cw) - half, 0, cw)
    hi = np.clip(np.arange(cw) + half + 1, 0, cw)
    window = csum[:, hi] - csum[:, lo]
    free = window == 0
    run_len, run_start = _longest_true_run(free)
    search = np.zeros(cw, dtype=bool)
    search[int(cw * 0.15):int(cw * 0.85)] = True
    run_len = np.where(search, run_len, 0)
    x = int(np.argmax(run_len))
    if run_len[x] < ch * min_run_frac:
        return None
    y0, y1 = int(run_start[x]), int(run_start[x] + run_len[x])
    # move the cut lines onto blank rows so that no text line is cut in half
    # (a row counts as blank if it has only a few dark specks; search at most ~1 text line)
    blank = content.sum(axis=1) <= max(2, int(0.003 * cw))
    max_shift = max(5, int(ch * 0.04))
    for i in range(max_shift):
        if y0 + i < y1 and blank[y0 + i]:
            y0 += i
            break
    for i in range(max_shift):
        if y1 - 1 - i > y0 and blank[y1 - 1 - i]:
            y1 -= i
            break
    if y1 - y0 < ch * min_run_frac:
        return None
    # both sides of the gutter must really contain text in that band
    band = content[y0:y1]
    left_rows = band[:, :max(1, x - half)].any(axis=1).mean()
    right_rows = band[:, x + half + 1:].any(axis=1).mean() if x + half + 1 < cw else 0
    if left_rows < 0.3 or right_rows < 0.1:
        return None
    # each side must be a real text column (not a thin border or shadow strip)
    left_cols = band[:, :max(1, x - half)].any(axis=0).sum()
    right_cols = band[:, x + half + 1:].any(axis=0).sum()
    if left_cols < 0.2 * cw or right_cols < 0.2 * cw:
        return None
    return x_a + x, y_a + y0, y_a + y1


def split_into_regions(img, depth=2):
    """Split a pre-processed (black-and-white) page into reading-order regions:
    full-width part above the columns (e.g. headline), each column, full-width part below.
    A column is split again (3-column pages) only if a long, clear gap is found."""
    arr = np.asarray(img.convert("L"))
    found = None
    if depth > 0:
        found = find_column_gutter(arr, min_run_frac=0.30 if depth == 2 else 0.60)
    if found is None:
        return [img]
    x, y0, y1 = found
    w, h = img.size
    regions = []
    if y0 > 5:
        regions.append(img.crop((0, 0, w, y0)))
    regions += split_into_regions(img.crop((0, y0, x, y1)), depth - 1)
    regions += split_into_regions(img.crop((x, y0, w, y1)), depth - 1)
    if y1 < h - 5:
        regions.append(img.crop((0, y1, w, h)))
    return regions


# ----------------------------------------------------------------------------
# OCR
# ----------------------------------------------------------------------------
_COMMON = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "at", "by", "from", "is",
           "are", "was", "were", "be", "been", "has", "have", "had", "that", "this", "it", "its", "he", "she",
           "they", "we", "his", "her", "their", "not", "as", "but", "said", "will", "would", "who", "which"}


def looks_like_noise(paragraph):
    """True for OCR junk read from pictures, adverts, folds or shadows
    (e.g. 'eh PO eee a -_ a Di Sant fed OP ots'). Real English text contains many
    common words and mostly proper words; junk does not. Short lines (headlines) are kept."""
    tokens = paragraph.split()
    if len(tokens) < 6:
        return False
    words = [re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", t) for t in tokens]
    proper = sum(1 for w in words if re.fullmatch(r"[A-Z][a-z]{2,}|[a-z]{3,}|[A-Z]{3,}", w))
    common = sum(1 for w in words if w.lower() in _COMMON)
    return proper / len(tokens) < 0.5 and common / len(tokens) < 0.12


def clean_ocr_text(text):
    """Tidy raw OCR output: re-join words split by a hyphen at a line end,
    merge broken lines into paragraphs, remove stray symbols and drop
    paragraphs that are clearly OCR noise (the user can still edit the text)."""
    text = text.replace("\r", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # gov-\nernment -> government
    paragraphs = [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    paragraphs = [re.sub(r"[ \t]{2,}", " ", p) for p in paragraphs if len(p) > 1]
    # drop stray symbols that OCR reads from page edges / shadows (e.g. "| : i ; ' j")
    paragraphs = [re.sub(r"^(?:[|:;,.'`\"!_~\-]|[ij](?=\s))+\s+", "", p).strip() for p in paragraphs]
    paragraphs = [re.sub(r"\s(?:[|:;`~_]|[ij]|[,.](?=\s))\s(?=[A-Za-z])", " ", p) for p in paragraphs]
    paragraphs = [p for p in paragraphs if re.search(r"[A-Za-z]{2,}", p) and not looks_like_noise(p)]
    return "\n\n".join(paragraphs).strip()


def extract_text(img, binarize=True, psm=3, deskew=True, detect_columns=True):
    """Run OCR on a PIL image.

    Returns a dict with:
      text            - cleaned extracted text
      word_count      - number of recognised words
      mean_confidence - Tesseract's average word confidence (0-100), or None
      processed_image - the pre-processed image (to show the user)
      regions         - number of text regions read separately (columns detected)
    Raises OCRError with a friendly message on failure.
    """
    ok, msg = check_ocr_available()
    if not ok:
        raise OCRError(msg)
    pytesseract = _configure_tesseract()
    processed = preprocess_image(img, binarize=binarize, deskew=deskew)
    regions = [processed]
    if detect_columns:
        bw = processed if binarize else preprocess_image(img, binarize=True, deskew=deskew)
        boxes = split_into_regions(bw)
        if len(boxes) > 1:
            regions = boxes          # read headline and each column separately, in order
    region_psm = 6 if len(regions) > 1 else int(psm)
    config = f"--oem 1 --psm {region_psm}"
    raw_parts, data = [], {"conf": [], "text": []}
    try:
        for region in regions:
            if region.width < 20 or region.height < 12:
                continue
            raw_parts.append(pytesseract.image_to_string(region, lang="eng", config=config, timeout=120))
            d = pytesseract.image_to_data(region, lang="eng", config=config, timeout=120,
                                          output_type=pytesseract.Output.DICT)
            data["conf"] += list(d.get("conf", []))
            data["text"] += list(d.get("text", []))
    except RuntimeError:
        raise OCRError("OCR took too long (more than 2 minutes). Try cropping the image to the article only.")
    except Exception as exc:
        raise OCRError(f"OCR failed: {exc}")
    raw = "\n\n".join(raw_parts)
    confs = [float(c) for c, w in zip(data.get("conf", []), data.get("text", []))
             if str(w).strip() and float(c) >= 0]
    text = clean_ocr_text(raw)
    return {
        "text": text,
        "word_count": len(re.findall(r"[A-Za-z]{2,}", text)),
        "mean_confidence": round(sum(confs) / len(confs), 1) if confs else None,
        "processed_image": processed,
        "regions": len(regions),
    }


if __name__ == "__main__":
    import sys
    ok, info = check_ocr_available()
    print("Tesseract available:", ok, "|", info)
    if ok and len(sys.argv) > 1:
        path = sys.argv[1]
        image = load_image(Path(path).read_bytes(), path)
        result = extract_text(image)
        print(f"Words: {result['word_count']}  Mean confidence: {result['mean_confidence']}")
        print(result["text"][:1500])
