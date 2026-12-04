"""
app.py
------
Streamlit web application: "AI-Based Fake News Detection System".

Two input methods share ONE pipeline (preprocess_text -> TF-IDF -> selected model):
  1. Enter News Text           - typed or pasted text
  2. Upload Newspaper Image    - JPG/JPEG/PNG -> OCR (ocr.py) -> user checks/edits text

Run:  streamlit run app.py
(Train the model first with:  python train_model.py)
"""

import html
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from ocr import MAX_FILE_MB, PSM_OPTIONS, OCRError, check_ocr_available, extract_text, load_image
from preprocess import ensure_nltk_resources, preprocess_text

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
DISCLAIMER = ("This system provides an ML-based prediction and does not replace "
              "professional fact-checking.")
MIN_WORDS = 5           # minimum meaningful words after pre-processing
UNCERTAIN_MARGIN = 0.5  # |SVM score| below this is treated as "close to the boundary"
OCR_NOTE = ("OCR only extracts the text printed in the image. It does not check whether the newspaper "
            "image is genuine or edited, and it does not verify the publisher. The prediction is made "
            "from the text alone, using the same model as typed text.")
PROJECT = {
    "title": "Constructing a User-Centered Fake News Detection Model by Using Classification Algorithms",
    "student": "Gayatri Pandharinath Ardad",
    "roll": "3169",
    "guide": "Prof. Shital Bhinge",
    "hod": "Prof. Bhaven Doshi",
    "dept": "Department of Computer Engineering",
    "college": "JSPM's Narhe Technical Campus, Narhe, Pune",
    "year": "2026–2027",
}

st.set_page_config(page_title="AI-Based Fake News Detection System", page_icon="\U0001F4F0",
                   layout="wide", initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------
# Styling (white background, teal accent - same colours as the seminar slides)
# ----------------------------------------------------------------------------
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1250px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.hero {background: linear-gradient(135deg, #EAF4F8 0%, #F7FBFC 100%); border: 1px solid #CFE3EA;
       border-radius: 16px; padding: 1.3rem 1.6rem 1.1rem 1.6rem; margin-bottom: 0.9rem;}
.hero h1 {font-size: 2.05rem; margin: 0; padding: 0; color: #043F50; font-weight: 800;}
.hero .sub {color: #3D5560; font-size: 0.98rem; margin-top: 0.25rem;}
.badges {margin-top: 0.75rem; display: flex; flex-wrap: wrap; gap: 0.45rem;}
.badge {background: #FFFFFF; border: 1px solid #BFD9E2; color: #04617B; border-radius: 999px;
        padding: 0.18rem 0.75rem; font-size: 0.83rem; font-weight: 600;}
.pipeline {display: flex; flex-wrap: wrap; align-items: center; gap: 0.35rem; margin: 0.2rem 0 0.9rem 0;}
.pstep {background: #F2F7F9; border: 1px solid #D5E5EB; border-radius: 8px; padding: 0.25rem 0.65rem;
        font-size: 0.85rem; color: #24434E;}
.parrow {color: #7FA9B6; font-weight: 700;}
.stepper {display: flex; gap: 0.5rem; margin: 0.3rem 0 0.9rem 0; flex-wrap: wrap;}
.st-step {flex: 1; min-width: 120px; text-align: center; border-radius: 10px; padding: 0.45rem 0.4rem;
          font-size: 0.86rem; border: 1px solid #DDE7EB; color: #7B8C93; background: #FAFCFD;}
.st-step b {display: block; font-size: 1.05rem;}
.st-step.done {background: #E3F2E1; border-color: #9CCB98; color: #2C5E2A;}
.st-step.active {background: #04617B; border-color: #04617B; color: #FFFFFF;}
.result {border-radius: 14px; padding: 1.1rem 1.4rem; margin: 0.4rem 0 0.8rem 0; display: flex;
         gap: 1rem; align-items: center;}
.result.fake {background: #FBE3E1; border: 2px solid #B0413E;}
.result.real {background: #E3F2E1; border: 2px solid #3C7D3A;}
.result .icon {font-size: 2.6rem; line-height: 1;}
.result .label {font-size: 1.85rem; font-weight: 800; margin: 0;}
.result.fake .label {color: #8A1F1A;} .result.real .label {color: #22551F;}
.result .why {font-size: 0.95rem; color: #333; margin-top: 0.2rem;}
.gauge-wrap {margin: 0.3rem 0 0.2rem 0;}
.gauge {position: relative; height: 14px; border-radius: 7px;
        background: linear-gradient(90deg, #3C7D3A 0%, #A9D3A6 40%, #EEEEEE 50%, #F2B3AE 60%, #B0413E 100%);}
.gauge .marker {position: absolute; top: -5px; width: 4px; height: 24px; background: #111; border-radius: 2px;}
.gauge-labels {display: flex; justify-content: space-between; font-size: 0.8rem; color: #555; margin-top: 0.25rem;}
.chip {display: inline-block; border-radius: 999px; padding: 0.15rem 0.6rem; margin: 0.15rem 0.2rem 0.15rem 0;
       font-size: 0.86rem; border: 1px solid rgba(0,0,0,0.08);}
.note {background: #FFF6E0; border: 1px solid #F1D48A; border-radius: 10px; padding: 0.65rem 0.9rem;
       font-size: 0.9rem; color: #4A3B10; margin: 0.4rem 0;}
.note.blue {background: #EEF6FA; border-color: #BFD9E2; color: #1F3F4A;}
.footer {text-align: center; color: #7A8A90; font-size: 0.82rem; margin-top: 1.6rem;}
section[data-testid="stSidebar"] {background: #F6FAFB;}
.side-title {font-weight: 700; color: #043F50; font-size: 1rem; margin-bottom: 0.2rem;}
.side-small {font-size: 0.85rem; color: #3D5560; line-height: 1.45;}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Loading the saved model (cached so it loads only once)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the trained model ...")
def load_artifacts():
    ensure_nltk_resources(verbose=False)
    vec_path = MODEL_DIR / "tfidf_vectorizer.joblib"
    model_path = MODEL_DIR / "best_model.joblib"
    info_path = MODEL_DIR / "model_info.json"
    if not (vec_path.exists() and model_path.exists() and info_path.exists()):
        return None, None, None
    vectorizer = joblib.load(vec_path)
    model = joblib.load(model_path)
    info = json.loads(info_path.read_text())
    return vectorizer, model, info


@st.cache_resource
def ocr_status():
    return check_ocr_available()


@st.cache_data
def load_csv(name):
    path = RESULTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


def word_contributions(vectorizer, model, X, top_n=10):
    """How much each word in THIS text pushed the score towards FAKE or REAL.

    Works for linear models (Logistic Regression, Linear SVM: weight x TF-IDF value)
    and for Multinomial Naive Bayes (log-probability difference x TF-IDF value).
    Returns None for tree-based models.
    """
    if hasattr(model, "coef_"):
        weights = np.asarray(model.coef_).ravel()
    elif hasattr(model, "feature_log_prob_"):
        weights = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    else:
        return None
    row = X.tocsr()
    idx, vals = row.indices, row.data
    if len(idx) == 0:
        return None
    contrib = vals * weights[idx]
    terms = vectorizer.get_feature_names_out()[idx]
    df = pd.DataFrame({"term (stemmed)": terms, "contribution": contrib})
    fake = df[df.contribution > 0].nlargest(top_n, "contribution")
    real = df[df.contribution < 0].nsmallest(top_n, "contribution")
    return fake, real


def predict(text, vectorizer, model):
    clean = preprocess_text(text)
    n_words = len(clean.split())
    if n_words < MIN_WORDS:
        return {"error": f"Please enter a longer headline or article. After pre-processing only "
                         f"{n_words} meaningful word(s) remained; at least {MIN_WORDS} are needed."}
    X = vectorizer.transform([clean])
    if X.nnz == 0:
        return {"error": "None of the words in this text appear in the model's vocabulary, so the "
                         "model cannot make a meaningful prediction."}
    label = int(model.predict(X)[0])
    out = {"label": label, "clean": clean, "known_terms": int(X.nnz), "X": X}
    if hasattr(model, "predict_proba"):
        out["proba_fake"] = float(model.predict_proba(X)[0][1])
    elif hasattr(model, "decision_function"):
        out["score"] = float(model.decision_function(X)[0])
    return out


# ----------------------------------------------------------------------------
# Small HTML helpers
# ----------------------------------------------------------------------------
def chips(df, color_rgb):
    if df is None or df.empty:
        return '<span style="color:#888;font-size:0.85rem">none</span>'
    mx = df["contribution"].abs().max() or 1
    out = []
    for term, c in zip(df["term (stemmed)"], df["contribution"]):
        a = 0.15 + 0.55 * abs(c) / mx
        out.append(f'<span class="chip" style="background: rgba({color_rgb},{a:.2f})" '
                   f'title="contribution {c:+.4f}">{html.escape(str(term))}</span>')
    return "".join(out)


def gauge(position_pct, left_label, right_label):
    pos = min(max(position_pct, 1), 99)
    return (f'<div class="gauge-wrap"><div class="gauge"><div class="marker" style="left: calc({pos:.1f}% - 2px)">'
            f'</div></div><div class="gauge-labels"><span>{left_label}</span><span>{right_label}</span></div></div>')


def stepper(active):
    names = ["Upload image", "Extract text", "Review & edit", "Predict"]
    parts = []
    for i, n in enumerate(names, 1):
        cls = "done" if i < active else ("active" if i == active else "")
        mark = "✓" if i < active else str(i)
        parts.append(f'<div class="st-step {cls}"><b>{mark}</b>{n}</div>')
    return f'<div class="stepper">{"".join(parts)}</div>'


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
vectorizer, model, info = load_artifacts()
if model is None:
    st.title("AI-Based Fake News Detection System")
    st.error("The trained model was not found in the 'models' folder.")
    st.markdown("1. Place **Fake.csv** and **True.csv** (ISOT dataset) in the `data` folder.\n"
                "2. Run `python train_model.py` in the terminal.\n"
                "3. Refresh this page.")
    st.stop()

tm = info["test_metrics"]
d = info["dataset"]
st.markdown(f"""
<div class="hero">
  <h1>\U0001F4F0 AI-Based Fake News Detection System</h1>
  <div class="sub">Paste a news article or upload a newspaper image. The text is analysed with NLP and a trained
  machine-learning classifier and labelled <b>REAL</b> or <b>FAKE</b>.</div>
  <div class="badges">
    <span class="badge">Model: {html.escape(info['selected_model'])}</span>
    <span class="badge">Test accuracy {tm['Accuracy']:.2%}</span>
    <span class="badge">Macro F1 {tm['F1 (macro)']:.2%}</span>
    <span class="badge">Trained on ISOT ({d['final_records']:,} articles)</span>
  </div>
</div>""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Sidebar: project details + disclaimer
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-title">T.E. Technical Seminar</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="side-small"><i>{PROJECT["title"]}</i><br><br>'
                f'<b>Student:</b> {PROJECT["student"]}<br><b>Roll No:</b> {PROJECT["roll"]}<br>'
                f'<b>Guide:</b> {PROJECT["guide"]}<br><b>HOD:</b> {PROJECT["hod"]}<br>'
                f'{PROJECT["dept"]}<br>{PROJECT["college"]}<br>Academic Year {PROJECT["year"]}</div>',
                unsafe_allow_html=True)
    st.divider()
    st.markdown('<div class="side-title">How it works</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-small">1. Text or newspaper image (OCR)<br>2. Cleaning, tokenization, '
                'stop words, stemming<br>3. TF-IDF features (unigrams + bigrams)<br>'
                f'4. {html.escape(info["selected_model"])} classifier<br>5. REAL / FAKE + explanation</div>',
                unsafe_allow_html=True)
    st.divider()
    st.markdown(f'<div class="note"><b>Disclaimer:</b> {DISCLAIMER}</div>', unsafe_allow_html=True)
    st.caption(f"Scores measured on {d['test_size']:,} held-out ISOT test articles. They describe this "
               "dataset only, not news in general.")

tab_predict, tab_perf, tab_about = st.tabs(["\U0001F50E  Check News", "\U0001F4CA  Model Performance",
                                            "ℹ️  About & Limitations"])


# ----------------------------------------------------------------------------
# Result display (shared by both input methods)
# ----------------------------------------------------------------------------
def show_prediction(text, source, sample_label=None):
    """Run the SAME pipeline (preprocess_text -> TF-IDF -> selected model) for
    typed text and for OCR text, and display the result."""
    if not text or not text.strip():
        st.warning("Please enter some news text first.")
        return
    with st.spinner("Analysing ..."):
        res = predict(text, vectorizer, model)
    if "error" in res:
        st.warning(res["error"])
        return
    is_fake = res["label"] == 1
    css = "fake" if is_fake else "real"
    icon = "⚠️" if is_fake else "✅"
    title = "FAKE NEWS" if is_fake else "REAL NEWS"
    why = ("The language patterns of this text resemble the FAKE articles in the training data."
           if is_fake else
           "The language patterns of this text resemble the REAL articles in the training data.")
    extra = (" The image itself was <b>not</b> checked – OCR only read its text." if source == "image" else "")
    st.markdown(f'<div class="result {css}"><div class="icon">{icon}</div><div>'
                f'<p class="label">Prediction: {title}</p>'
                f'<div class="why">{why} This is an ML-based estimate, not a verified fact-check.{extra}</div>'
                f'</div></div>', unsafe_allow_html=True)

    col_a, col_b = st.columns([3, 2], gap="large")
    with col_a:
        if "score" in res:
            s = res["score"]
            st.markdown(f"**Decision score:** `{s:+.2f}`")
            st.markdown(gauge((np.clip(s, -3, 3) + 3) / 6 * 100, "← more REAL-like", "more FAKE-like →"),
                        unsafe_allow_html=True)
            st.caption("Signed distance from the Linear SVM decision boundary (0 = boundary). It is "
                       "**not a probability** and is not calibrated, so no confidence percentage is shown.")
            if abs(s) < UNCERTAIN_MARGIN:
                st.info("The score is close to the decision boundary: treat this result as uncertain.")
        elif "proba_fake" in res:
            p = res["proba_fake"]
            st.markdown(f"**Model probability of FAKE:** {p:.0%}")
            st.markdown(gauge(p * 100, "REAL", "FAKE"), unsafe_allow_html=True)
            st.caption("Raw output of the model's predict_proba(). It has NOT been calibrated, so "
                       "it should be read as a relative score, not as the true chance the news is fake.")
            if 0.35 < p < 0.65:
                st.info("The probability is close to 50%: treat this result as uncertain.")
    with col_b:
        st.markdown("**Details**")
        st.markdown(f"- Input: {'Newspaper image (OCR text)' if source == 'image' else 'Typed / pasted text'}\n"
                    f"- Model: {info['selected_model']}\n"
                    f"- Known TF-IDF terms in this text: {res['known_terms']}"
                    + (f"\n- Dataset label of this test article: **{sample_label}**" if sample_label else ""))

    contrib = word_contributions(vectorizer, model, res["X"])
    if contrib is not None:
        fake_t, real_t = contrib
        st.markdown("##### Why? Words in this text that influenced the prediction")
        a, b = st.columns(2, gap="large")
        a.markdown("Pushed towards **FAKE**")
        a.markdown(chips(fake_t, "176,65,62"), unsafe_allow_html=True)
        b.markdown("Pushed towards **REAL**")
        b.markdown(chips(real_t, "60,125,58"), unsafe_allow_html=True)
        st.caption("Words are shown after stemming (e.g. 'presid' = president). Darker = stronger influence. "
                   "These are learned patterns from the training data, not evidence about the facts.")
        with st.expander("Show the exact numbers and the pre-processed text"):
            t1, t2 = st.columns(2)
            t1.dataframe(fake_t.round(4), hide_index=True, width="stretch")
            t2.dataframe(real_t.round(4), hide_index=True, width="stretch")
            st.write(res["clean"][:3000])


# ------------------------------- Check News ---------------------------------
def clear_text():
    st.session_state["news_text"] = ""
    st.session_state["sample_label"] = None
    st.session_state["sample_text"] = None


with tab_predict:
    st.markdown('<div class="pipeline"><span class="pstep">\U0001F4DD Text / \U0001F5BC️ Image</span>'
                '<span class="parrow">→</span><span class="pstep">Pre-processing</span>'
                '<span class="parrow">→</span><span class="pstep">TF-IDF</span>'
                f'<span class="parrow">→</span><span class="pstep">{html.escape(info["selected_model"])}</span>'
                '<span class="parrow">→</span><span class="pstep"><b>REAL / FAKE</b></span></div>',
                unsafe_allow_html=True)
    METHODS = {"text": "✍️  1. Enter News Text", "image": "\U0001F5BC️  2. Upload Newspaper Image"}
    method = st.segmented_control("Choose an input method", list(METHODS.keys()),
                                  format_func=lambda k: METHODS[k], default="text", key="input_method")
    method = method or "text"

    # ---------------- Option 1: Enter News Text ----------------
    if method == "text":
        clicked = False
        with st.container(border=True):
            top_l, top_r = st.columns([3, 2], gap="large")
            with top_l:
                st.markdown("#### ✍️ Enter News Text")
                st.caption("Paste the headline and, if available, the full article. Longer text gives a "
                           "more reliable result.")
            with top_r:
                samples = load_csv("test_samples.csv")
                if samples is not None:
                    with st.popover("\U0001F4C2 Load a test-set example", width="stretch"):
                        st.caption("Real ISOT articles from the held-out test set (never used for training).")
                        options = ["-- choose --"] + [
                            f"[{r.true_label}] {str(r.title)[:80]}" for r in samples.itertuples()]
                        choice = st.selectbox("Test-set article", options, label_visibility="collapsed")
                        if choice != "-- choose --" and st.button("Load this article", type="primary"):
                            r = samples.iloc[options.index(choice) - 1]
                            st.session_state["news_text"] = f"{r['title']}\n\n{r['text']}"
                            st.session_state["sample_label"] = r["true_label"]
                            st.session_state["sample_text"] = st.session_state["news_text"]
                            st.rerun()

            text = st.text_area("News headline or article", key="news_text", height=240,
                                label_visibility="collapsed",
                                placeholder="Paste the news headline and article text here ...")
            n_words = len((text or "").split())
            b1, b2, b3 = st.columns([3, 1, 2])
            with b1:
                clicked = st.button("\U0001F50E  Predict", type="primary", width="stretch", key="predict_text")
            with b2:
                st.button("Clear", width="stretch", key="clear_text", on_click=clear_text)
            with b3:
                st.caption(f"{n_words} words entered")
        if clicked:
            same = st.session_state.get("sample_text") == text
            show_prediction(text, "text", st.session_state.get("sample_label") if same else None)

    # ---------------- Option 2: Upload Newspaper Image ----------------
    else:
        upload, clicked_img, image = None, False, None
        ocr_ok, ocr_info = ocr_status()
        with st.container(border=True):
            st.markdown("#### \U0001F5BC️ Upload Newspaper Image")
            if not ocr_ok:
                st.error("OCR is not available on this computer, so image upload cannot be used.")
                st.markdown(f"**Reason:** {ocr_info}")
                st.markdown("Follow **README.md → Section 11 (OCR installation)**, then restart the app "
                            "(Ctrl+C in the terminal, then `streamlit run app.py`). Option 1 still works.")
            else:
                upload = st.file_uploader(f"Newspaper clipping or article photo – JPG, JPEG or PNG, "
                                          f"max {MAX_FILE_MB} MB", type=["jpg", "jpeg", "png"], key="news_image")
                meta = None
                if upload is not None:
                    file_bytes = upload.getvalue()
                    file_id = f"{upload.name}-{len(file_bytes)}-{hash(file_bytes)}"
                    try:
                        image = load_image(file_bytes, upload.name)
                    except OCRError as exc:
                        st.error(str(exc))
                        image = None

                if upload is None:
                    st.markdown(stepper(1), unsafe_allow_html=True)
                    st.markdown('<div class="note blue">\U0001F4A1 <b>Tips:</b> crop the photo to one article, '
                                'keep the page flat and well lit, avoid shadows. Demo images are in the '
                                '<code>sample_images</code> folder.</div>', unsafe_allow_html=True)
                elif image is not None:
                    img_col, txt_col = st.columns([2, 3], gap="large")
                    with img_col:
                        st.image(image, caption=f"{upload.name} ({image.width} × {image.height} px)",
                                 width="stretch")
                        with st.expander("⚙️ OCR settings"):
                            layout = st.selectbox("Page layout", list(PSM_OPTIONS.keys()), key="ocr_layout")
                            binarize = st.checkbox("Convert to black-and-white", value=True, key="ocr_binarize")
                            deskew = st.checkbox("Straighten a tilted photo (deskew)", value=True,
                                                 key="ocr_deskew")
                            rerun_ocr = st.button("\U0001F504 Extract text again", width="stretch",
                                                  key="extract_btn")
                        if rerun_ocr or st.session_state.get("ocr_file_id") != file_id:
                            with st.spinner("Reading text from the image (OCR) ..."):
                                try:
                                    result = extract_text(image, binarize=binarize, psm=PSM_OPTIONS[layout],
                                                          deskew=deskew)
                                    st.session_state["ocr_text_edit"] = result["text"]
                                    st.session_state["ocr_meta"] = {k: result[k] for k in
                                                                    ("word_count", "mean_confidence", "regions")}
                                    st.session_state["ocr_processed"] = result["processed_image"]
                                    st.session_state["ocr_error"] = None
                                except OCRError as exc:
                                    st.session_state["ocr_text_edit"] = ""
                                    st.session_state["ocr_meta"] = None
                                    st.session_state["ocr_processed"] = None
                                    st.session_state["ocr_error"] = str(exc)
                            st.session_state["ocr_file_id"] = file_id
                            st.session_state["ocr_confirmed"] = False
                        if st.session_state.get("ocr_processed") is not None:
                            with st.expander("\U0001F5BC️ Pre-processed image given to OCR"):
                                st.image(st.session_state["ocr_processed"], width="stretch")

                    with txt_col:
                        if st.session_state.get("ocr_error"):
                            st.error(st.session_state["ocr_error"])
                        meta = st.session_state.get("ocr_meta")
                        if meta is not None:
                            conf = meta["mean_confidence"]
                            m1, m2, m3 = st.columns(3)
                            m1.metric("Words read", meta["word_count"])
                            m2.metric("OCR confidence", f"{conf:.0f}/100" if conf is not None else "n/a")
                            m3.metric("Text regions", meta.get("regions", 1))
                            if meta["word_count"] < 15:
                                st.warning("Very little text was recognised. The image may be blurred, too small, "
                                           "rotated or not contain printed text. Try a clearer image or type the "
                                           "text using Option 1.")
                            elif conf is not None and conf < 60:
                                st.warning("OCR confidence is low; please check the text carefully.")
                            st.text_area("✏️ Extracted text – correct any OCR mistakes here",
                                         key="ocr_text_edit", height=300)
                            confirmed = st.checkbox("I have checked the extracted text and corrected any OCR "
                                                    "mistakes", key="ocr_confirmed")
                            clicked_img = st.button("\U0001F50E  Predict", type="primary", width="stretch",
                                                    key="predict_image", disabled=not confirmed)
                            if not confirmed:
                                st.caption("Tick the box above to confirm the text, then click Predict.")
                            st.caption("OCR confidence only says how sure Tesseract is about the characters, "
                                       "not whether the news is true.")
                    step = 4 if st.session_state.get("ocr_confirmed") else (3 if meta is not None else 2)
                    st.markdown(stepper(step), unsafe_allow_html=True)
            st.markdown(f'<div class="note">\U0001F6C8 <b>About image upload:</b> {OCR_NOTE}</div>',
                        unsafe_allow_html=True)
        if ocr_ok and image is not None and st.session_state.get("ocr_meta") is not None and clicked_img:
            show_prediction(st.session_state.get("ocr_text_edit", ""), "image")

    st.caption("The model was trained on English political / world news from 2015–2018 (ISOT dataset). "
               "Results for other topics, regions, languages or very short texts are much less reliable.")


# ---------------------------- Model Performance -----------------------------
with tab_perf:
    st.markdown(f"#### Evaluation of the five classification algorithms")
    st.caption(f"Dataset after cleaning: {d['final_records']:,} articles ({d['final_fake']:,} FAKE, "
               f"{d['final_real']:,} REAL), {d['duplicate_records_removed']:,} duplicates removed. "
               f"Stratified split: {d['train_size']:,} training / {d['test_size']:,} test. "
               f"Selected by {info['selection_rule']}: {info['selected_model']}.")
    m1, m2, m3, m4 = st.columns(4)
    for col, (lab, key) in zip((m1, m2, m3, m4), [("Accuracy", "Accuracy"), ("Precision (macro)", "Precision (macro)"),
                                                  ("Recall (macro)", "Recall (macro)"), ("F1-score (macro)", "F1 (macro)")]):
        with col.container(border=True):
            st.metric(lab, f"{tm[key]:.2%}")

    test_df = load_csv("test_results.csv")
    cv_df = load_csv("cv_results.csv")
    if test_df is not None:
        st.markdown("**Test-set results** (each model evaluated once on the held-out 20%)")
        show = test_df.drop(columns=["Selected"]).copy()
        for c in ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)",
                  "Precision (FAKE)", "Recall (FAKE)", "F1 (FAKE)"]:
            show[c] = (show[c] * 100).round(2)
        st.dataframe(show, hide_index=True, width="stretch")
        st.caption("Metric values in %. TN/FP/FN/TP are counts from the confusion matrix (FAKE = positive class).")

    g1, g2, g3, g4 = st.tabs(["Model comparison", "Cross-validation", "Confusion matrices", "Influential terms"])
    with g1:
        if (RESULTS_DIR / "model_comparison.png").exists():
            st.image(str(RESULTS_DIR / "model_comparison.png"), caption="Comparative performance graph (test set)",
                     width="stretch")
    with g2:
        if (RESULTS_DIR / "cv_comparison.png").exists():
            st.image(str(RESULTS_DIR / "cv_comparison.png"),
                     caption="Cross-validation macro F1 used for model selection", width="stretch")
        if cv_df is not None:
            st.dataframe(cv_df, hide_index=True, width="stretch")
    with g3:
        c1, c2 = st.columns([1, 2])
        if (RESULTS_DIR / "confusion_matrix_best.png").exists():
            c1.image(str(RESULTS_DIR / "confusion_matrix_best.png"), caption="Selected model", width="stretch")
        if (RESULTS_DIR / "confusion_matrices_all.png").exists():
            c2.image(str(RESULTS_DIR / "confusion_matrices_all.png"), caption="All five models", width="stretch")
    with g4:
        if (RESULTS_DIR / "top_terms.png").exists():
            st.image(str(RESULTS_DIR / "top_terms.png"), caption="Most influential terms of the selected model",
                     width="stretch")
            st.caption("Many of these terms describe the writing style of the two sources (e.g. 'said', weekdays "
                       "for Reuters; 'via', 'video', 'watch' for the fake sites) – see About & Limitations.")
    ocr_sum = RESULTS_DIR / "ocr_check_summary.json"
    if ocr_sum.exists():
        o = json.loads(ocr_sum.read_text())
        with st.expander("OCR check on 20 demo images"):
            st.markdown(f"- Mean OCR word accuracy: **{o['mean_ocr_word_accuracy']:.1%}** "
                        f"(lowest {o['min_ocr_word_accuracy']:.1%})\n"
                        f"- Same prediction as typed text: **{o['same_prediction_as_typed_text']} / "
                        f"{o['images_tested']}**")
            st.caption(o["note"])

# ---------------------------- About & Limitations ---------------------------
with tab_about:
    st.markdown("#### How the system works")
    cards = [("1", "Input", "Typed / pasted text, or a newspaper image read with Tesseract OCR (grayscale, resize, "
                            "noise reduction, deskew, black-and-white, column detection) and checked by the user."),
             ("2", "Pre-processing", "Noise and source tags removed, lower-casing, NLTK tokenization, stop-word "
                                     "removal (negations kept), Porter stemming. Same code for training and prediction."),
             ("3", "TF-IDF", "Weighted unigrams and bigrams, using the vectorizer fitted on the training data only."),
             ("4", "Classification", f"{info['selected_model']}, chosen from five algorithms by cross-validated "
                                     "macro F1."),
             ("5", "Output", "REAL / FAKE label, honest score explanation, influential words and a disclaimer.")]
    cols = st.columns(5)
    for col, (n, t, desc) in zip(cols, cards):
        with col.container(border=True, height=230):
            st.markdown(f"**{n}. {t}**")
            st.caption(desc)

    st.markdown("#### Limitations and possible bias")
    st.markdown("""
- **Source bias in the dataset:** in ISOT, almost all REAL articles come from one agency (Reuters) and FAKE
  articles come from a set of sites flagged as unreliable. The model therefore partly learns *writing style of
  the source*, not truth. Agency names, datelines and image credits are removed to reduce this, but some style
  bias remains, which is one reason the scores are very high.
- **Topic and time:** articles are mostly US politics and world news from 2015–2018. New topics, Indian news,
  other languages and recent events are outside what the model has seen.
- **No fact checking:** the model does not check facts against any source; it only compares word patterns.
- **Short inputs** such as a single headline give the model very little information.
- **Image upload:** OCR only reads the printed text. It does **not** check whether a newspaper image is
  genuine or edited, and it does not verify the publisher, date or source. OCR can misread letters,
  especially in blurred, dark, curved or low-resolution photos, so the user must check the extracted text.
  No separate image model is used: the image text goes through the same text classifier.
- High test scores on this dataset do **not** mean the system can tell whether any given news is true.
""")
    st.markdown(f'<div class="note"><b>Disclaimer:</b> {DISCLAIMER}</div>', unsafe_allow_html=True)
    st.caption(f"Model trained on {info['trained_on']} with scikit-learn {info['versions']['scikit-learn']}.")

st.markdown(f'<div class="footer">{PROJECT["student"]} (Roll No. {PROJECT["roll"]}) · Guide: '
            f'{PROJECT["guide"]} · {PROJECT["dept"]}, {PROJECT["college"]} · '
            f'Academic Year {PROJECT["year"]}</div>', unsafe_allow_html=True)
