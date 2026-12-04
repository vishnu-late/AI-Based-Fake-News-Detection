# AI-Based Fake News Detection System

Working prototype for the T.E. Computer Engineering technical seminar
**"Constructing a User-Centered Fake News Detection Model by Using Classification Algorithms"**
(Gayatri Pandharinath Ardad, Roll No. 3169, Guide: Prof. Shital Bhinge, JSPM's Narhe Technical Campus).

The project follows the methodology of the seminar report:
**News text → Text pre-processing → TF-IDF features → Classification algorithm → REAL / FAKE → user-friendly output.**

Two input methods are supported, and both use the **same** pre-processing, TF-IDF vectorizer and trained classifier:

1. **Enter News Text** – type or paste a headline or article.
2. **Upload Newspaper Image** – upload a JPG / JPEG / PNG clipping; OCR (Tesseract) extracts the text,
   the user checks and corrects it, then the text is classified. No separate model is used for images.

> **Disclaimer:** This system provides an ML-based prediction and does not replace professional fact-checking.

---

## 1. Folder structure

```
fake_news_detection/
├── app.py                 # Streamlit web application (text input + newspaper image upload)
├── train_model.py         # Loads data, trains + compares 5 classifiers, saves model and results
├── preprocess.py          # Text pre-processing used for training, typed text AND OCR text
├── ocr.py                 # Image checks, image pre-processing and Tesseract OCR (image -> text)
├── ocr_check.py           # Tests the OCR path on 20 demo images; creates sample_images/
├── requirements.txt       # Python libraries
├── README.md              # This file
├── .streamlit/config.toml # White theme for the web app
├── data/                  # Put Fake.csv and True.csv here (ISOT dataset)
├── models/                # Saved TF-IDF vectorizer, selected model, model_info.json
├── results/               # Metrics tables, graphs, training log, demo test samples, OCR check
├── sample_images/         # 20 demo clipping images (rendered from ISOT test articles) for OCR demo
└── screenshots/           # Screenshots of the running application
```

The `models/` and `results/` folders already contain the output of a real training run (Section 7),
so the web app works as soon as the libraries are installed. Re-running `train_model.py` regenerates them.

---

## 2. Requirements

* Python **3.10 or newer** (tested with Python 3.13)
* VS Code with the **Python** extension (recommended)
* About 1.5 GB free RAM and 300 MB disk space for the dataset

Libraries (in `requirements.txt`): pandas, numpy, nltk, scikit-learn, matplotlib, joblib, streamlit,
pytesseract, Pillow. For image upload you also need the **Tesseract OCR program** (Section 11).
Without Tesseract, everything else works and the image option shows installation instructions.

---

## 3. Dataset: ISOT Fake News Dataset

The project uses the public **ISOT Fake News Dataset** (University of Victoria, ISOT Research Lab;
Ahmed, Traore & Saad, 2017 and 2018). It has two files:

| File      | Articles | Content                                                            | Label in this project |
|-----------|---------:|--------------------------------------------------------------------|-----------------------|
| True.csv  | 21,417   | Real news articles, collected from Reuters.com                     | REAL (0)              |
| Fake.csv  | 23,481   | Fake news articles from websites flagged as unreliable by PolitiFact and Wikipedia | FAKE (1) |

Columns in both files: `title`, `text`, `subject`, `date`. Only `title` and `text` are used
(`subject` is NOT used because its values are different for the two classes, which would let the model cheat).

### How to download

Use any ONE of these sources:

1. **Official source (University of Victoria):**
   https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/
   – download the "Fake News Detection Datasets" zip and extract it.
2. **Kaggle mirror ("Fake and Real News Dataset"):**
   https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
   – sign in to Kaggle, click *Download*, extract the zip.

### Where to place it

Copy **both** files into the `data` folder so that you have:

```
fake_news_detection/data/Fake.csv
fake_news_detection/data/True.csv
```

The file names are case-sensitive on Linux and macOS. If the files are missing, `train_model.py`
stops and prints these instructions. No dataset records are generated or invented by this project.

---

## 4. Step-by-step: run the project in VS Code (Windows)

1. **Open the folder:** VS Code → *File → Open Folder…* → select `fake_news_detection`.
2. **Open a terminal:** *Terminal → New Terminal*.
3. **Create a virtual environment:**
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
   (macOS / Linux: `python3 -m venv venv` then `source venv/bin/activate`.)
   If PowerShell blocks activation, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
4. **Select the interpreter:** press `Ctrl+Shift+P` → *Python: Select Interpreter* → choose the one inside `venv`.
5. **Install the libraries:**
   ```
   pip install -r requirements.txt
   ```
6. **Download the NLTK data** (stop-word list and tokenizer, needed once):
   ```
   python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt_tab')"
   ```
   (`preprocess.py` also tries this automatically. Without internet it falls back to a simple tokenizer
   and scikit-learn's stop-word list, so it still runs.)
7. **(For image upload) install Tesseract OCR** – follow Section 11, then check with
   `python ocr.py` (it prints `Tesseract available: True`).
8. **Place the dataset** in `data/` (Section 3).
9. **Train the models** (about 15–20 minutes on a normal laptop; Random Forest and Decision Tree are the slowest):
   ```
   python train_model.py
   ```
10. **Start the web app:**
   ```
   streamlit run app.py
   ```
   The browser opens at http://localhost:8501. Stop the app with `Ctrl+C` in the terminal.

Steps 8–9 can be skipped the first time, because trained models are already included.

---

## 5. Explanation of each module

### `preprocess.py` – text pre-processing (report Sections 3.3–3.6)
`preprocess_text(text)` is the single function used for training data and for user input:

| Step | What it does | Example |
|---|---|---|
| 0. Missing / empty text | `None`, `NaN` or blank text returns `""` | – |
| 1. Noise removal | removes HTML, URLs, @handles, digits, punctuation, special characters | `http://bit.ly/x` → removed |
| 1a. Source-artefact removal | removes datelines such as `WASHINGTON (Reuters) -`, agency names and image credits (`Featured image via …`) | see Section 8 |
| 2. Lower-casing | `BREAKING` → `breaking` | |
| 3. Tokenization | NLTK `word_tokenize` | `doctors are shocked` → `[doctors, are, shocked]` |
| 4. Stop-word removal | NLTK English list, **negation words kept** (`not`, `no`, `never` …) | `are` removed |
| 5. Stemming | NLTK Porter stemmer | `doctors` → `doctor`, `shocked` → `shock` |

Run `python preprocess.py` to see a demonstration.

### `train_model.py` – training and evaluation (report Chapters 3–4)
1. **Load** `Fake.csv` and `True.csv`, label FAKE = 1 and REAL = 0.
2. **Data quality:** counts missing values and empty fields, combines title + text,
   removes **duplicate records** and empty records, checks for records with conflicting labels.
3. **Pre-process** every article (cached in `data/processed_news.csv`; use `--rebuild` to redo it).
4. **Stratified 80 % / 20 % split** with `random_state = 42`.
5. **5-fold stratified cross-validation** on the training set only. TF-IDF is placed inside a
   scikit-learn `Pipeline`, so in every fold it is fitted on the training folds only → **no data leakage**.
6. **Model selection** by the highest mean CV **macro F1-score** (the test set is not used for choosing).
7. **Final training:** `TfidfVectorizer(ngram_range=(1,2), min_df=3, max_df=0.9, max_features=50000,
   sublinear_tf=True)` is fitted on the training set only; the test set is only transformed.
   All five models are trained and evaluated **once** on the test set.
8. **Saves** `models/tfidf_vectorizer.joblib`, `models/best_model.joblib`, `models/model_info.json`
   and all tables / graphs in `results/`.

The five classifiers (report Table 2.2):

| Classifier | Setting used |
|---|---|
| Logistic Regression | `max_iter=2000, C=1.0` |
| Multinomial Naive Bayes | `alpha=0.1` |
| Linear SVM | `LinearSVC(C=1.0)` |
| Decision Tree | `max_depth=40, min_samples_leaf=2` |
| Random Forest | `n_estimators=100` |

No hyper-parameter search was done; these are simple, standard settings so the comparison is easy to explain.

### `ocr.py` – newspaper image to text (extension)
1. **File checks** (`load_image`): only `.jpg`, `.jpeg`, `.png`; the file content must really be JPEG/PNG
   (a renamed GIF or PDF is rejected); empty, corrupted, tiny (< 50 px), huge (> 10 MB or > 40 MP)
   images give a clear error message.
2. **Image pre-processing** (`preprocess_image`): EXIF rotation fix → grayscale → resize
   (small images upscaled to 1800 px width, very large ones reduced) → median filter (noise reduction) →
   contrast stretching → **deskew** (projection-profile skew estimate, ±5°) → Otsu black-and-white conversion.
3. **Column detection** (`split_into_regions`): newspapers are printed in columns. The code looks for an empty
   vertical gap between text columns and reads the headline and each column separately, in reading order.
   If no clear gap exists (single-column text) the whole image is read at once.
4. **OCR** (`extract_text`): Tesseract (`--oem 1`, LSTM engine, English) returns the text and the average
   word confidence. `clean_ocr_text` re-joins words broken by a hyphen at a line end, merges lines into
   paragraphs, removes stray symbols read from page edges and drops paragraphs that are clearly OCR noise
   (`looks_like_noise`: few real words and almost no common English words such as "the", "and", "of" –
   typical of pictures, adverts or folds; tested with 0 false positives on 239 real sentences).
5. Errors (Tesseract missing, OCR time-out, unreadable image) raise `OCRError` with a friendly message.

The OCR text then goes to `preprocess_text()` → the saved TF-IDF vectorizer → the saved classifier,
exactly like typed text.

### `app.py` – Streamlit web application
* **Layout:** header card with the model badges, a sidebar with the seminar details and the disclaimer,
  a pipeline strip (Input → Pre-processing → TF-IDF → model → REAL / FAKE) and three tabs.
* **Input method selector:** *1. Enter News Text* or *2. Upload Newspaper Image* (toggle buttons).
* **Text option:** text box with word counter, *Predict* and *Clear* buttons, and *Load a test-set example*.
* **Result card:** REAL NEWS / FAKE NEWS with an icon, a REAL ↔ FAKE score bar, details, and the
  influential words as coloured chips (exact numbers in an expander).
* **Image option:** 4-step indicator (Upload → Extract text → Review & edit → Predict); image preview and
  extracted text side by side; OCR statistics (words read, confidence, text regions); OCR settings and a
  *Extract text again* button; tick *"I have checked the extracted text"* → *Predict*. The Predict button stays disabled until the text is confirmed. The result states that the
  image itself was not checked.
* **Check News tab:** text box, *Predict* button, REAL NEWS / FAKE NEWS result, the model name, test metrics,
  the words of the entered text that pushed the decision towards FAKE or REAL, and the disclaimer.
  A drop-down can load real articles from the held-out test set for a demo.
* **Model Performance tab:** dataset summary, metrics, comparison table, comparison graphs, confusion matrices.
* **About & Limitations tab:** how the system works, limitations and bias.
* **Input checks:** empty text, text with fewer than 5 meaningful words, or text with no known words
  give a warning instead of a prediction. A missing model shows setup instructions.

**About the score shown:** the selected model is a Linear SVM, which does not produce probabilities.
The app shows its **decision score** (signed distance from the decision boundary; positive = FAKE,
negative = REAL) and states that it is **not a probability and not calibrated**, so no confidence
percentage is displayed. Scores between −0.5 and +0.5 are flagged as uncertain. If you retrain and a model
with `predict_proba` is selected, the app shows that probability and labels it as uncalibrated.

---

## 6. Results folder

| File | Content |
|---|---|
| `training_log.txt` | full console output of the training run |
| `dataset_summary.json` | data-quality checks and dataset sizes |
| `cv_results.csv`, `cv_comparison.png` | 5-fold cross-validation results (used for model selection) |
| `test_results.csv`, `model_comparison.png` | test-set comparison table and graph of the five models |
| `confusion_matrix_best.png`, `confusion_matrices_all.png` | confusion matrices |
| `classification_report_best.txt` | precision / recall / F1 per class for the selected model |
| `top_terms.csv`, `top_terms.png` | most influential terms of the selected (linear) model |
| `test_samples.csv` | 10 REAL + 10 FAKE articles from the test set for the demo drop-down |
| `ocr_check.csv`, `ocr_check_summary.json` | OCR test on the 20 demo images (word accuracy, predictions) |

---

## 7. Actual results of the included training run (text classifier)

Obtained by running `python train_model.py` on the ISOT dataset (Python 3.13, scikit-learn 1.9.1).
Your numbers may differ very slightly with other library versions.

**Data quality:** 44,898 raw articles (23,481 fake, 21,417 real); no missing values;
631 articles with an empty text field (kept, because the title is still used);
**5,795 duplicate records removed**; 0 records with conflicting labels; 5 records empty after
pre-processing removed. **Final dataset: 39,098 articles (17,902 FAKE, 21,196 REAL).**
Split: 31,278 training / 7,820 test.

**5-fold cross-validation on the training set (macro F1, mean ± std):**

| Model | CV macro F1 |
|---|---|
| Logistic Regression | 98.27 % ± 0.11 |
| Multinomial Naive Bayes | 95.38 % ± 0.19 |
| **Linear SVM (selected)** | **99.00 % ± 0.11** |
| Decision Tree | 91.84 % ± 0.19 |
| Random Forest | 97.13 % ± 0.13 |

**Held-out test set (7,820 articles), each model evaluated once:**

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 98.29 % | 98.32 % | 98.23 % | 98.27 % | 4193 | 46 | 88 | 3493 |
| Multinomial Naive Bayes | 95.33 % | 95.27 % | 95.34 % | 95.30 % | 4039 | 200 | 165 | 3416 |
| **Linear SVM** | **99.08 %** | **99.08 %** | **99.07 %** | **99.07 %** | 4205 | 34 | 38 | 3543 |
| Decision Tree | 92.42 % | 92.43 % | 92.28 % | 92.35 % | 3979 | 260 | 333 | 3248 |
| Random Forest | 97.05 % | 97.07 % | 96.98 % | 97.02 % | 4144 | 95 | 136 | 3445 |

(FAKE = positive class: TP = fake correctly flagged, FN = fake missed, FP = real wrongly flagged.)

---

### OCR test (`python ocr_check.py`)

The 20 held-out test articles in `results/test_samples.csv` were rendered as two-column newspaper-style
images and degraded like phone photos (±2° tilt, uneven lighting, noise, blur, JPEG compression).
Each image carries a light-coloured label *"DEMO IMAGE – text from ISOT test set … (not a real newspaper)"*, readable for people but removed by the black-and-white step before OCR.
Measured results (`results/ocr_check_summary.json`):

| Measure | Result |
|---|---|
| Images tested | 20 (10 REAL, 10 FAKE) |
| Mean OCR word accuracy (words recovered in correct order) | 99.3 % |
| Lowest OCR word accuracy | 97.0 % |
| Same prediction from OCR text as from the original typed text | 20 / 20 |

During development, the first version read the two columns *across* each other on 4 of the 20 images
(about 60 % word accuracy). Adding deskew and column detection fixed this; cutting columns only on blank
rows between text lines and filtering OCR noise raised the mean to 99.3 %. Note: these are clean, synthetic
images. Real newspaper photos (folds, curved pages, shadows, small print, mixed layouts, adverts) can be
much harder to read, which is why the user must check the extracted text.

## 8. Limitations and possible bias (important for the seminar)

* **The high scores do NOT mean the system can tell if any news is true.** They show how well the
  model separates the two *sources* in this one dataset.
* **Source / style bias:** all REAL articles come from Reuters and all FAKE articles from a group of
  unreliable websites. Reuters articles have a fixed style (datelines, "said", weekdays like "on Tuesday"),
  while the fake sites use words like "via", "video", "watch", "read". The model's top terms
  (`results/top_terms.png`) confirm that it relies on these **style differences**, not on facts.
  Datelines, the word "Reuters" and image credits are removed in pre-processing to reduce this shortcut,
  but some style bias remains.
* **Topic and time:** the articles are mainly US politics and world news from about 2015–2018.
  Indian news, other topics, recent events and other languages are outside the training data.
* **Duplicates:** about 13 % of the raw records were duplicates; they were removed before splitting so the
  same article cannot appear in both training and test sets.
* **No fact verification:** the model never checks a claim against a trusted source.
* **Short inputs:** a single headline gives the model very little information.
* The Linear SVM score is not a calibrated confidence.
* **Image upload:** OCR only extracts the printed text. It does **not** verify that the newspaper image is
  genuine or unedited, it does not identify or verify the publisher, date or source, and it cannot detect
  manipulated photos. The prediction is based on the text alone. OCR errors (misread letters, missing words,
  wrong column order on unusual layouts) can change the prediction, so the user must check and correct the
  extracted text. The OCR confidence describes character recognition, not truth.

---

## 9. Seminar demonstration procedure (about 7 minutes)

1. **Before the seminar:** activate the venv and run `streamlit run app.py` once to check it opens.
   Keep the `results/` graphs open in a second window as a backup.
2. **Explain the pipeline** (30 s): open the *About & Limitations* tab and walk through the 5 steps.
3. **Show pre-processing** (30 s): in the terminal run `python preprocess.py` to show cleaning,
   tokens and stemming on an example.
4. **Live prediction – fake example** (1 min): *Check News* tab → open *"Try an article from the held-out
   test set"* → choose an item marked `[FAKE]` → *Load this article* → *Predict*.
   Point out the result box, decision score, the influential words and the disclaimer.
5. **Live prediction – real example** (1 min): repeat with an item marked `[REAL]`.
6. **Model comparison** (1 min): *Model Performance* tab → comparison graph, CV graph and confusion matrix.
   Explain why Linear SVM was selected (highest CV macro F1) and what FP / FN mean.
7. **Newspaper image upload** (1.5 min): select *2. Upload Newspaper Image* → upload
   `sample_images/demo_12_fake.jpg` (or `demo_03_real.jpg`) → show the preview, the step indicator, the
   extracted text and the OCR confidence → correct any word in the text box (this shows why the review step
   exists) → tick the confirmation box → *Predict*. Explain that the same model is used and that the image itself is
   not authenticated.
8. **Honest limitations** (1 min): show the top-terms graph and explain the source/style bias and the
   disclaimer: the system is an assistance tool, not a fact-checker.

Optional: paste a current news story from an Indian news site to show that the result for out-of-domain
news can be unreliable — this is a good discussion point for the limitations slide.

---

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit` is not recognized | activate the venv, or run `python -m streamlit run app.py` |
| `Dataset not found` | check that `data/Fake.csv` and `data/True.csv` exist (exact names) |
| NLTK `LookupError` | run the command in step 6 of Section 4 |
| App says model not found | run `python train_model.py` first |
| Training is slow | it is normal for Decision Tree / Random Forest; close other programs |
| Changed `preprocess.py` | run `python train_model.py --rebuild` so the cache is regenerated |
| "Tesseract OCR program was not found" | install Tesseract (Section 11); on Windows add it to PATH or set `TESSERACT_CMD`; restart VS Code and the app |
| OCR text is mixed up or has many errors | crop to one article, use a sharper, well-lit, flat photo; try *OCR settings → Single column of text* or untick black-and-white; or type the text with Option 1 |
| "The file content is GIF/WEBP…" | convert the image to JPG or PNG (e.g. open in Paint → Save as JPEG) |

## 11. OCR installation (Tesseract) – needed only for image upload

`pytesseract` (installed by `requirements.txt`) is only a Python wrapper; the **Tesseract program** itself
must be installed once on the computer.

**Windows**
1. Download the Windows installer from the UB Mannheim Tesseract page:
   https://github.com/UB-Mannheim/tesseract/wiki (choose the 64-bit `.exe`).
2. Run it and keep the default folder `C:\Program Files\Tesseract-OCR`. English language data is included.
3. Add Tesseract to PATH: *Start → "Edit the system environment variables" → Environment Variables →
   Path → Edit → New →* `C:\Program Files\Tesseract-OCR` → OK.
   (Alternatively set a variable `TESSERACT_CMD` = `C:\Program Files\Tesseract-OCR\tesseract.exe`.
   `ocr.py` also checks the default install folder automatically.)
4. **Close and reopen VS Code**, then in the terminal run `tesseract --version`.

**Ubuntu / Debian:** `sudo apt install tesseract-ocr tesseract-ocr-eng`

**macOS (Homebrew):** `brew install tesseract`

**Check:** with the virtual environment active, run `python ocr.py`. It should print
`Tesseract available: True | 5.x.x`. To test an image: `python ocr.py sample_images/demo_03_real.jpg`.

**Why Tesseract and not EasyOCR?** Tesseract is free, open source, works offline, is light on a normal laptop
and needs no GPU. EasyOCR is also accurate but installs PyTorch (over 1 GB) and downloads models on first use.

## 12. References

* H. Ahmed, I. Traore, S. Saad, "Detection of online fake news using n-gram analysis and machine learning
  techniques," ISDDC 2017, LNCS 10618, Springer, pp. 127–138.
* M. Park and S. Chai, "Constructing a user-centered fake news detection model by using classification
  algorithms in machine learning techniques," IEEE Access, vol. 11, pp. 71517–71527, 2023.
* R. Smith, "An overview of the Tesseract OCR engine," Proc. 9th ICDAR, 2007, pp. 629–633.
* N. Otsu, "A threshold selection method from gray-level histograms," IEEE Trans. SMC, vol. 9, no. 1, pp. 62–66, 1979.
* F. Pedregosa et al., "Scikit-learn: Machine learning in Python," JMLR, vol. 12, pp. 2825–2830, 2011.
* S. Bird, E. Klein, E. Loper, *Natural Language Processing with Python*, O'Reilly, 2009.
