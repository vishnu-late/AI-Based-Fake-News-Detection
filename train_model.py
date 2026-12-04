"""
train_model.py
--------------
Trains and compares five classification algorithms for fake news detection,
following the methodology of the seminar report (Chapter 3 and 4):

  1. Load the ISOT Fake News Dataset (data/Fake.csv and data/True.csv)
  2. Check missing values and duplicate records, remove them
  3. Pre-process the text (preprocess.py)
  4. Stratified 80 % training / 20 % testing split (fixed random seed)
  5. 5-fold stratified cross-validation on the TRAINING data only,
     with TF-IDF inside a Pipeline so the vectorizer is fitted only on
     the training folds (no data leakage)
  6. Select the best model by mean cross-validation macro F1-score
  7. Fit TF-IDF on the full training set, train all five models,
     evaluate each ONCE on the untouched test set
  8. Save the vectorizer + selected model (models/) and all
     metrics, tables and graphs (results/)

Run:  python train_model.py
"""

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # draw graphs without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from preprocess import ensure_nltk_resources, preprocess_text

# ----------------------------------------------------------------------------
# Paths and settings
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
FAKE_CSV = DATA_DIR / "Fake.csv"
TRUE_CSV = DATA_DIR / "True.csv"
PROCESSED_CSV = DATA_DIR / "processed_news.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
LABELS = {0: "REAL", 1: "FAKE"}  # FAKE is the positive class

TFIDF_PARAMS = dict(
    ngram_range=(1, 2),   # unigrams + bigrams
    min_df=3,             # ignore terms that appear in fewer than 3 documents
    max_df=0.90,          # ignore terms that appear in more than 90 % of documents
    max_features=50_000,  # keep the 50,000 most frequent terms
    sublinear_tf=True,    # use 1 + log(tf) instead of raw counts
)


def make_models():
    """The five classifiers compared in the report (Table 2.2)."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_STATE),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
        "Linear SVM": LinearSVC(C=1.0, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=40, min_samples_leaf=2, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=1, n_jobs=-1,
                                                random_state=RANDOM_STATE),
    }


# ----------------------------------------------------------------------------
# Step 1-3: load, check, clean
# ----------------------------------------------------------------------------
def dataset_instructions():
    return (
        "\nDataset not found.\n"
        "Download the ISOT Fake News Dataset and place BOTH files in the 'data' folder:\n"
        f"    {FAKE_CSV}\n    {TRUE_CSV}\n"
        "Sources (see README.md, Section 3):\n"
        "  * University of Victoria ISOT Lab: https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/\n"
        "  * Kaggle mirror: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset\n"
    )


def load_dataset():
    if not FAKE_CSV.exists() or not TRUE_CSV.exists():
        print(dataset_instructions())
        sys.exit(1)
    try:
        fake = pd.read_csv(FAKE_CSV)
        real = pd.read_csv(TRUE_CSV)
    except Exception as exc:
        print(f"Could not read the CSV files: {exc}")
        sys.exit(1)
    for name, df in (("Fake.csv", fake), ("True.csv", real)):
        missing = {"title", "text"} - set(df.columns)
        if missing:
            print(f"{name} is missing the column(s) {missing}. Expected columns: title, text, subject, date.")
            sys.exit(1)
    fake["label"] = 1
    real["label"] = 0
    df = pd.concat([fake, real], ignore_index=True)
    return df, len(fake), len(real)


def check_and_clean(df, raw_fake, raw_real):
    summary = {"raw_fake_articles": int(raw_fake), "raw_real_articles": int(raw_real),
               "raw_total": int(len(df))}
    summary["missing_values_per_column"] = {c: int(v) for c, v in df.isna().sum().items()}

    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    summary["empty_text_fields"] = int((df["text"].str.strip() == "").sum())
    summary["empty_title_fields"] = int((df["title"].str.strip() == "").sum())

    # The model input is the headline + the article body
    df["content"] = (df["title"].str.strip() + " " + df["text"].str.strip()).str.strip()

    dup_mask = df.duplicated(subset=["content"], keep="first")
    summary["duplicate_records_removed"] = int(dup_mask.sum())
    df = df[~dup_mask].copy()

    conflict = df.groupby("content")["label"].nunique()
    summary["records_with_conflicting_labels"] = int((conflict > 1).sum())

    empty = df["content"].str.strip() == ""
    summary["empty_records_removed"] = int(empty.sum())
    df = df[~empty].copy()
    return df, summary


def preprocess_all(df, rebuild=False):
    """Pre-process every article (cached in data/processed_news.csv)."""
    if PROCESSED_CSV.exists() and not rebuild:
        cached = pd.read_csv(PROCESSED_CSV, keep_default_na=False)
        if len(cached) == len(df):
            print(f"Using cached pre-processed text from {PROCESSED_CSV.name} "
                  "(use --rebuild to redo pre-processing).")
            df = df.reset_index(drop=True)
            df["clean"] = cached["clean"].astype(str).tolist()
            return df
    print("Pre-processing articles (lowercase, noise removal, tokenization, "
          "stop-word removal, stemming) ...")
    start = time.time()
    cleaned = []
    for i, text in enumerate(df["content"].tolist(), 1):
        cleaned.append(preprocess_text(text))
        if i % 5000 == 0:
            print(f"  {i:,}/{len(df):,} articles done ({time.time() - start:.0f} s)")
    df = df.reset_index(drop=True)
    df["clean"] = cleaned
    df[["clean", "label"]].to_csv(PROCESSED_CSV, index=False)
    print(f"Pre-processing finished in {time.time() - start:.0f} s")
    return df


CRUDE_WORDS = ("*", "rape", "sh*t", "f*ck", "piece of s", "p*ss")


def pick_demo_samples(test_part, n=10):
    """Pick n REAL and n FAKE test-set articles for the demo drop-down.
    Titles with profanity are skipped so the list is suitable for a classroom demo."""
    ok = ~test_part["title"].str.lower().apply(lambda t: any(w in t for w in CRUDE_WORDS))
    ok &= test_part["text"].str.len().between(400, 4000)
    part = test_part[ok]
    samples = pd.concat([part[part["label"] == lab].sample(n=n, random_state=RANDOM_STATE) for lab in (0, 1)])
    samples = samples.assign(true_label=samples["label"].map(LABELS))
    return samples[["title", "text", "true_label"]]


# ----------------------------------------------------------------------------
# Graph helpers
# ----------------------------------------------------------------------------
TEAL = "#04617B"
PALETTE = ["#04617B", "#2E86AB", "#7FB9CC", "#F2A541", "#B0413E"]


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(5, 4.3), dpi=150)
    ax.imshow(cm, cmap="Blues")
    labels = ["REAL", "FAKE"]
    ax.set_xticks([0, 1], labels=[f"Predicted\n{l}" for l in labels])
    ax.set_yticks([0, 1], labels=[f"Actual\n{l}" for l in labels])
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j] / total:.1%})", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_all_confusions(cms, path):
    fig, axes = plt.subplots(1, len(cms), figsize=(4 * len(cms), 3.9), dpi=130)
    for ax, (name, cm) in zip(axes, cms.items()):
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], labels=["Pred REAL", "Pred FAKE"], fontsize=8)
        ax.set_yticks([0, 1], labels=["Actual REAL", "Actual FAKE"], fontsize=8)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=11, fontweight="bold",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_title(name, fontsize=10)
    fig.suptitle("Confusion matrices on the test set (positive class = FAKE)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_metric_comparison(test_df, path):
    metrics = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]
    x = np.arange(len(test_df))
    width = 0.2
    fig, ax = plt.subplots(figsize=(11, 5), dpi=150)
    for k, m in enumerate(metrics):
        vals = test_df[m].values * 100
        bars = ax.bar(x + (k - 1.5) * width, vals, width, label=m, color=PALETTE[k])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, labels=test_df["Model"].values)
    low = max(0, np.floor(test_df[metrics].values.min() * 100) - 5)
    ax.set_ylim(low, 100.8)
    ax.set_ylabel("Score (%) on test set")
    ax.set_title("Comparison of the five classifiers on the held-out test set")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_cv_comparison(cv_df, path):
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    means = cv_df["CV F1 macro (mean)"].values * 100
    stds = cv_df["CV F1 macro (std)"].values * 100
    colors = [TEAL if b else "#9DBFCC" for b in cv_df["Selected"].values]
    bars = ax.bar(cv_df["Model"], means, yerr=stds, capsize=5, color=colors)
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylim(max(0, np.floor(means.min()) - 5), 100.8)
    ax.set_ylabel("Macro F1-score (%)")
    ax.set_title("5-fold cross-validation on the training set (mean ± std); dark bar = selected model")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_top_terms(vectorizer, model, path, n=15):
    """For linear models: the terms that push most strongly towards FAKE / REAL."""
    if not hasattr(model, "coef_"):
        return None
    coefs = model.coef_.ravel()
    terms = np.array(vectorizer.get_feature_names_out())
    top_fake = np.argsort(coefs)[-n:][::-1]
    top_real = np.argsort(coefs)[:n]
    table = pd.DataFrame({
        "Top FAKE-indicating terms": terms[top_fake], "weight (FAKE)": coefs[top_fake].round(3),
        "Top REAL-indicating terms": terms[top_real], "weight (REAL)": coefs[top_real].round(3)})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=150)
    axes[0].barh(terms[top_fake][::-1], coefs[top_fake][::-1], color="#B0413E")
    axes[0].set_title("Terms pushing towards FAKE")
    axes[1].barh(terms[top_real][::-1], -coefs[top_real][::-1], color="#3C7D3A")
    axes[1].set_title("Terms pushing towards REAL")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("|model weight|")
    fig.suptitle("Most influential stemmed terms of the selected model (learned from the ISOT dataset)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return table


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train and compare fake news classifiers.")
    parser.add_argument("--rebuild", action="store_true", help="redo text pre-processing even if cached")
    args = parser.parse_args()

    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    ensure_nltk_resources()

    print("=" * 70)
    print("STEP 1-2: Loading the dataset and checking data quality")
    print("=" * 70)
    df, raw_fake, raw_real = load_dataset()
    df, summary = check_and_clean(df, raw_fake, raw_real)
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print("\n" + "=" * 70)
    print("STEP 3: Text pre-processing")
    print("=" * 70)
    df = preprocess_all(df, rebuild=args.rebuild)
    empty_after = df["clean"].str.strip() == ""
    summary["empty_after_preprocessing_removed"] = int(empty_after.sum())
    df = df[~empty_after].reset_index(drop=True)
    summary["final_records"] = int(len(df))
    summary["final_fake"] = int((df["label"] == 1).sum())
    summary["final_real"] = int((df["label"] == 0).sum())
    print(f"  Final dataset: {len(df):,} articles "
          f"({summary['final_fake']:,} FAKE, {summary['final_real']:,} REAL)")

    print("\n" + "=" * 70)
    print("STEP 4: Stratified 80/20 train-test split")
    print("=" * 70)
    idx_train, idx_test = train_test_split(df.index.values, test_size=TEST_SIZE, stratify=df["label"],
                                           random_state=RANDOM_STATE)
    # .to_numpy(dtype=object) gives a plain NumPy array of strings (works with pandas 2 and 3)
    X_train = df.loc[idx_train, "clean"].to_numpy(dtype=object)
    y_train = df.loc[idx_train, "label"].to_numpy(dtype=int)
    X_test = df.loc[idx_test, "clean"].to_numpy(dtype=object)
    y_test = df.loc[idx_test, "label"].to_numpy(dtype=int)
    summary["train_size"], summary["test_size"] = int(len(X_train)), int(len(X_test))
    print(f"  Training set: {len(X_train):,}   Test set: {len(X_test):,}")

    # A few untouched test-set articles for the demo in the web app
    pick_demo_samples(df.loc[idx_test]).to_csv(RESULTS_DIR / "test_samples.csv", index=False)

    print("\n" + "=" * 70)
    print("STEP 5: 5-fold stratified cross-validation on the training set")
    print("        (TF-IDF is fitted inside each training fold - no leakage)")
    print("=" * 70)
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"accuracy": "accuracy", "precision": "precision_macro",
               "recall": "recall_macro", "f1": "f1_macro"}
    cv_rows = []
    for name, model in make_models().items():
        start = time.time()
        pipe = Pipeline([("tfidf", TfidfVectorizer(**TFIDF_PARAMS)), ("clf", model)])
        scores = cross_validate(pipe, X_train, y_train, cv=skf, scoring=scoring, n_jobs=1)
        row = {"Model": name,
               "CV Accuracy (mean)": scores["test_accuracy"].mean(),
               "CV Precision macro (mean)": scores["test_precision"].mean(),
               "CV Recall macro (mean)": scores["test_recall"].mean(),
               "CV F1 macro (mean)": scores["test_f1"].mean(),
               "CV F1 macro (std)": scores["test_f1"].std(),
               "CV time (s)": round(time.time() - start, 1)}
        cv_rows.append(row)
        print(f"  {name:<25} macro F1 = {row['CV F1 macro (mean)']:.4f} "
              f"± {row['CV F1 macro (std)']:.4f}   ({row['CV time (s)']} s)")
    cv_df = pd.DataFrame(cv_rows)

    print("\n" + "=" * 70)
    print("STEP 6: Selecting the best model by mean CV macro F1-score")
    print("=" * 70)
    best_name = cv_df.sort_values("CV F1 macro (mean)", ascending=False).iloc[0]["Model"]
    cv_df["Selected"] = cv_df["Model"] == best_name
    cv_df.to_csv(RESULTS_DIR / "cv_results.csv", index=False)
    plot_cv_comparison(cv_df, RESULTS_DIR / "cv_comparison.png")
    print(f"  Selected model: {best_name}")

    print("\n" + "=" * 70)
    print("STEP 7: Final training on the full training set and ONE evaluation on the test set")
    print("=" * 70)
    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    Xtr = vectorizer.fit_transform(X_train)   # fit ONLY on training data
    Xte = vectorizer.transform(X_test)        # transform test data with the fitted vectorizer
    print(f"  TF-IDF vocabulary size: {len(vectorizer.vocabulary_):,} terms")

    test_rows, cms, fitted = [], {}, {}
    for name, model in make_models().items():
        start = time.time()
        model.fit(Xtr, y_train)
        train_time = time.time() - start
        pred = model.predict(Xte)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        cms[name], fitted[name] = cm, model
        test_rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision (macro)": precision_score(y_test, pred, average="macro"),
            "Recall (macro)": recall_score(y_test, pred, average="macro"),
            "F1 (macro)": f1_score(y_test, pred, average="macro"),
            "Precision (FAKE)": precision_score(y_test, pred, pos_label=1),
            "Recall (FAKE)": recall_score(y_test, pred, pos_label=1),
            "F1 (FAKE)": f1_score(y_test, pred, pos_label=1),
            "TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
            "Training time (s)": round(train_time, 2),
            "Selected": name == best_name,
        })
        print(f"  {name:<25} accuracy = {test_rows[-1]['Accuracy']:.4f}   "
              f"macro F1 = {test_rows[-1]['F1 (macro)']:.4f}")
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(RESULTS_DIR / "test_results.csv", index=False)

    best_model = fitted[best_name]
    best_pred = best_model.predict(Xte)
    report = classification_report(y_test, best_pred, target_names=["REAL", "FAKE"], digits=4)
    (RESULTS_DIR / "classification_report_best.txt").write_text(
        f"Selected model: {best_name}\nTest set size: {len(y_test)}\n\n{report}")
    print("\n" + report)

    plot_confusion(cms[best_name], f"Confusion matrix - {best_name} (test set)",
                   RESULTS_DIR / "confusion_matrix_best.png")
    plot_all_confusions(cms, RESULTS_DIR / "confusion_matrices_all.png")
    plot_metric_comparison(test_df, RESULTS_DIR / "model_comparison.png")
    top = plot_top_terms(vectorizer, best_model, RESULTS_DIR / "top_terms.png")
    if top is not None:
        top.to_csv(RESULTS_DIR / "top_terms.csv", index=False)

    print("=" * 70)
    print("STEP 8: Saving the TF-IDF vectorizer and the selected model")
    print("=" * 70)
    vectorizer.stop_words_ = None  # not needed for prediction; keeps the file small
    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.joblib", compress=3)
    joblib.dump(best_model, MODEL_DIR / "best_model.joblib", compress=3)
    best_row = test_df[test_df["Model"] == best_name].iloc[0]
    info = {
        "selected_model": best_name,
        "selection_rule": "highest mean 5-fold CV macro F1-score on the training set",
        "has_predict_proba": hasattr(best_model, "predict_proba"),
        "label_mapping": LABELS,
        "test_metrics": {k: (float(v) if isinstance(v, (float, np.floating)) else int(v))
                         for k, v in best_row.items()
                         if k not in ("Model", "Selected")},
        "cv_metrics": {k: float(v) for k, v in cv_df[cv_df["Model"] == best_name].iloc[0].items()
                       if k not in ("Model", "Selected")},
        "dataset": summary,
        "tfidf_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in TFIDF_PARAMS.items()},
        "random_state": RANDOM_STATE,
        "trained_on": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    (MODEL_DIR / "model_info.json").write_text(json.dumps(info, indent=2))
    (RESULTS_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  Saved: {MODEL_DIR / 'tfidf_vectorizer.joblib'}")
    print(f"  Saved: {MODEL_DIR / 'best_model.joblib'}")
    print(f"  Saved: {MODEL_DIR / 'model_info.json'}")
    print(f"  Results, tables and graphs: {RESULTS_DIR}")
    print("\nDone. Start the web app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
