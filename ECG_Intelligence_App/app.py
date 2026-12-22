import io, os, warnings, json, hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from scipy.signal import butter, filtfilt, savgol_filter
from scipy.stats import skew, kurtosis
import pywt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
import joblib

warnings.filterwarnings("ignore")

# ----------------------------- Project constants -----------------------------
N = 187
FS = 125
CLASS_NAMES = [
    "Normal (N)",
    "Supraventricular premature (S)",
    "Premature ventricular contraction (V)",
    "Fusion of ventricular and normal beat (F)",
    "Unclassifiable beat (Q)",
]
DATA_DIR = Path(os.environ.get("ECG_DATA_DIR", Path(__file__).parent / "data"))
MODEL_DIR = Path(__file__).parent / "saved_models"
MODEL_DIR.mkdir(exist_ok=True)


# ----------------------------- Notebook pipeline -----------------------------
B, A = butter(4, 40 / (FS / 2), btype="low")

def clean_signal(X):
    """Notebook-compatible cleaning: clipping, baseline removal, denoising, per-beat normalization."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.shape[1] != N:
        raise ValueError(f"Expected exactly {N} samples per heartbeat; received {X.shape[1]}.")
    if X.max() <= 1.5:
        X = np.clip(X, 0.0, 1.0)
    nz = X != 0
    valid_len = np.where(nz.any(1), N - np.argmax(nz[:, ::-1], axis=1), N)
    valid_len = np.maximum(valid_len, 2)
    mask = np.arange(N)[None, :] < valid_len[:, None]
    t = np.arange(N)[None, :] / np.maximum(valid_len[:, None] - 1, 1)
    x0 = X[:, [0]]
    xe = X[np.arange(len(X)), valid_len - 1][:, None]
    X = (X - (x0 + (xe - x0) * np.clip(t, 0, 1))) * mask
    X = filtfilt(B, A, X, axis=1)
    X = savgol_filter(X, window_length=7, polyorder=3, axis=1) * mask
    mn = np.where(mask, X, np.inf).min(1, keepdims=True)
    mx = np.where(mask, X, -np.inf).max(1, keepdims=True)
    X = np.where(mask, (X - mn) / np.maximum(mx - mn, 1e-8), 0.0)
    return X, valid_len

def extract_features(Xc, valid_len):
    feats = [Xc]
    for coeff in pywt.wavedec(Xc, "db4", level=4, axis=1):
        feats.extend([
            coeff.mean(1, keepdims=True), coeff.std(1, keepdims=True),
            coeff.min(1, keepdims=True), coeff.max(1, keepdims=True),
            (coeff ** 2).sum(1, keepdims=True)
        ])
    mag = np.abs(np.fft.rfft(Xc, axis=1))
    feats += [(band ** 2).sum(1, keepdims=True) for band in np.array_split(mag, 6, axis=1)]
    feats += [
        Xc.mean(1, keepdims=True), Xc.std(1, keepdims=True),
        skew(Xc, axis=1)[:, None], kurtosis(Xc, axis=1)[:, None],
        Xc.argmax(1)[:, None], valid_len[:, None]
    ]
    return np.nan_to_num(np.hstack(feats), nan=0.0, posinf=0.0, neginf=0.0)

def make_model(name, p):
    if name == "Logistic Regression":
        return LogisticRegression(C=p["C"], max_iter=p["max_iter"], class_weight="balanced")
    if name == "Decision Tree":
        return DecisionTreeClassifier(
            criterion=p["criterion"], max_depth=p["max_depth"] or None,
            min_samples_split=p["min_samples_split"], class_weight="balanced", random_state=42
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"] or None,
            min_samples_leaf=p["min_samples_leaf"], class_weight="balanced",
            n_jobs=-1, random_state=42
        )
    if name == "MLP (sklearn)":
        hidden = tuple(int(x.strip()) for x in p["hidden_layers"].split(",") if x.strip())
        if not hidden or any(x < 1 for x in hidden):
            raise ValueError("Hidden layers must be comma-separated positive integers, e.g. 128,64.")
        return MLPClassifier(
            hidden_layer_sizes=hidden, activation=p["activation"],
            learning_rate_init=p["learning_rate"], max_iter=p["max_iter"],
            early_stopping=True, random_state=42
        )
    if name == "KNN":
        return KNeighborsClassifier(
            n_neighbors=p["n_neighbors"], weights=p["weights"], metric=p["metric"], n_jobs=-1
        )
    if name == "SVM (RBF)":
        return SVC(C=p["C"], gamma=p["gamma"], class_weight="balanced", probability=True)
    if name == "Naive Bayes":
        return GaussianNB(var_smoothing=p["var_smoothing"])
    if name == "XGBoost":
        try:
            from xgboost import XGBClassifier
        except ImportError as e:
            raise RuntimeError("XGBoost is optional. Install it with: pip install xgboost") from e
        return XGBClassifier(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"],
            learning_rate=p["learning_rate"], n_jobs=-1, eval_metric="mlogloss",
            objective="multi:softprob", num_class=5, random_state=42
        )
    raise ValueError("Unknown algorithm.")

def read_dataset():
    train_path = DATA_DIR / "mitbih_train.csv"
    test_path = DATA_DIR / "mitbih_test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Dataset files not found. Put mitbih_train.csv and mitbih_test.csv in: {DATA_DIR}"
        )
    train = pd.read_csv(train_path, header=None)
    test = pd.read_csv(test_path, header=None)
    if train.shape[1] != N + 1 or test.shape[1] != N + 1:
        raise ValueError("MIT-BIH files must contain 187 signal columns + 1 label column (188 total).")
    return train, test

def prepare_data():
    tr, te = read_dataset()
    for d in (tr, te):
        d.replace([np.inf, -np.inf], np.nan, inplace=True)
    tr.dropna(subset=[N], inplace=True)
    te.dropna(subset=[N], inplace=True)
    imputer = SimpleImputer(strategy="median").fit(tr.iloc[:, :N])
    tr.iloc[:, :N] = imputer.transform(tr.iloc[:, :N])
    te.iloc[:, :N] = imputer.transform(te.iloc[:, :N])
    tr[N] = tr[N].astype(int)
    te[N] = te[N].astype(int)
    tr.drop_duplicates(inplace=True)
    te.drop_duplicates(inplace=True)
    train_keys = set(map(tuple, tr.iloc[:, :N].round(6).values))
    keep = np.array([tuple(row) not in train_keys for row in te.iloc[:, :N].round(6).values])
    te = te.iloc[keep].copy()
    X_train = tr.iloc[:, :N].to_numpy(float)
    y_train = tr[N].to_numpy(int)
    X_test = te.iloc[:, :N].to_numpy(float)
    y_test = te[N].to_numpy(int)
    valid = X_train.std(1) >= 1e-6
    X_train, y_train = X_train[valid], y_train[valid]
    return X_train, y_train, X_test, y_test

def train_and_evaluate(name, params):
    X, y, X_test, y_test = prepare_data()
    idx_train, idx_val = train_test_split(
        np.arange(len(y)), test_size=0.15, stratify=y, random_state=42
    )
    X_fit, y_fit = X[idx_train], y[idx_train]
    X_val, y_val = X[idx_val], y[idx_val]

    # Match the notebook: clean first, then extract wavelet/FFT/statistical features.
    Xc_fit, L_fit = clean_signal(X_fit)
    Xc_val, L_val = clean_signal(X_val)
    Xc_test, L_test = clean_signal(X_test)
    F_fit = extract_features(Xc_fit, L_fit)
    F_val = extract_features(Xc_val, L_val)
    F_test = extract_features(Xc_test, L_test)

    # All fitted transforms use training data only.
    vt = VarianceThreshold(1e-8).fit(F_fit)
    F_fit = vt.transform(F_fit)
    F_val = vt.transform(F_val)
    F_test = vt.transform(F_test)
    scaler = StandardScaler().fit(F_fit)
    F_fit, F_val, F_test = scaler.transform(F_fit), scaler.transform(F_val), scaler.transform(F_test)
    pca = PCA(n_components=0.99, random_state=42).fit(F_fit)
    Z_fit, Z_val, Z_test = pca.transform(F_fit), pca.transform(F_val), pca.transform(F_test)

    # Notebook balances training only; SMOTE/under-sampling are used when installed.
    y_fit_bal = y_fit.copy()
    Z_fit_bal = Z_fit
    try:
        from imblearn.under_sampling import RandomUnderSampler
        from imblearn.over_sampling import SMOTE
        target = 10000
        counts = np.bincount(y_fit_bal, minlength=5)
        under = {c: target for c in range(5) if counts[c] > target}
        if under:
            Z_fit_bal, y_fit_bal = RandomUnderSampler(
                sampling_strategy=under, random_state=42
            ).fit_resample(Z_fit_bal, y_fit_bal)
        counts = np.bincount(y_fit_bal, minlength=5)
        over = {c: target for c in range(5) if counts[c] < target}
        if over:
            Z_fit_bal, y_fit_bal = SMOTE(
                sampling_strategy=over, random_state=42
            ).fit_resample(Z_fit_bal, y_fit_bal)
    except ImportError:
        pass

    # Notebook caps KNN and SVM at 20k stratified rows for practical runtime.
    if name in ("KNN", "SVM (RBF)") and len(Z_fit_bal) > 20000:
        Z_fit_bal, _, y_fit_bal, _ = train_test_split(
            Z_fit_bal, y_fit_bal, train_size=20000, stratify=y_fit_bal, random_state=42
        )
    model = make_model(name, params)
    if name == "XGBoost":
        counts = pd.Series(y_fit_bal).value_counts()
        weights = pd.Series(y_fit_bal).map(
            len(y_fit_bal) / (len(np.unique(y_fit_bal)) * counts)
        ).to_numpy()
        model.fit(Z_fit_bal, y_fit_bal, sample_weight=weights)
    else:
        model.fit(Z_fit_bal, y_fit_bal)

    val_pred = model.predict(Z_val)
    test_pred = model.predict(Z_test)
    metrics = {
        "validation": {
            "accuracy": accuracy_score(y_val, val_pred),
            "precision_macro": precision_score(y_val, val_pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_val, val_pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y_val, val_pred, average="macro", zero_division=0),
            "confusion_matrix": confusion_matrix(y_val, val_pred, labels=[0,1,2,3,4]),
            "y_true": y_val, "y_pred": val_pred
        },
        "test": {
            "accuracy": accuracy_score(y_test, test_pred),
            "precision_macro": precision_score(y_test, test_pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_test, test_pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y_test, test_pred, average="macro", zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, test_pred, labels=[0,1,2,3,4]),
            "y_true": y_test, "y_pred": test_pred
        }
    }
    bundle = {
        "model": model, "vt": vt, "scaler": scaler, "pca": pca,
        "algorithm": name, "parameters": params,
        "normal_reference": build_normal_reference(Xc_fit, L_fit, y_fit)
    }
    return bundle, metrics

# XAI logic adapted from notebook section 16.
FEAT_NAMES = ["R position (ms)", "R amplitude", "QRS width (ms)",
              "pre-QRS peak (P-wave proxy)", "post-QRS peak (T-wave proxy)",
              "post-QRS minimum (S / inverted T)", "beat length (ms)"]

def clinical_features(Xc, lengths):
    rows = []
    for x, length in zip(Xc, lengths):
        x = x[:length]
        r = int(x.argmax())
        lo, hi = r, r
        while lo > 0 and x[lo - 1] > 0.5: lo -= 1
        while hi < length - 1 and x[hi + 1] > 0.5: hi += 1
        pre = x[:lo].max() if lo > 2 else 0.0
        post = x[hi + 5:] if hi + 5 < length else np.array([0.0])
        rows.append([r * (1000 / FS), x[r], (hi - lo + 1) * (1000 / FS),
                     pre, post.max(), post.min(), length * (1000 / FS)])
    return np.asarray(rows)

def build_normal_reference(Xc, lengths, y):
    c = clinical_features(Xc, lengths)
    normal = c[y == 0]
    if len(normal) == 0:
        return {"mean": np.zeros(len(FEAT_NAMES)), "std": np.ones(len(FEAT_NAMES))}
    mean = normal.mean(0)
    std = np.maximum(normal.std(0), 0.05 * np.abs(mean) + 1e-6)
    return {"mean": mean, "std": std}

def explain_prediction(bundle, beat, pred_class):
    Xc, lengths = clean_signal(beat.reshape(1, -1))
    c = clinical_features(Xc, lengths)[0]
    ref = bundle["normal_reference"]
    z = (c - ref["mean"]) / ref["std"]
    details = []
    for feature, value, score in zip(FEAT_NAMES, c, z):
        if abs(score) >= 2.0:
            details.append({
                "feature": feature, "value": float(value),
                "direction": "higher" if score > 0 else "lower",
                "deviation": float(abs(score))
            })
    if not details:
        details.append({"feature": "Measured morphology", "value": None,
                        "direction": "within the reference range", "deviation": 0.0})
    return details

def transform_new_beat(bundle, beat):
    Xc, lengths = clean_signal(np.asarray(beat, dtype=float).reshape(1, N))
    features = extract_features(Xc, lengths)
    features = bundle["vt"].transform(features)
    features = bundle["scaler"].transform(features)
    Z = bundle["pca"].transform(features)
    return Xc, lengths, Z

def predict_beat(bundle, beat):
    Xc, lengths, Z = transform_new_beat(bundle, beat)
    probabilities = bundle["model"].predict_proba(Z)[0]
    pred = int(np.argmax(probabilities))
    return pred, probabilities, Xc[0], int(lengths[0])

def occlusion_importance(bundle, beat, target, win=12, step=3):
    Xc, lengths, Z = transform_new_beat(bundle, beat)
    length = int(lengths[0])
    starts = list(range(0, max(length - win + 1, 1), step))
    if not starts:
        starts = [0]
    batch = np.repeat(Xc, len(starts), axis=0)
    for i, start in enumerate(starts):
        end = min(start + win, length)
        batch[i, start:end] = np.linspace(Xc[0, start], Xc[0, end - 1], end - start)
    features = extract_features(batch, np.full(len(starts), length))
    features = bundle["pca"].transform(bundle["scaler"].transform(bundle["vt"].transform(features)))
    base = bundle["model"].predict_proba(Z)[0, target]
    drops = base - bundle["model"].predict_proba(features)[:, target]
    importance = np.zeros(length)
    counts = np.zeros(length)
    for start, drop in zip(starts, drops):
        end = min(start + win, length)
        importance[start:end] += drop
        counts[start:end] += 1
    return importance / np.maximum(counts, 1), Xc[0], length

# ----------------------------- Image digitization -----------------------------
def digitize_ecg_image(image, threshold=75, x0=0, x1=100, y0=0, y1=100):
    """Digitize one cropped heartbeat from a chart image into 187 samples.
    Dark trace pixels are detected; the user must crop to one beat and exclude labels/axes.
    """
    arr = np.asarray(image.convert("RGB"))
    h, w, _ = arr.shape
    xa, xb = int(w*x0/100), int(w*x1/100)
    ya, yb = int(h*y0/100), int(h*y1/100)
    if xb - xa < 20 or yb - ya < 20:
        raise ValueError("The selected image crop is too small.")
    crop = arr[ya:yb, xa:xb]
    gray = np.asarray(Image.fromarray(crop).convert("L"))
    # Keep dark ink; the default threshold rejects most light ECG grid lines.
    mask = gray < int(threshold)
    # Remove isolated noise and use a robust central trace location in each column.
    ys = np.full(mask.shape[1], np.nan)
    for col in range(mask.shape[1]):
        rows = np.flatnonzero(mask[:, col])
        if len(rows):
            # Reject extreme full-height artifacts such as chart borders.
            if len(rows) < mask.shape[0] * 0.65:
                ys[col] = np.median(rows)
    valid = np.flatnonzero(np.isfinite(ys))
    if len(valid) < max(12, mask.shape[1] * 0.08):
        raise ValueError("Could not detect a continuous dark ECG trace. Adjust crop/threshold or use a clearer image.")
    # Interpolate missing columns, smooth slight pixel jitter, reverse vertical image coordinates.
    x = np.arange(len(ys))
    ys = np.interp(x, valid, ys[valid])
    ys = pd.Series(ys).rolling(7, center=True, min_periods=1).median().to_numpy()
    signal = (ys.max() - ys)  # upward deflection -> larger value
    signal = (signal - signal.min()) / max(signal.max() - signal.min(), 1e-8)
    positions = np.linspace(0, len(signal)-1, N)
    beat = np.interp(positions, np.arange(len(signal)), signal)
    if np.std(beat) < 1e-4:
        raise ValueError("Extracted signal is nearly flat. Re-crop around one heartbeat.")
    return beat, crop

# ----------------------------- PDF report -----------------------------
def make_pdf_report(upload_name, algorithm, params, pred, probs, metrics, xai, beat, input_kind):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
    from reportlab.lib.enums import TA_CENTER
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=17*mm, leftMargin=17*mm, topMargin=15*mm, bottomMargin=15*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="RedTitle", parent=styles["Title"], textColor=colors.HexColor("#d93648"), alignment=TA_CENTER))
    story = [Paragraph("ECG INTELLIGENCE", styles["RedTitle"]),
             Paragraph("ECG heartbeat classification report — educational use only", styles["Normal"]),
             Spacer(1, 8*mm),
             Paragraph(f"<b>Input file:</b> {upload_name}", styles["Normal"]),
             Paragraph(f"<b>Input type:</b> {input_kind}", styles["Normal"]),
             Paragraph(f"<b>Algorithm:</b> {algorithm}", styles["Normal"]),
             Paragraph(f"<b>Predicted class:</b> {CLASS_NAMES[pred]}", styles["Normal"]),
             Paragraph(f"<b>Parameters:</b> {json.dumps(params, ensure_ascii=False)}", styles["Normal"]),
             Spacer(1, 5*mm)]
    fig, ax = plt.subplots(figsize=(7, 2.2))
    ax.plot(np.arange(N)/FS, beat, color="#df4050", linewidth=1.5)
    ax.set_xlabel("Time (seconds)"); ax.set_ylabel("Normalized amplitude"); ax.grid(alpha=.2)
    img_buf = io.BytesIO(); fig.savefig(img_buf, format="png", dpi=140, bbox_inches="tight"); plt.close(fig); img_buf.seek(0)
    story += [RLImage(img_buf, width=165*mm, height=52*mm), Spacer(1, 4*mm)]
    data = [["Metric", "Validation", "Official test"]]
    for key, label in [("accuracy","Accuracy"),("precision_macro","Precision (macro)"),("recall_macro","Recall (macro)"),("f1_macro","F1-score (macro)")]:
        data.append([label, f"{metrics['validation'][key]:.4f}", f"{metrics['test'][key]:.4f}"])
    table = Table(data, colWidths=[65*mm, 48*mm, 48*mm])
    table.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#fdebed")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.HexColor("#a52b3b")),
        ("GRID",(0,0),(-1,-1),.4,colors.HexColor("#e8c9cd")),
        ("PADDING",(0,0),(-1,-1),7), ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold")
    ]))
    story += [table, Spacer(1, 5*mm), Paragraph("<b>Explainability notes (reference comparison)</b>", styles["Heading2"])]
    for item in xai:
        if item["value"] is None:
            story.append(Paragraph("Measured morphology: within the reference range.", styles["Normal"]))
        else:
            story.append(Paragraph(
                f"{item['feature']}: {item['value']:.3f} — {item['direction']} than normal reference "
                f"({item['deviation']:.1f} standard deviations).", styles["Normal"]))
    story += [Spacer(1, 5*mm), Paragraph(
        "Important: This software is an academic research prototype, not a medical device. "
        "The image digitization step approximates a plotted trace and may introduce error. "
        "Do not use this output for diagnosis or treatment.", styles["Italic"])]
    doc.build(story)
    buf.seek(0)
    return buf.getvalue()

# ----------------------------- Streamlit UI -----------------------------
st.set_page_config(page_title="ECG Intelligence", page_icon="❤️", layout="wide")

# Load the project's best pre-trained model on the first app visit.
# Users can still select any algorithm and train it with custom parameters.
DEFAULT_MODEL_PATH = MODEL_DIR / "727eefe1bdd9.joblib"
if "bundle" not in st.session_state and DEFAULT_MODEL_PATH.exists():
    try:
        st.session_state["bundle"] = joblib.load(DEFAULT_MODEL_PATH)
        st.session_state["model_key"] = DEFAULT_MODEL_PATH.stem
    except Exception as exc:
        st.session_state["default_model_load_error"] = str(exc)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:Manrope,Arial,sans-serif}
.stApp{background:linear-gradient(#fffafa,#ffffff 42%);color:#25313b}
section[data-testid="stSidebar"]{background:#fff2f3;border-right:1px solid #f3dfe1}
h1,h2,h3{color:#26343d}
div[data-testid="stMetric"]{background:#fff;border:1px solid #f3dfe1;padding:14px;border-radius:14px}
.stButton>button,.stDownloadButton>button{background:#e94150;color:white;border:0;border-radius:10px;font-weight:700}
.stButton>button:hover,.stDownloadButton>button:hover{background:#c92f40;color:white}
div[data-testid="stTabs"] button[aria-selected="true"]{color:#d93648}
.ecg-note{background:#fff1f2;border:1px solid #f6d5d9;padding:12px 15px;border-radius:12px}
.small-muted{color:#8a969d;font-size:12px}
</style>
""", unsafe_allow_html=True)

st.title("❤️ ECG Intelligence")
st.caption("Every beat tells a story · Interactive ECG research workspace")
st.markdown('<div class="ecg-note">Academic prototype based on the MIT-BIH heartbeat dataset. It is not a medical diagnostic device.</div>', unsafe_allow_html=True)

ALGORITHMS = [
    "Logistic Regression", "Decision Tree", "Random Forest", "MLP (sklearn)",
    "KNN", "SVM (RBF)", "Naive Bayes", "XGBoost"
]
with st.sidebar:
    st.header("Model configuration")
    algorithm = st.selectbox("Choose an algorithm", ALGORITHMS, index=ALGORITHMS.index("XGBoost"))
    st.caption("Default model: XGBoost (pre-trained). Project evaluation: 95.30% accuracy and 82.76% Macro F1.")
    if "default_model_load_error" in st.session_state:
        st.warning("The pre-trained XGBoost model could not be loaded. Use Train selected model to create a new model.")
    st.caption("Parameters are applied when the model is trained. Select another algorithm or change these values, then train to apply your choices.")
    params = {}
    if algorithm == "Logistic Regression":
        params["C"] = st.number_input("C", 0.001, 1000.0, 1.0, step=0.1)
        params["max_iter"] = st.number_input("Max iterations", 100, 10000, 1000, step=100)
    elif algorithm == "Decision Tree":
        params["criterion"] = st.selectbox("Criterion", ["gini","entropy","log_loss"])
        params["max_depth"] = st.number_input("Max depth (0 = unlimited)", 0, 1000, 0)
        params["min_samples_split"] = st.number_input("Min samples split", 2, 100, 2)
    elif algorithm == "Random Forest":
        params["n_estimators"] = st.number_input("Number of estimators", 10, 1000, 200, step=10)
        params["max_depth"] = st.number_input("Max depth (0 = unlimited)", 0, 1000, 0)
        params["min_samples_leaf"] = st.number_input("Min samples leaf", 1, 100, 1)
    elif algorithm == "MLP (sklearn)":
        params["hidden_layers"] = st.text_input("Hidden layers (comma-separated)", "128,64")
        params["activation"] = st.selectbox("Activation", ["relu","tanh","logistic"])
        params["learning_rate"] = st.number_input("Learning rate", 0.00001, 1.0, 0.001, format="%.5f")
        params["max_iter"] = st.number_input("Max iterations", 10, 1000, 60, step=10)
    elif algorithm == "KNN":
        params["n_neighbors"] = st.number_input("Number of neighbors", 1, 100, 5)
        params["weights"] = st.selectbox("Weights", ["uniform","distance"])
        params["metric"] = st.selectbox("Distance metric", ["minkowski","euclidean","manhattan","chebyshev"])
    elif algorithm == "SVM (RBF)":
        params["C"] = st.number_input("C", 0.001, 1000.0, 1.0, step=0.1)
        params["gamma"] = st.selectbox("Gamma", ["scale","auto"])
    elif algorithm == "Naive Bayes":
        params["var_smoothing"] = st.number_input("Variance smoothing", 1e-12, 1e-3, 1e-9, format="%.1e")
    elif algorithm == "XGBoost":
        params["n_estimators"] = st.number_input("Number of estimators", 10, 1000, 200, step=10)
        params["max_depth"] = st.number_input("Max depth", 1, 30, 6)
        params["learning_rate"] = st.number_input("Learning rate", 0.001, 1.0, 0.3, format="%.3f")
    train_clicked = st.button("Train selected model", use_container_width=True)

if train_clicked:
    with st.spinner(f"Training {algorithm} with the selected parameters..."):
        try:
            bundle, metrics = train_and_evaluate(algorithm, params)
            st.session_state["bundle"] = bundle
            st.session_state["metrics"] = metrics
            st.session_state["model_key"] = hashlib.sha256((algorithm+json.dumps(params,sort_keys=True)).encode()).hexdigest()[:12]
            joblib.dump(bundle, MODEL_DIR / f"{st.session_state['model_key']}.joblib")
            st.success(f"{algorithm} trained and saved.")
        except Exception as exc:
            st.error(f"Training failed: {exc}")

tabs = st.tabs(["01 · AI Diagnosis", "02 · Model Code", "03 · PDF Report"])
with tabs[0]:
    st.subheader("ECG input")
    input_tab = st.radio("Input format", ["Upload ECG image", "Upload digital ECG file"], horizontal=True)
    uploaded = st.file_uploader(
        "Choose an ECG image" if input_tab == "Upload ECG image" else "Choose a CSV file",
        type=["png","jpg","jpeg","bmp","tif","tiff"] if input_tab == "Upload ECG image" else ["csv"]
    )
    beat = None
    input_label = ""
    if uploaded is not None and input_tab == "Upload ECG image":
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded ECG image", use_container_width=True)
        st.warning("For this dataset, crop exactly ONE heartbeat. Exclude axes, labels and surrounding text. Image digitization is an approximation; verify the extracted waveform before prediction.")
        c1,c2,c3 = st.columns(3)
        with c1: x0 = st.slider("Crop left (%)", 0, 90, 10)
        with c2: x1 = st.slider("Crop right (%)", 10, 100, 90)
        with c3: threshold = st.slider("Dark trace threshold", 20, 180, 75)
        c4,c5 = st.columns(2)
        with c4: y0 = st.slider("Crop top (%)", 0, 90, 10)
        with c5: y1 = st.slider("Crop bottom (%)", 10, 100, 90)
        if st.button("Extract waveform from image"):
            try:
                beat, crop = digitize_ecg_image(image, threshold, x0, x1, y0, y1)
                st.session_state["extracted_beat"] = beat
                st.session_state["input_label"] = uploaded.name
                st.session_state["input_kind"] = "ECG image (digitized)"
                st.image(crop, caption="Selected crop used for digitization", use_container_width=True)
                fig, ax = plt.subplots(figsize=(10,2.5)); ax.plot(beat, color="#df4050"); ax.grid(alpha=.2); ax.set_title("Extracted 187-sample waveform")
                st.pyplot(fig); plt.close(fig)
                st.success("Waveform extracted. Review its shape before running prediction.")
            except Exception as exc:
                st.error(f"Image extraction failed: {exc}")
    elif uploaded is not None:
        try:
            df = pd.read_csv(uploaded, header=None)
            arr = df.to_numpy(dtype=float)
            if arr.shape == (1, N):
                beat = arr[0]
            elif arr.shape[1] == N + 1 and arr.shape[0] == 1:
                beat = arr[0, :N]
            elif arr.shape[1] == N:
                row_idx = st.number_input("Heartbeat row (0-based)", 0, len(arr)-1, 0)
                beat = arr[int(row_idx)]
            else:
                st.error(f"CSV shape is {arr.shape}. Expected one row or multiple rows with exactly 187 signal columns.")
            if beat is not None:
                st.session_state["extracted_beat"] = beat
                st.session_state["input_label"] = uploaded.name
                st.session_state["input_kind"] = "Digital ECG CSV"
                st.line_chart(pd.DataFrame({"ECG sample": beat}))
        except Exception as exc:
            st.error(f"Could not read this CSV: {exc}")

    if "extracted_beat" in st.session_state:
        st.markdown("---")
        st.subheader("Run classification")
        if st.button("Analyze ECG", type="primary"):
            if "bundle" not in st.session_state:
                st.error("Train the selected algorithm first using the sidebar.")
            else:
                try:
                    with st.spinner("Processing signal and predicting..."):
                        pred, probs, cleaned, length = predict_beat(st.session_state["bundle"], st.session_state["extracted_beat"])
                        xai = explain_prediction(st.session_state["bundle"], st.session_state["extracted_beat"], pred)
                        importance, wave, wave_len = occlusion_importance(st.session_state["bundle"], st.session_state["extracted_beat"], pred)
                        st.session_state["prediction"] = {
                            "class": pred, "probabilities": probs, "cleaned": cleaned,
                            "xai": xai, "importance": importance, "wave": wave,
                            "input_label": st.session_state.get("input_label","uploaded ECG"),
                            "input_kind": st.session_state.get("input_kind","ECG")
                        }
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")
        if "prediction" in st.session_state:
            result = st.session_state["prediction"]
            st.success(f"Predicted class: {CLASS_NAMES[result['class']]}")
            st.caption("Model probability scores — not calibrated clinical probabilities.")
            st.bar_chart(pd.DataFrame({"Score": result["probabilities"]}, index=CLASS_NAMES))
            fig, ax = plt.subplots(figsize=(10,2.6)); ax.plot(result["cleaned"], color="#df4050"); ax.set_title("Cleaned ECG signal"); ax.grid(alpha=.2); st.pyplot(fig); plt.close(fig)
            st.markdown("**Explainable AI — feature comparison against normal training beats**")
            for item in result["xai"]:
                if item["value"] is None:
                    st.write("Measured morphology: within the reference range.")
                else:
                    st.write(f"- {item['feature']}: {item['value']:.3f}; {item['direction']} than reference ({item['deviation']:.1f} SD)")
           
            # Prepare waveform and importance arrays
            wave = np.asarray(result["wave"]).flatten()
            importance = np.asarray(result["importance"]).flatten()

            # Make sure both arrays have the same length
            if len(importance) == len(wave) - 1:
                importance = np.append(importance, importance[-1])

            elif len(importance) != len(wave):
                n = min(len(wave), len(importance))
                wave = wave[:n]
                importance = importance[:n]

            # Plot waveform with occlusion importance
            fig, ax = plt.subplots(figsize=(10, 2.6))

            ax.plot(
                wave,
                color="#777",
                linewidth=1.4
            )

            ax.scatter(
                np.arange(len(wave)),
                wave,
                c=importance,
                cmap="Reds",
                s=22
            )

            ax.set_title(
                "Occlusion importance (larger positive effect = more influential region)"
            )
            ax.set_xlabel("Sample")
            ax.grid(alpha=0.2)

            st.pyplot(fig)
            plt.close(fig)

with tabs[1]:
    st.subheader("Model implementation")
    st.write("The selected algorithm and its current parameters are shown below. The running app executes the Python training pipeline; this code view is a concise model-definition reference.")
    st.code({
        "Logistic Regression": "LogisticRegression(C=C, max_iter=max_iter, class_weight='balanced')",
        "Decision Tree": "DecisionTreeClassifier(criterion=criterion, max_depth=max_depth, min_samples_split=min_samples_split, class_weight='balanced')",
        "Random Forest": "RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf, class_weight='balanced')",
        "MLP (sklearn)": "MLPClassifier(hidden_layer_sizes=hidden_layers, activation=activation, learning_rate_init=learning_rate, max_iter=max_iter, early_stopping=True)",
        "KNN": "KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, metric=metric)",
        "SVM (RBF)": "SVC(kernel='rbf', C=C, gamma=gamma, class_weight='balanced', probability=True)",
        "Naive Bayes": "GaussianNB(var_smoothing=var_smoothing)",
        "XGBoost": "XGBClassifier(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, objective='multi:softprob')"
    }[algorithm], language="python")
    st.json(params)

with tabs[2]:
    st.subheader("Evaluation and report")
    if "metrics" not in st.session_state:
        st.info("Train an algorithm to calculate validation and official test metrics.")
    else:
        metrics = st.session_state["metrics"]
        mset = st.selectbox("Evaluation split", ["validation","test"])
        m = metrics[mset]
        a,b,c,d = st.columns(4)
        a.metric("Accuracy", f"{m['accuracy']:.4f}")
        b.metric("Precision (macro)", f"{m['precision_macro']:.4f}")
        c.metric("Recall (macro)", f"{m['recall_macro']:.4f}")
        d.metric("F1-score (macro)", f"{m['f1_macro']:.4f}")
        cm = m["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(8,6))
        im = ax.imshow(cm, cmap="Reds")
        ax.set_xticks(range(5), ["N","S","V","F","Q"]); ax.set_yticks(range(5), ["N","S","V","F","Q"])
        ax.set_xlabel("Predicted class"); ax.set_ylabel("Actual class")
        ax.set_title(f"Confusion matrix — {mset}")
        for i in range(5):
            for j in range(5): ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="#333")
        fig.colorbar(im, ax=ax); st.pyplot(fig); plt.close(fig)
        st.dataframe(pd.DataFrame(
            classification_report(m["y_true"],m["y_pred"],labels=[0,1,2,3,4],target_names=CLASS_NAMES,output_dict=True,zero_division=0)
        ).T, use_container_width=True)
        if "prediction" in st.session_state:
            res = st.session_state["prediction"]
            pdf = make_pdf_report(
                res["input_label"], st.session_state["bundle"]["algorithm"],
                st.session_state["bundle"]["parameters"], res["class"],
                res["probabilities"], metrics, res["xai"], res["cleaned"],
                res["input_kind"]
            )
            st.download_button("Generate and download PDF report", pdf, file_name="ECG_Intelligence_Report.pdf", mime="application/pdf")
        else:
            st.caption("Run a prediction to enable a case-specific PDF report.")

st.markdown("---")
st.caption("ECG Intelligence · Academic prototype · MIT-BIH heartbeat classes · Not for clinical diagnosis")
