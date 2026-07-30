from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
DEFAULT_DATASET = ROOT / "test_data.csv"

MODEL_FILES = {
    "Logistic Regression": MODEL_DIR / "logistic_regression.pkl",
    "Decision Tree": MODEL_DIR / "decision_tree.pkl",
    "kNN": MODEL_DIR / "knn.pkl",
    "Naive Bayes": MODEL_DIR / "naive_bayes.pkl",
    "Random Forest (Ensemble)": MODEL_DIR / "random_forest_ensemble.pkl",
}


def encode_target(series):
    labels = sorted(series.astype(str).unique())
    if len(labels) == 2:
        mapping = {labels[0]: 0, labels[1]: 1}
        return series.astype(str).map(mapping), mapping
    return series, None


def load_data(uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    if DEFAULT_DATASET.exists():
        return pd.read_csv(DEFAULT_DATASET)
    raise FileNotFoundError("No dataset found. Please upload a CSV file.")


st.set_page_config(page_title="ML Classification Demo", layout="wide")
st.title("Machine Learning Classification App")
st.write("Upload a CSV file with the same feature columns as the built-in breast cancer dataset and evaluate a chosen classifier.")

with st.sidebar:
    st.header("Input")
    uploaded_file = st.file_uploader("Upload test CSV", type=["csv"])
    target_column = st.text_input("Target column", value="target")
    selected_model = st.selectbox("Select model", list(MODEL_FILES.keys()))

try:
    df = load_data(uploaded_file)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

if target_column not in df.columns:
    st.error(f"Target column '{target_column}' was not found in the uploaded dataset.")
    st.stop()

feature_columns = [col for col in df.columns if col != target_column]
if len(feature_columns) < 2:
    st.error("The uploaded dataset must contain at least two feature columns.")
    st.stop()

st.subheader("Dataset preview")
st.dataframe(df.head(), use_container_width=True)

X = df[feature_columns]
y_true = df[target_column]
y_encoded, mapping = encode_target(y_true)

if not (set(y_encoded.unique()) <= {0, 1}):
    st.error("The target column must contain exactly two classes for AUC-based evaluation.")
    st.stop()

model_path = MODEL_FILES[selected_model]
if not model_path.exists():
    st.error(f"Model file not found: {model_path}")
    st.stop()

model = joblib.load(model_path)
predictions = model.predict(X)
proba = model.predict_proba(X)[:, 1]

accuracy = (predictions == y_encoded).mean()
st.metric("Rows loaded", len(df))
st.metric("Selected model", selected_model)
st.metric("Accuracy", f"{accuracy:.4f}")

from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score

metrics = {
    "Accuracy": round(accuracy_score(y_encoded, predictions), 4),
    "AUC": round(roc_auc_score(y_encoded, proba), 4),
    "Precision": round(precision_score(y_encoded, predictions, zero_division=0), 4),
    "Recall": round(recall_score(y_encoded, predictions, zero_division=0), 4),
    "F1": round(f1_score(y_encoded, predictions, zero_division=0), 4),
    "MCC": round(matthews_corrcoef(y_encoded, predictions), 4),
}

st.subheader("Evaluation metrics")
st.dataframe(pd.DataFrame(metrics, index=[0]))

st.subheader("Confusion matrix")
cm = confusion_matrix(y_encoded, predictions)
fig, ax = plt.subplots(figsize=(4, 3))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=[0, 1], yticklabels=[0, 1], ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

st.subheader("Classification report")
st.text(classification_report(y_encoded, predictions, target_names=["Class 0", "Class 1"]))
