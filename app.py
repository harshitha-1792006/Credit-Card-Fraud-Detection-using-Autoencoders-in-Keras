from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score
import numpy as np
import pandas as pd
import tensorflow as tf
from flask import Flask, render_template, request, jsonify
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

app = Flask(__name__)
DEFAULT_THRESHOLD = 2.9
FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount"]

model = tf.keras.models.load_model("model.h5", compile=False)
df = pd.read_csv("data/creditcard.csv")
total_rows, fraud_rows, normal_rows = int(len(df)), int((df["Class"] == 1).sum()), int((df["Class"] == 0).sum())
scaler = StandardScaler()
df_proc = df.drop(["Time"], axis=1).copy()
df_proc["Amount"] = scaler.fit_transform(df_proc["Amount"].values.reshape(-1, 1))
_, X_test_df = train_test_split(df_proc, test_size=0.2, random_state=42)
y_test = X_test_df["Class"].values.astype(int)
X_test = X_test_df.drop(["Class"], axis=1).values
test_mse = np.mean(np.power(X_test - model.predict(X_test, batch_size=1024, verbose=0), 2), axis=1)
roc_auc = float(roc_auc_score(y_test, test_mse))

samples = []
for cv, lb in [(0, "Normal"), (1, "Fraud")]:
    for idx, row in df[df["Class"] == cv].sample(n=5, random_state=42).iterrows():
        feat = {f"V{i}": round(float(row[f"V{i}"]), 6) for i in range(1, 29)}
        feat["Amount"] = round(float(row["Amount"]), 2)
        samples.append({"id": int(idx), "true_class": cv, "true_label": lb, "features": feat})

def compute_metrics(t):
    p = (test_mse > t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, p).ravel()
    return {"threshold": float(t), "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn), "precision": round(float(precision_score(y_test, p, zero_division=0)), 4), "recall": round(float(recall_score(y_test, p, zero_division=0)), 4), "f1": round(float(f1_score(y_test, p, zero_division=0)), 4), "roc_auc": round(roc_auc, 4)}

@app.route("/")
def index(): return render_template("index.html")

@app.route("/api/samples")
def get_samples(): return jsonify({"samples": samples})

@app.route("/api/sample-csv")
def get_sample_csv():
    sub = pd.concat([df[df["Class"] == 1].sample(n=25, random_state=7), df[df["Class"] == 0].sample(n=175, random_state=7)]).sample(frac=1, random_state=7)
    return sub.to_csv(index=False), 200, {"Content-Type": "text/csv"}


def build_visualizations():
    fpr, tpr, roc_t = roc_curve(y_test, test_mse)
    roc_idx = np.unique(np.linspace(0, len(fpr)-1, min(160, len(fpr)), dtype=int))
    max_mse = float(np.max(test_mse))
    roc_pts = [{"fpr": round(float(fpr[i]),4), "tpr": round(float(tpr[i]),4), "threshold": round(max_mse if (np.isinf(float(roc_t[i])) or float(roc_t[i])>max_mse) else float(roc_t[i]),4)} for i in roc_idx]
    prec, rec, pr_t = precision_recall_curve(y_test, test_mse)
    pr_auc = round(float(average_precision_score(y_test, test_mse)), 4)
    pr_idx = np.unique(np.linspace(0, len(rec)-1, min(160, len(rec)), dtype=int))
    pr_pts = [{"recall": round(float(rec[i]),4), "precision": round(float(prec[i]),4), "threshold": round(float(pr_t[i]) if i<len(pr_t) else max_mse,4)} for i in pr_idx]
    edges = np.arange(0.0, 10.5, 0.25)
    n_mse = np.clip(test_mse[y_test==0], 0.0, 10.1)
    f_mse = np.clip(test_mse[y_test==1], 0.0, 10.1)
    n_cnt, _ = np.histogram(n_mse, bins=edges)
    f_cnt, _ = np.histogram(f_mse, bins=edges)
    labels = [f"{e:.2f}" if e<10.0 else "10.0+" for e in edges[:-1]]
    n_pct = [round(float(c)/len(n_mse)*100, 3) for c in n_cnt]
    f_pct = [round(float(c)/len(f_mse)*100, 3) for c in f_cnt]
    sweep = [{"threshold": float(t), "precision": round(m["precision"],4), "recall": round(m["recall"],4), "f1": round(m["f1"],4)} for t in np.round(np.arange(0.5, 10.25, 0.25), 2) for m in [compute_metrics(float(t))]]
    return {"roc": roc_pts, "roc_auc": round(roc_auc,4), "pr": pr_pts, "pr_auc": pr_auc, "error_dist": {"labels": labels, "normal_pct": n_pct, "fraud_pct": f_pct, "normal_counts": [int(c) for c in n_cnt], "fraud_counts": [int(c) for c in f_cnt]}, "threshold_sweep": sweep}

VIZ_DATA = build_visualizations()

@app.route("/api/visualizations")
def api_visualizations():
    return jsonify(VIZ_DATA)

@app.route("/api/model-info")
def model_info():
    t = float(request.args.get("threshold", DEFAULT_THRESHOLD))
    return jsonify({"dataset": {"total": total_rows, "normal": normal_rows, "fraud": fraud_rows, "fraud_pct": round(fraud_rows/total_rows*100, 4), "test_size": int(len(y_test))}, "default_threshold": DEFAULT_THRESHOLD, "metrics": compute_metrics(t)})

@app.route("/api/predict", methods=["POST"])
def predict():
    d = request.get_json(force=True)
    f, t = d.get("features", {}), float(d.get("threshold", DEFAULT_THRESHOLD))
    vec = [float(f.get(f"V{i}", 0.0)) for i in range(1, 29)]
    amt = float(f.get("Amount", 0.0))
    s_amt = float(scaler.transform([[amt]])[0][0])
    vec.append(s_amt)
    x = np.array([vec], dtype=np.float32)
    sq = np.power(x[0] - model.predict(x, verbose=0)[0], 2)
    mse = float(np.mean(sq))
    errs = sorted([{"feature": FEATURE_COLS[i], "error": round(float(sq[i]), 5)} for i in range(29)], key=lambda z: z["error"], reverse=True)
    return jsonify({"is_fraud": bool(mse > t), "prediction": "Fraud" if mse > t else "Normal", "mse": round(mse, 6), "threshold": t, "scaled_amount": round(s_amt, 6), "top_errors": errs[:8]})

@app.route("/api/batch-predict", methods=["POST"])
def batch_predict():
    t = float(request.form.get("threshold", DEFAULT_THRESHOLD))
    if "file" not in request.files: return jsonify({"error": "No CSV uploaded"}), 400
    bdf = pd.read_csv(request.files["file"])
    if any(c not in bdf.columns for c in FEATURE_COLS): return jsonify({"error": "Missing V1..V28 or Amount"}), 400
    Xb = bdf[FEATURE_COLS].copy()
    Xb["Amount"] = scaler.transform(Xb["Amount"].values.reshape(-1, 1))
    Xa = Xb.values.astype(np.float32)
    mses = np.mean(np.power(Xa - model.predict(Xa, batch_size=512, verbose=0), 2), axis=1)
    yp = (mses > t).astype(int)
    rows = [{"row": i+1, "amount": round(float(bdf["Amount"].iloc[i]), 2), "mse": round(float(mses[i]), 4), "prediction": "Fraud" if yp[i] else "Normal", "is_fraud": bool(yp[i]), "true_class": ("Fraud" if int(bdf["Class"].iloc[i])==1 else "Normal") if "Class" in bdf.columns else None} for i in range(min(len(bdf), 200))]
    return jsonify({"summary": {"total": int(len(bdf)), "fraud_detected": int(yp.sum()), "normal_detected": int((yp==0).sum()), "threshold": t}, "rows": rows})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)

@app.route("/api/batch-predict", methods=["POST"])
def batch_predict():
    t = float(request.form.get("threshold", DEFAULT_THRESHOLD))
    if "file" not in request.files: return jsonify({"error": "No CSV uploaded"}), 400
    bdf = pd.read_csv(request.files["file"])
    if any(c not in bdf.columns for c in FEATURE_COLS): return jsonify({"error": "Missing V1..V28 or Amount"}), 400
    Xb = bdf[FEATURE_COLS].copy()
    Xb["Amount"] = scaler.transform(Xb["Amount"].values.reshape(-1, 1))
    Xa = Xb.values.astype(np.float32)
    mses = np.mean(np.power(Xa - model.predict(Xa, batch_size=512, verbose=0), 2), axis=1)
    yp = (mses > t).astype(int)
    rows = [{"row": i+1, "amount": round(float(bdf["Amount"].iloc[i]), 2), "mse": round(float(mses[i]), 4), "prediction": "Fraud" if yp[i] else "Normal", "is_fraud": bool(yp[i]), "true_class": ("Fraud" if int(bdf["Class"].iloc[i])==1 else "Normal") if "Class" in bdf.columns else None} for i in range(min(len(bdf), 200))]
    return jsonify({"summary": {"total": int(len(bdf)), "fraud_detected": int(yp.sum()), "normal_detected": int((yp==0).sum()), "threshold": t}, "rows": rows})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
