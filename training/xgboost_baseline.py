import os
import sys
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    precision_recall_curve,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.ann_branch import ANNFeatureExtractor

try:
    import xgboost as xgb
except ImportError:
    raise SystemExit("xgboost is not installed. Run: python -m pip install xgboost")

CSV_WITH_SCS = os.path.join(PROJECT_ROOT, "data", "processed", "dataset_final_with_scs.csv")
CSV_FALLBACK = os.path.join(PROJECT_ROOT, "data", "processed", "dataset_full_clean.csv")
CSV_PATH = CSV_WITH_SCS if os.path.exists(CSV_WITH_SCS) else CSV_FALLBACK

CACHE_DIR = os.path.join(PROJECT_ROOT, "data", "cache")
MODEL_DIR = os.path.join(PROJECT_ROOT, "checkpoints")


def find_best_threshold(labels, probs):
    precisions, recalls, thresholds = precision_recall_curve(labels, probs)
    if len(thresholds) == 0:
        return 0.5, 0.0
    f1_scores = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-8)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def main():
    print(f"Loading dataset: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH, low_memory=False)
    df = df.dropna(subset=["smiles_canonical", "label_synthesizable", "split"]).copy()
    df["smiles_canonical"] = df["smiles_canonical"].astype(str)
    df["label_synthesizable"] = df["label_synthesizable"].astype(int)
    df["split"] = df["split"].astype(str).str.lower().str.strip()

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    ann_extractor = ANNFeatureExtractor()

    # Reuse the same descriptor scaler as the deep model if available
    scaler_candidates = [
        os.path.join(CACHE_DIR, f)
        for f in os.listdir(CACHE_DIR)
        if f.startswith("descriptor_scaler_") and f.endswith(".npz")
    ]
    if scaler_candidates:
        scaler_candidates.sort(key=os.path.getmtime, reverse=True)
        scaler_path = scaler_candidates[0]
        ann_extractor.load_descriptor_scaler(scaler_path)
        print(f"Loaded descriptor scaler: {os.path.basename(scaler_path)}")
    else:
        print("No saved descriptor scaler found. Fitting on training SMILES...")
        ann_extractor.fit_descriptors(train_df["smiles_canonical"].tolist())

    print("Computing train features...")
    X_train = ann_extractor.compute_batch(train_df["smiles_canonical"].tolist())
    y_train = train_df["label_synthesizable"].values

    print("Computing val features...")
    X_val = ann_extractor.compute_batch(val_df["smiles_canonical"].tolist())
    y_val = val_df["label_synthesizable"].values

    print("Computing test features...")
    X_test = ann_extractor.compute_batch(test_df["smiles_canonical"].tolist())
    y_test = test_df["label_synthesizable"].values

    scale_pos_weight = float((y_train == 0).sum()) / max(float((y_train == 1).sum()), 1.0)

    clf = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    print("Training XGBoost...")
    clf.fit(X_train, y_train)

    val_probs = clf.predict_proba(X_val)[:, 1]
    threshold, val_f1 = find_best_threshold(y_val, val_probs)

    test_probs = clf.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= threshold).astype(int)

    print("\nXGBoost baseline results")
    print(f"Val threshold : {threshold:.4f}")
    print(f"Val F1        : {val_f1:.4f}")
    print(f"Test ROC-AUC  : {roc_auc_score(y_test, test_probs):.4f}")
    print(f"Test PR-AUC   : {average_precision_score(y_test, test_probs):.4f}")
    print(f"Test F1       : {f1_score(y_test, test_preds, zero_division=0):.4f}")
    print(f"Test Precision: {precision_score(y_test, test_preds, zero_division=0):.4f}")
    print(f"Test Recall   : {recall_score(y_test, test_preds, zero_division=0):.4f}")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        test_preds,
        target_names=["Not Synthesizable", "Synthesizable"],
        zero_division=0,
    ))

    save_path = os.path.join(MODEL_DIR, "xgboost_baseline.json")
    clf.save_model(save_path)
    print(f"\nSaved XGBoost model to: {save_path}")


if __name__ == "__main__":
    main()
