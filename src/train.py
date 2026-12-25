"""
End-to-end training and evaluation pipeline.
Trains Logistic Regression, Random Forest, Gradient Boosting, XGBoost, and ANN.
Saves model artifacts and performance benchmarks.
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping

from src.config import (
    BEST_MODEL_PATH,
    ANN_MODEL_PATH,
    METRICS_PATH,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)
from src.data_loader import load_bank_data
from src.features import FeaturePipeline
from src.models import get_ml_models, build_ann_model
from src.evaluate import evaluate_model, find_optimal_threshold


def train_and_evaluate_all():
    print("=" * 60)
    print("🚀 CUSTOMER CHURN PREDICTION - TRAINING PIPELINE")
    print("=" * 60)

    # 1. Load data
    print("\n[1/5] Loading and validating bank customer dataset...")
    df = load_bank_data()
    print(f"Loaded {len(df)} records with {df.shape[1]} columns.")

    # 2. Preprocess & Feature Engineering
    print("\n[2/5] Running feature engineering & transformation pipeline...")
    # Split first, so the scaler never sees the test customers
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df[TARGET_COL]
    )
    pipeline = FeaturePipeline()
    X_train_df, X_train_scaled, y_train = pipeline.fit_transform(train_df)
    X_test_df, X_test_scaled = pipeline.transform(test_df)
    y_test = test_df[TARGET_COL].values
    pipeline.save()
    print(f"Generated {X_train_df.shape[1]} engineered features: {list(X_train_df.columns)}")

    # 3. Train Traditional ML Models
    print("\n[3/5] Training and benchmarking Machine Learning models...")
    models = get_ml_models()
    results = {}
    fitted_models = {}

    for name, model in models.items():
        print(f"  --> Training {name}...")
        if name == "Logistic Regression":
            model.fit(X_train_scaled, y_train)
            probs = model.predict_proba(X_test_scaled)[:, 1]
            preds = model.predict(X_test_scaled)
        else:
            model.fit(X_train_df, y_train)
            probs = model.predict_proba(X_test_df)[:, 1]
            preds = model.predict(X_test_df)

        metrics = evaluate_model(y_test, preds, probs)
        best_th, best_f1 = find_optimal_threshold(y_test, probs, metric="f1")
        metrics["optimal_threshold"] = best_th
        metrics["optimal_f1"] = best_f1

        # Extract feature importances if available
        if hasattr(model, "feature_importances_"):
            fi = dict(zip(X_train_df.columns, model.feature_importances_.tolist()))
            # Sort descending
            fi_sorted = dict(sorted(fi.items(), key=lambda item: item[1], reverse=True))
            metrics["feature_importances"] = fi_sorted

        results[name] = metrics
        fitted_models[name] = model

    # Same seed for the network, so a rerun gives the same benchmark
    keras.utils.set_random_seed(RANDOM_STATE)

    # 4. Train Deep Learning ANN
    print("\n[4/5] Training Artificial Neural Network (Keras / TensorFlow)...")
    ann = build_ann_model(input_dim=X_train_scaled.shape[1])
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=0
    )

    history = ann.fit(
        X_train_scaled,
        y_train,
        validation_split=0.2,
        epochs=60,
        batch_size=64,
        callbacks=[early_stop],
        verbose=0
    )

    ann_probs = ann.predict(X_test_scaled, verbose=0).flatten()
    ann_preds = (ann_probs >= 0.5).astype(int)

    ann_metrics = evaluate_model(y_test, ann_preds, ann_probs)
    ann_th, ann_f1 = find_optimal_threshold(y_test, ann_probs, metric="f1")
    ann_metrics["optimal_threshold"] = ann_th
    ann_metrics["optimal_f1"] = ann_f1
    ann_metrics["history"] = {
        "loss": [float(x) for x in history.history["loss"]],
        "val_loss": [float(x) for x in history.history["val_loss"]],
        "accuracy": [float(x) for x in history.history["accuracy"]],
        "val_accuracy": [float(x) for x in history.history["val_accuracy"]],
    }
    results["Artificial Neural Network (ANN)"] = ann_metrics

    # Save ANN model
    ann.save(ANN_MODEL_PATH)
    print(f"Saved ANN model to {ANN_MODEL_PATH}")

    # 5. Model Comparison & Best Model Selection
    print("\n[5/5] Comparing models and serializing production artifacts...")
    summary_table = []
    best_name = None
    best_auc = 0.0

    for name, m in results.items():
        auc = m.get("roc_auc", 0.0)
        f1 = m.get("f1", 0.0)
        acc = m.get("accuracy", 0.0)
        rec = m.get("recall", 0.0)
        prec = m.get("precision", 0.0)

        summary_table.append({
            "Model": name,
            "Accuracy": f"{acc:.4f}",
            "Precision": f"{prec:.4f}",
            "Recall": f"{rec:.4f}",
            "F1-Score": f"{f1:.4f}",
            "ROC-AUC": f"{auc:.4f}",
        })

        if auc > best_auc:
            best_auc = auc
            best_name = name

    summary_df = pd.DataFrame(summary_table)
    print("\n" + "=" * 70)
    print("🏆 FINAL MODEL PERFORMANCE COMPARISON")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print("=" * 70)
    print(f"Best ROC-AUC: {best_name} ({best_auc:.4f})")

    # Save Champion Model
    # The app and API pass unscaled features, which only the tree models accept
    tree_models = [n for n in fitted_models if n != "Logistic Regression"]
    champion_name = max(tree_models, key=lambda n: results[n]["roc_auc"])
    champion_model = fitted_models[champion_name]
    joblib.dump(champion_model, BEST_MODEL_PATH)
    print(f"Saved production model ({champion_name}) to {BEST_MODEL_PATH}")

    # Save metrics JSON
    with open(METRICS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved model metrics report to {METRICS_PATH}")

    print("\n✨ Training and artifact serialization complete!")
    return results


if __name__ == "__main__":
    train_and_evaluate_all()
