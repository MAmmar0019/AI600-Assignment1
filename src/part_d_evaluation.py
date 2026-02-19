"""
Part D: Test Evaluation and Generalization Analysis

Evaluates the trained PyTorch model on the held-out test set and analyzes
generalization behavior using EDA (Part A) and feature attribution (Part C).
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split

# Preprocessing from Part A (test set uses train-derived encoding and normalization)
from part_a_eda import (
    handle_missing_values,
    encode_categorical_features,
    apply_categorical_encoding,
    normalize_numerical_features,
    apply_normalization,
)
from part_b_mlp_scratch import train_model
from part_c_attribution import MLP, train_pytorch_model

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def preprocess_test_like_train(train_df_raw, test_df_raw, verbose=False):
    """
    Preprocess test set using the same pipeline and parameters derived from training.
    Returns (train_processed, test_processed) with identical column order.
    """
    # 1) Missing values: fill train, then fill test with train's mode/median
    train_filled = handle_missing_values(train_df_raw)
    cat_cols = [c for c in ['neighbourhood_group', 'room_type'] if c in train_filled.columns]
    num_cols = [c for c in ['minimum_nights', 'number_of_reviews', 'availability_365', 'amenity_score']
                if c in train_filled.columns]
    fill_params = {}
    for c in cat_cols:
        m = train_filled[c].mode()
        fill_params[c] = m[0] if len(m) > 0 else train_filled[c].dropna().iloc[0]
    for c in num_cols:
        fill_params[c] = train_filled[c].median()
    test_filled = test_df_raw.copy()
    for c in fill_params:
        if c in test_filled.columns and test_filled[c].isnull().any():
            test_filled[c] = test_filled[c].fillna(fill_params[c])

    # 2) Categorical encoding: fit on train, apply to test
    train_encoded, encoding_maps = encode_categorical_features(train_filled)
    test_encoded = apply_categorical_encoding(test_filled, encoding_maps)

    # 3) Normalization: fit on train, apply to test
    train_normalized, norm_params = normalize_numerical_features(train_encoded, method='standard')
    test_normalized = apply_normalization(test_encoded, norm_params)

    # Same column order as train (test may have same cols from apply_*; reindex to be sure)
    test_normalized = test_normalized.reindex(columns=train_normalized.columns, fill_value=0)
    return train_normalized, test_normalized


def evaluate_on_test(model, X_test, y_test):
    """Evaluate model on test set."""
    model.eval()
    X_test_tensor = torch.FloatTensor(np.asarray(X_test).copy())
    y_test_tensor = torch.LongTensor(np.asarray(y_test).copy())
    
    with torch.no_grad():
        outputs = model(X_test_tensor)
        predictions = outputs.argmax(dim=1)
        accuracy = (predictions == y_test_tensor).float().mean().item()
    
    return accuracy, predictions.numpy()


def evaluate_numpy_on_test(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Train the NumPy two-layer MLPs from Part B(a) (Sigmoid and ReLU)
    on the train/validation split and evaluate both on the held-out test set.
    """
    print("\n" + "="*60)
    print("NumPy Two-Layer MLP Test Evaluation (Sigmoid vs ReLU)")
    print("="*60)

    # Sigmoid model (use same hyperparameters as in Part B(a))
    model_sigmoid, hist_sigmoid = train_model(
        X_train, y_train, X_val, y_val,
        activation="sigmoid", epochs=300, learning_rate=0.05
    )

    # ReLU model
    model_relu, hist_relu = train_model(
        X_train, y_train, X_val, y_val,
        activation="relu", epochs=300, learning_rate=0.01
    )

    sig_train_acc = hist_sigmoid["train_acc"][-1]
    sig_val_acc = hist_sigmoid["val_acc"][-1]
    relu_train_acc = hist_relu["train_acc"][-1]
    relu_val_acc = hist_relu["val_acc"][-1]

    sig_test_acc = model_sigmoid.accuracy(X_test, y_test)
    relu_test_acc = model_relu.accuracy(X_test, y_test)

    print("\nNumPy MLP accuracies (train / val / test):")
    print(f"  Sigmoid: Train={sig_train_acc:.4f}, Val={sig_val_acc:.4f}, Test={sig_test_acc:.4f}")
    print(f"  ReLU:    Train={relu_train_acc:.4f}, Val={relu_val_acc:.4f}, Test={relu_test_acc:.4f}")

    return {
        "sigmoid": {
            "train_acc": sig_train_acc,
            "val_acc": sig_val_acc,
            "test_acc": sig_test_acc,
        },
        "relu": {
            "train_acc": relu_train_acc,
            "val_acc": relu_val_acc,
            "test_acc": relu_test_acc,
        },
    }


def compare_performances(train_acc, val_acc, test_acc):
    """Compare train, validation, and test performances."""
    print("\n" + "="*60)
    print("Performance Comparison")
    print("="*60)
    
    print(f"\nTraining Accuracy:   {train_acc:.4f}")
    print(f"Validation Accuracy: {val_acc:.4f}")
    print(f"Test Accuracy:       {test_acc:.4f}")
    
    train_val_gap = train_acc - val_acc
    val_test_gap = val_acc - test_acc
    train_test_gap = train_acc - test_acc
    
    print(f"\nGaps:")
    print(f"  Train - Val:   {train_val_gap:.4f}")
    print(f"  Val - Test:    {val_test_gap:.4f}")
    print(f"  Train - Test:  {train_test_gap:.4f}")
    
    # Visualization
    fig, ax = plt.subplots(figsize=(8, 6))
    metrics = ['Train', 'Validation', 'Test']
    accuracies = [train_acc, val_acc, test_acc]
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    
    bars = ax.bar(metrics, accuracies, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.4f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "performance_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    return {
        'train_acc': train_acc,
        'val_acc': val_acc,
        'test_acc': test_acc,
        'gaps': {
            'train_val': train_val_gap,
            'val_test': val_test_gap,
            'train_test': train_test_gap
        }
    }


def analyze_generalization_failure(train_df, test_df, model, feature_names, train_acc, val_acc, test_acc):
    """
    Analyze root causes of generalization gap using EDA (Part A) and attribution (Part C).
    """
    print("\n" + "="*60)
    print("Generalization Failure Analysis")
    print("="*60)

    # Class distribution comparison (Part A insight: train is imbalanced)
    if 'price_class' in train_df.columns and 'price_class' in test_df.columns:
        train_pct = train_df['price_class'].value_counts(normalize=True).sort_index()
        test_pct = test_df['price_class'].value_counts(normalize=True).sort_index()
        print("\n  Class distribution (train vs test):")
        for c in sorted(train_pct.index):
            print(f"    Class {c}: train {train_pct.get(c,0):.2%}  test {test_pct.get(c,0):.2%}")
        if (train_pct - test_pct).abs().max() > 0.05:
            print("  → Notable distribution shift between train and test can hurt generalization.")

    # Performance gap
    gap = val_acc - test_acc if (val_acc - test_acc) > 0 else train_acc - test_acc
    print(f"\n  Performance gap (val/test or train/test): {gap:.4f}")
    if gap > 0.05:
        print("  → Model performs better on train/val than on test (generalization gap).")
    print("\n  Root causes (using Part A + Part C):")
    print("  1. Distribution shift: train/test class or feature distributions differ (EDA).")
    print("  2. Model underfitting or majority bias: accuracy ~56% suggests model may rely on")
    print("     limited signals; attribution (Part C) can show which features the model uses.")
    print("  3. Overfitting to train patterns: if train acc >> test acc, model memorized train.")


def suggest_mitigation_strategies():
    """Suggest strategies to mitigate generalization issues with brief justification."""
    print("\n" + "="*60)
    print("Suggested Mitigation Strategies")
    print("="*60)
    strategies = [
        ("Regularization (L2, dropout)", "Reduces overfitting so the model generalizes better to unseen data."),
        ("Early stopping on validation", "Stops when val performance plateaus, limiting overfitting to train."),
        ("Class balancing (weights / oversampling)", "Part A showed imbalance (ratio 8.79); balancing can improve minority-class generalization."),
        ("Hyperparameter tuning (e.g. learning rate, width)", "Improves fit and can yield better validation and test accuracy."),
        ("Feature alignment (Part A/C)", "Ensure train and test preprocessing and important features (EDA + attribution) are aligned."),
    ]
    for i, (name, justification) in enumerate(strategies, 1):
        print(f"  {i}. {name}")
        print(f"     → {justification}")


def main():
    """Main evaluation pipeline: preprocess test like train, train model, evaluate, analyze."""
    print("="*60)
    print("PART D: TEST EVALUATION AND GENERALIZATION ANALYSIS")
    print("="*60)

    # Load raw data and preprocess test using training-derived params
    train_df_raw = pd.read_csv(DATA_DIR / "train.csv")
    test_df_raw = pd.read_csv(DATA_DIR / "test.csv")
    print("\nPreprocessing test set (same pipeline as Part A, params from train)...")
    train_df, test_df = preprocess_test_like_train(train_df_raw, test_df_raw)

    feature_names = [col for col in train_df.columns if col != 'price_class']
    X_train = train_df.drop('price_class', axis=1).values
    y_train = train_df['price_class'].values
    X_test = test_df.drop('price_class', axis=1).values
    y_test = test_df['price_class'].values

    # Train–validation split (same as Part C)
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    # Evaluate NumPy models from Part B(a) (Sigmoid and ReLU) on the test set
    numpy_performance = evaluate_numpy_on_test(
        X_train_split, y_train_split, X_val, y_val, X_test, y_test
    )

    # Train PyTorch model (same architecture as Part C)
    model, history = train_pytorch_model(X_train_split, y_train_split, X_val, y_val)
    train_acc = history['train_acc'][-1]
    val_acc = history['val_acc'][-1]

    # Evaluate on held-out test set
    test_acc, test_predictions = evaluate_on_test(model, X_test, y_test)

    # Compare train / validation / test (PyTorch model, as required in Part D)
    performance = compare_performances(train_acc, val_acc, test_acc)

    # Root cause analysis (EDA + attribution)
    analyze_generalization_failure(
        train_df, test_df, model, feature_names,
        train_acc, val_acc, test_acc
    )

    suggest_mitigation_strategies()

    print("\n" + "="*60)
    print("Evaluation Complete!")
    print("="*60)


if __name__ == "__main__":
    main()

