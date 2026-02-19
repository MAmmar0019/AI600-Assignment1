"""
Part C(b): Gradient-Based Feature Attribution

Implements gradient-based feature attribution method from Section 2.8 of
Charu C. Aggarwal's Textbook to rank feature importance.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "results" / "attribution"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


class MLP(nn.Module):
    """PyTorch MLP with two hidden layers. Returns raw logits (no softmax)
    so that nn.CrossEntropyLoss can apply log-softmax internally."""

    def __init__(self, input_size, hidden1_size, hidden2_size, output_size):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden1_size)
        self.fc2 = nn.Linear(hidden1_size, hidden2_size)
        self.fc3 = nn.Linear(hidden2_size, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)  # raw logits


def train_pytorch_model(X_train, y_train, X_val, y_val, epochs=300, learning_rate=0.001):
    """Train PyTorch MLP model with Adam optimizer."""
    input_size = X_train.shape[1]
    output_size = len(np.unique(y_train))

    model = MLP(input_size, 64, 32, output_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    X_train_t = torch.FloatTensor(np.asarray(X_train).copy())
    y_train_t = torch.LongTensor(np.asarray(y_train).copy())
    X_val_t   = torch.FloatTensor(np.asarray(X_val).copy())
    y_val_t   = torch.LongTensor(np.asarray(y_val).copy())

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0

    print("\nTraining PyTorch model (Adam, lr={}, {} epochs)...".format(learning_rate, epochs))
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(X_train_t)
        loss = criterion(logits, y_train_t)
        loss.backward()
        optimizer.step()

        train_acc = (logits.argmax(1) == y_train_t).float().mean().item()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = criterion(val_logits, y_val_t).item()
            val_acc = (val_logits.argmax(1) == y_val_t).float().mean().item()

        history['train_loss'].append(loss.item())
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}: Train Acc={train_acc:.4f}  Val Acc={val_acc:.4f}")

    # Restore best model
    model.load_state_dict(best_state)
    print(f"  Best validation accuracy: {best_val_acc:.4f}")
    return model, history


def compute_feature_attribution(model, X, y, feature_names):
    """
    Compute gradient-based feature attribution (Section 2.8 of Aggarwal).
    For each sample, compute ∂L/∂x via backprop; average |∂L/∂x_i| gives feature importance.
    Uses batched backward for efficiency.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()
    X_tensor = torch.FloatTensor(X.copy())
    y_tensor = torch.LongTensor(y.copy())
    X_tensor.requires_grad = True

    logits = model(X_tensor)
    loss = criterion(logits, y_tensor)
    loss.backward()

    # ∂L/∂x for every sample (averaged inside CrossEntropyLoss, but grad w.r.t. each x_i still present)
    grads = X_tensor.grad.detach().numpy()  # (N, d)
    feature_importance = np.mean(np.abs(grads), axis=0)

    importance_dict = dict(zip(feature_names, feature_importance))
    sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    return sorted_importance, feature_importance


def interpret_attribution_vs_eda(importance_scores):
    """
    Interpret gradient-based feature attribution and relate to Part A EDA findings.
    Part A expected: amenity_score and location/room_type most influential;
    correlation and separation ranked amenity_score first, then room_type dummies, Manhattan.
    """
    print("\n" + "="*60)
    print("Interpretation: Attribution vs Part A EDA")
    print("="*60)
    top_names = [item[0] for item in importance_scores[:5]]
    print("\n  Top 5 features (gradient attribution):", ", ".join(top_names))
    print("\n  Part A EDA expected (correlation + separation + domain):")
    print("    1. amenity_score (listing quality → price tier)")
    print("    2. room_type_Entire home/apt, room_type_Private room")
    print("    3. neighbourhood_group_Manhattan (location premium)")
    print("    4. availability_365, number_of_reviews, minimum_nights (weaker)")
    if importance_scores:
        top_feat = importance_scores[0][0]
        if "amenity" in top_feat.lower():
            print("\n  ✓ Attribution agrees: amenity_score is top, consistent with EDA")
        elif "room_type" in top_feat or "neighbourhood" in top_feat:
            print("\n  ✓ Attribution highlights location/room type; amenity may still rank high.")
        print("  Use the full ranking above and feature_importance.png to compare order")
        print("  with Part A correlation and separation; discuss any differences in the report.")


def visualize_feature_importance(importance_scores, feature_names, save_path):
    """Visualize feature importance ranking."""
    features = [item[0] for item in importance_scores]
    scores = [item[1] for item in importance_scores]
    
    plt.figure(figsize=(10, 6))
    bars = plt.barh(range(len(features)), scores, color='steelblue')
    plt.yticks(range(len(features)), features)
    plt.xlabel('Average Gradient Magnitude (|∂L/∂x|)', fontsize=12)
    plt.title('Feature Importance Ranking (Gradient-Based Attribution)', 
              fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    
    # Value labels: use scientific notation when magnitudes are very small (else .4f rounds to 0.0000)
    max_score = max(scores) if scores else 0
    label_fmt = f'{{:.2e}}' if max_score < 0.01 else f'{{:.4f}}'
    for i, (bar, score) in enumerate(zip(bars, scores)):
        plt.text(score, i, label_fmt.format(score), va='center', ha='left', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nFeature importance plot saved to {save_path}")


def main():
    """Main feature attribution pipeline."""
    print("="*60)
    print("PART C(b): GRADIENT-BASED FEATURE ATTRIBUTION")
    print("="*60)
    
    # Load processed data
    train_df = pd.read_csv(DATA_DIR / "train_processed.csv")
    
    # Get feature names (excluding target)
    feature_names = [col for col in train_df.columns if col != 'price_class']
    
    # Separate features and target
    X = train_df.drop('price_class', axis=1).values
    y = train_df['price_class'].values
    
    # Train-validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train model
    model, history = train_pytorch_model(X_train, y_train, X_val, y_val)
    
    print(f"\nFinal Training Accuracy: {history['train_acc'][-1]:.4f}")
    print(f"Final Validation Accuracy: {history['val_acc'][-1]:.4f}")
    
    # Compute feature attribution
    print("\nComputing feature attribution...")
    importance_scores, importance_array = compute_feature_attribution(
        model, X_train, y_train, feature_names
    )
    
    # Display ranking
    print("\n" + "="*60)
    print("Feature Importance Ranking")
    print("="*60)
    for rank, (feature, score) in enumerate(importance_scores, 1):
        print(f"{rank}. {feature}: {score:.6f}")
    
    # Visualize
    visualize_feature_importance(importance_scores, feature_names,
                                RESULTS_DIR / "feature_importance.png")

    # Interpret results and relate to Part A EDA
    interpret_attribution_vs_eda(importance_scores)

    print("\n" + "="*60)
    print("Feature Attribution Complete!")
    print("="*60)


if __name__ == "__main__":
    main()

