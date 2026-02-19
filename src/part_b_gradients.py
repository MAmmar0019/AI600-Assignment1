"""
Part B(b): Gradient Magnitude Comparison Across Layers

This script analyzes gradient magnitudes for different layers during training
to understand gradient flow and learning dynamics.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from part_b_mlp_scratch import TwoLayerMLP, one_hot_encode
import pandas as pd

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "results" / "training"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def compute_gradient_magnitudes(model, X, y_onehot):
    """
    Compute gradient magnitudes for each layer.
    
    Returns:
        dict: Gradient magnitudes for each layer
    """
    # Forward pass
    y_pred = model.forward(X)
    
    # Backward pass
    gradients = model.backward(X, y_onehot, y_pred)
    
    # Compute average magnitudes
    grad_mags = {
        'layer1': np.mean(np.abs(gradients['dW1'])),
        'layer2': np.mean(np.abs(gradients['dW2'])),
        'output': np.mean(np.abs(gradients['dW3']))
    }
    
    return grad_mags


def track_gradients_during_training(X_train, y_train, X_val, y_val, 
                                    activation='sigmoid', epochs=200):
    """
    Track gradient magnitudes during training.
    
    Returns:
        list: Gradient magnitude history for each layer
    """
    from part_b_mlp_scratch import TwoLayerMLP, one_hot_encode
    
    input_size = X_train.shape[1]
    output_size = len(np.unique(y_train))
    
    learning_rate = 0.05 if activation == 'sigmoid' else 0.01
    model = TwoLayerMLP(input_size, 64, 32, output_size,
                        activation=activation, learning_rate=learning_rate)
    
    y_train_onehot = one_hot_encode(y_train, output_size)
    
    gradient_history = {
        'layer1': [],
        'layer2': []
    }
    
    print(f"\nTracking gradients with {activation.upper()} activation...")
    
    for epoch in range(epochs):
        # Compute gradients
        grad_mags = compute_gradient_magnitudes(model, X_train, y_train_onehot)
        
        gradient_history['layer1'].append(grad_mags['layer1'])
        gradient_history['layer2'].append(grad_mags['layer2'])
        
        # Update weights (normal training step)
        y_pred = model.forward(X_train)
        gradients = model.backward(X_train, y_train_onehot, y_pred)
        model.update_weights(gradients)
        
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}: Layer1 grad mag: {grad_mags['layer1']:.6f}, "
                  f"Layer2 grad mag: {grad_mags['layer2']:.6f}")
    
    return gradient_history


def plot_gradient_comparison(history_sigmoid, history_relu, save_path):
    """Plot gradient magnitude comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history_sigmoid['layer1']) + 1)
    
    # Layer 1 comparison
    ax1.plot(epochs, history_sigmoid['layer1'], 'b-', label='Sigmoid', linewidth=2)
    ax1.plot(epochs, history_relu['layer1'], 'r-', label='ReLU', linewidth=2)
    ax1.set_xlabel('Iterations', fontsize=12)
    ax1.set_ylabel('Average Gradient Magnitude', fontsize=12)
    ax1.set_title('Layer 1 Gradient Magnitudes', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')  # Log scale for better visualization
    
    # Layer 2 comparison
    ax2.plot(epochs, history_sigmoid['layer2'], 'b-', label='Sigmoid', linewidth=2)
    ax2.plot(epochs, history_relu['layer2'], 'r-', label='ReLU', linewidth=2)
    ax2.set_xlabel('Iterations', fontsize=12)
    ax2.set_ylabel('Average Gradient Magnitude', fontsize=12)
    ax2.set_title('Layer 2 Gradient Magnitudes', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nGradient comparison plot saved to {save_path}")


def analyze_gradient_flow(history_sigmoid, history_relu):
    """
    Analyze and report findings about gradient flow.
    """
    print("\n" + "="*60)
    print("Gradient Flow Analysis")
    print("="*60)
    
    # Compute average gradient magnitudes
    sigmoid_l1_avg = np.mean(history_sigmoid['layer1'])
    sigmoid_l2_avg = np.mean(history_sigmoid['layer2'])
    relu_l1_avg = np.mean(history_relu['layer1'])
    relu_l2_avg = np.mean(history_relu['layer2'])
    
    print(f"\nSigmoid Activation:")
    print(f"  Layer 1 average gradient magnitude: {sigmoid_l1_avg:.6f}")
    print(f"  Layer 2 average gradient magnitude: {sigmoid_l2_avg:.6f}")
    print(f"  Ratio (L1/L2): {sigmoid_l1_avg/sigmoid_l2_avg:.4f}")
    
    print(f"\nReLU Activation:")
    print(f"  Layer 1 average gradient magnitude: {relu_l1_avg:.6f}")
    print(f"  Layer 2 average gradient magnitude: {relu_l2_avg:.6f}")
    print(f"  Ratio (L1/L2): {relu_l1_avg/relu_l2_avg:.4f}")
    
    # Observations (for report: gradient flow and learning dynamics)
    print("\n" + "-"*60)
    print("Observations (gradient flow and learning dynamics):")
    print("-"*60)
    sigmoid_ratio = sigmoid_l1_avg / (sigmoid_l2_avg + 1e-10)
    relu_ratio = relu_l1_avg / (relu_l2_avg + 1e-10)
    print("  • Sigmoid: If layer 1 gradients are much smaller than layer 2 (ratio < 1),")
    print("    gradients shrink toward the input (vanishing), so early layers learn slowly.")
    print("  • ReLU: Gradients tend to be more balanced across layers (no saturation for z>0),")
    print("    so gradient flow is healthier and learning dynamics more stable.")
    print(f"  • Here, L1/L2 ratio Sigmoid={sigmoid_ratio:.4f}, ReLU={relu_ratio:.4f}.")
    print("  • Use the gradient_comparison.png plot to describe how magnitudes change")
    print("    over iterations and what that reveals about optimization and depth.")


def main():
    """Main gradient analysis pipeline."""
    print("="*60)
    print("PART B(b): GRADIENT MAGNITUDE COMPARISON")
    print("="*60)
    
    # Load processed data
    train_df = pd.read_csv(DATA_DIR / "train_processed.csv")
    
    # Separate features and target
    X = train_df.drop('price_class', axis=1).values
    y = train_df['price_class'].values
    
    # Train-validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Track gradients for Sigmoid
    history_sigmoid = track_gradients_during_training(
        X_train, y_train, X_val, y_val, activation='sigmoid', epochs=300
    )

    # Track gradients for ReLU
    history_relu = track_gradients_during_training(
        X_train, y_train, X_val, y_val, activation='relu', epochs=300
    )
    
    # Plot comparison
    plot_gradient_comparison(history_sigmoid, history_relu,
                            RESULTS_DIR / "gradient_comparison.png")
    
    # Analyze
    analyze_gradient_flow(history_sigmoid, history_relu)
    
    print("\n" + "="*60)
    print("Gradient Analysis Complete!")
    print("="*60)


if __name__ == "__main__":
    main()

