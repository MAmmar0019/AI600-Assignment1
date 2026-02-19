"""
Part B(a): Two-Layer MLP Implemented from Scratch using NumPy

This implementation uses ONLY NumPy - no automatic differentiation.
Implements forward propagation, cross-entropy loss, and backward propagation manually.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "results" / "training"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

class TwoLayerMLP:
    """
    Two-layer Multi-Layer Perceptron implemented from scratch.
    
    Architecture:
        Input -> Hidden Layer 1 -> Hidden Layer 2 -> Output (Softmax)
    """
    
    def __init__(self, input_size, hidden1_size, hidden2_size, output_size, 
                 activation='sigmoid', learning_rate=0.01, seed=42):
        """
        Initialize the network.
        
        Args:
            input_size: Number of input features
            hidden1_size: Number of neurons in first hidden layer
            hidden2_size: Number of neurons in second hidden layer
            output_size: Number of output classes
            activation: 'sigmoid' or 'relu'
            learning_rate: Learning rate for gradient descent
            seed: Random seed for reproducibility
        """
        np.random.seed(seed)
        self.activation_type = activation
        self.learning_rate = learning_rate
        
        # Initialize weights using Xavier initialization
        self.W1 = np.random.randn(hidden1_size, input_size) * np.sqrt(2.0 / (input_size + hidden1_size))
        self.b1 = np.zeros((hidden1_size, 1))
        
        self.W2 = np.random.randn(hidden2_size, hidden1_size) * np.sqrt(2.0 / (hidden1_size + hidden2_size))
        self.b2 = np.zeros((hidden2_size, 1))
        
        self.W3 = np.random.randn(output_size, hidden2_size) * np.sqrt(2.0 / (hidden2_size + output_size))
        self.b3 = np.zeros((output_size, 1))
        
        # Storage for forward pass activations (needed for backprop)
        self.z1 = None
        self.a1 = None
        self.z2 = None
        self.a2 = None
        self.z3 = None
        self.a3 = None  # Output probabilities
    
    def sigmoid(self, x):
        """Sigmoid activation function."""
        # Clip to avoid overflow
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))
    
    def sigmoid_derivative(self, x):
        """Derivative of sigmoid."""
        s = self.sigmoid(x)
        return s * (1 - s)
    
    def relu(self, x):
        """ReLU activation function."""
        return np.maximum(0, x)
    
    def relu_derivative(self, x):
        """Derivative of ReLU."""
        return (x > 0).astype(float)
    
    def activation(self, x):
        """Apply activation function based on type."""
        if self.activation_type == 'sigmoid':
            return self.sigmoid(x)
        elif self.activation_type == 'relu':
            return self.relu(x)
        else:
            raise ValueError(f"Unknown activation: {self.activation_type}")
    
    def activation_derivative(self, x):
        """Apply activation derivative based on type."""
        if self.activation_type == 'sigmoid':
            return self.sigmoid_derivative(x)
        elif self.activation_type == 'relu':
            return self.relu_derivative(x)
        else:
            raise ValueError(f"Unknown activation: {self.activation_type}")
    
    def softmax(self, x):
        """Softmax function for output layer."""
        # Numerical stability: subtract max
        exp_x = np.exp(x - np.max(x, axis=0, keepdims=True))
        return exp_x / np.sum(exp_x, axis=0, keepdims=True)
    
    def forward(self, X):
        """
        Forward propagation.
        
        Args:
            X: Input data (features, samples)
        
        Returns:
            Output probabilities
        """
        # Layer 1
        self.z1 = self.W1 @ X.T + self.b1
        self.a1 = self.activation(self.z1)
        
        # Layer 2
        self.z2 = self.W2 @ self.a1 + self.b2
        self.a2 = self.activation(self.z2)
        
        # Output layer
        self.z3 = self.W3 @ self.a2 + self.b3
        self.a3 = self.softmax(self.z3)
        
        return self.a3.T  # Transpose to get (samples, classes)
    
    def cross_entropy_loss(self, y_pred, y_true):
        """
        Compute cross-entropy loss.
        
        Args:
            y_pred: Predicted probabilities (samples, classes)
            y_true: True labels (samples, classes) - one-hot encoded
        
        Returns:
            Scalar loss value
        """
        # Avoid log(0)
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        # Cross-entropy: -sum(y_true * log(y_pred))
        loss = -np.mean(np.sum(y_true * np.log(y_pred), axis=1))
        return loss
    
    def backward(self, X, y_true, y_pred):
        """
        Backward propagation.
        
        Args:
            X: Input data (samples, features)
            y_true: True labels (samples, classes) - one-hot encoded
            y_pred: Predicted probabilities (samples, classes)
        
        Returns:
            Dictionary of gradients
        """
        m = X.shape[0]  # Number of samples
        
        # Output layer gradient
        # dL/dz3 = y_pred - y_true (for cross-entropy + softmax)
        dz3 = (y_pred - y_true).T  # (classes, samples)
        
        dW3 = (1/m) * (dz3 @ self.a2.T)  # (classes, hidden2)
        db3 = (1/m) * np.sum(dz3, axis=1, keepdims=True)  # (classes, 1)
        
        # Hidden layer 2 gradient
        da2 = self.W3.T @ dz3  # (hidden2, samples)
        dz2 = da2 * self.activation_derivative(self.z2)  # (hidden2, samples)
        
        dW2 = (1/m) * (dz2 @ self.a1.T)  # (hidden2, hidden1)
        db2 = (1/m) * np.sum(dz2, axis=1, keepdims=True)  # (hidden2, 1)
        
        # Hidden layer 1 gradient
        da1 = self.W2.T @ dz2  # (hidden1, samples)
        dz1 = da1 * self.activation_derivative(self.z1)  # (hidden1, samples)
        
        dW1 = (1/m) * (dz1 @ X)  # (hidden1, features)
        db1 = (1/m) * np.sum(dz1, axis=1, keepdims=True)  # (hidden1, 1)
        
        gradients = {
            'dW1': dW1, 'db1': db1,
            'dW2': dW2, 'db2': db2,
            'dW3': dW3, 'db3': db3
        }
        
        return gradients
    
    def update_weights(self, gradients):
        """Update weights using gradient descent."""
        self.W1 -= self.learning_rate * gradients['dW1']
        self.b1 -= self.learning_rate * gradients['db1']
        self.W2 -= self.learning_rate * gradients['dW2']
        self.b2 -= self.learning_rate * gradients['db2']
        self.W3 -= self.learning_rate * gradients['dW3']
        self.b3 -= self.learning_rate * gradients['db3']
    
    def predict(self, X):
        """Make predictions."""
        probs = self.forward(X)
        return np.argmax(probs, axis=1)
    
    def accuracy(self, X, y):
        """Compute accuracy."""
        y_pred = self.predict(X)
        return np.mean(y_pred == y)


def one_hot_encode(y, num_classes):
    """One-hot encode labels."""
    y_onehot = np.zeros((len(y), num_classes))
    y_onehot[np.arange(len(y)), y] = 1
    return y_onehot


def train_model(X_train, y_train, X_val, y_val, activation='sigmoid', 
                epochs=200, hidden1=64, hidden2=32, learning_rate=0.01):
    """
    Train the two-layer MLP.
    
    Returns:
        model: Trained model
        history: Training history (losses, accuracies)
    """
    input_size = X_train.shape[1]
    output_size = len(np.unique(y_train))
    
    model = TwoLayerMLP(input_size, hidden1, hidden2, output_size,
                       activation=activation, learning_rate=learning_rate)
    
    # One-hot encode labels
    y_train_onehot = one_hot_encode(y_train, output_size)
    y_val_onehot = one_hot_encode(y_val, output_size)
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    print(f"\nTraining with {activation.upper()} activation...")
    print(f"Architecture: {input_size} -> {hidden1} -> {hidden2} -> {output_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Epochs: {epochs}\n")
    
    for epoch in range(epochs):
        # Forward pass (train)
        y_pred_train = model.forward(X_train)
        train_loss = model.cross_entropy_loss(y_pred_train, y_train_onehot)
        train_acc = model.accuracy(X_train, y_train)
        
        # Backward pass and update (must use activations from train forward)
        gradients = model.backward(X_train, y_train_onehot, y_pred_train)
        model.update_weights(gradients)
        
        # Validation (after update so we don't overwrite activations needed by backward)
        y_pred_val = model.forward(X_val)
        val_loss = model.cross_entropy_loss(y_pred_val, y_val_onehot)
        val_acc = model.accuracy(X_val, y_val)
        
        # Store history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    print(f"\nFinal Training Accuracy: {history['train_acc'][-1]:.4f}")
    print(f"Final Validation Accuracy: {history['val_acc'][-1]:.4f}")
    
    return model, history


def plot_training_curves(history_sigmoid, history_relu, save_path):
    """Plot training and validation accuracy for both activations."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    epochs = range(1, len(history_sigmoid['train_acc']) + 1)
    
    # Sigmoid
    ax.plot(epochs, history_sigmoid['train_acc'], 'b-', label='Sigmoid - Train', linewidth=2)
    ax.plot(epochs, history_sigmoid['val_acc'], 'b--', label='Sigmoid - Val', linewidth=2)
    
    # ReLU
    ax.plot(epochs, history_relu['train_acc'], 'r-', label='ReLU - Train', linewidth=2)
    ax.plot(epochs, history_relu['val_acc'], 'r--', label='ReLU - Val', linewidth=2)
    
    ax.set_xlabel('Iterations', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Training and Validation Accuracy: Sigmoid vs ReLU', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nPlot saved to {save_path}")


def main():
    """Main training pipeline."""
    print("="*60)
    print("PART B(a): TWO-LAYER MLP FROM SCRATCH")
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
    
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Validation samples: {X_val.shape[0]}")
    print(f"Features: {X_train.shape[1]}")
    
    # Train with Sigmoid (higher LR helps sigmoid overcome saturation)
    model_sigmoid, history_sigmoid = train_model(
        X_train, y_train, X_val, y_val,
        activation='sigmoid', epochs=300, learning_rate=0.05
    )

    # Train with ReLU
    model_relu, history_relu = train_model(
        X_train, y_train, X_val, y_val,
        activation='relu', epochs=300, learning_rate=0.01
    )
    
    # Plot results
    plot_training_curves(history_sigmoid, history_relu, 
                        RESULTS_DIR / "training_curves.png")
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)


if __name__ == "__main__":
    main()

