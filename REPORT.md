# AI600 Deep Learning - Assignment 1

**GitHub Repository:** https://github.com/MAmmar0019/AI600-Assignment1

---

## Question 1: Feedforward Neural Networks using Tabular Data [70 marks]

### Part A: Data Preprocessing and Exploratory Analysis

#### Dataset Structure

The training dataset contains 41,348 samples with 6 input features and 1 target variable (price_class). The test set contains 7,297 samples with the same columns.

| Feature | Type |
|---------|------|
| neighbourhood_group | Categorical (str) |
| room_type | Categorical (str) |
| minimum_nights | Numerical (float64) |
| amenity_score | Numerical (float64) |
| number_of_reviews | Numerical (float64) |
| availability_365 | Numerical (float64) |
| price_class | Target, integer {0, 1, 2, 3} |

The target variable encodes four price tiers: Budget (0), Moderate (1), Premium (2), and Luxury (3).

#### Missing Values

All six features had missing values, ranging from 1.4% to 3.2% of samples:

| Feature | Missing Count | Missing % |
|---------|--------------|-----------|
| minimum_nights | 1,322 | 3.20% |
| number_of_reviews | 1,123 | 2.72% |
| amenity_score | 916 | 2.22% |
| neighbourhood_group | 839 | 2.03% |
| availability_365 | 595 | 1.44% |
| room_type | 611 | 1.48% |

**Strategy chosen: Imputation (not row deletion).**
- Categorical features (neighbourhood_group, room_type): filled with the **mode** (most frequent value).
- Numerical features: filled with the **median**.

**Justification:** Since missingness is low (under 3.2% for all columns), deleting rows would unnecessarily lose thousands of training samples and risk introducing selection bias. Median imputation for numerical features is robust to the right-skewed distributions I observed (for example, minimum_nights and number_of_reviews are heavily right-skewed). Mode imputation for categoricals is a simple and safe choice when missing percentages are small, and it avoids adding an artificial \"Unknown\" category that the model could overfit to.

#### Class Distribution

[See figure: results/eda/class_distribution.png]

| Class | Label | Count | Proportion |
|-------|-------|-------|-----------|
| 0 | Budget | 5,567 | 13.46% |
| 1 | Moderate | 23,287 | 56.32% |
| 2 | Premium | 9,844 | 23.81% |
| 3 | Luxury | 2,650 | 6.41% |

The dataset is **imbalanced** with an imbalance ratio of 8.79 (the largest class, Moderate, has 8.79 times as many samples as the smallest, Luxury). The Moderate class alone constitutes over 56% of the data, meaning a naive model that always predicts "Moderate" would achieve 56.32% accuracy. This imbalance is something to watch for when interpreting model performance later.

#### Categorical Encoding

**Method: One-hot encoding** (using pandas get_dummies).

neighbourhood_group produces 5 binary columns (Bronx, Brooklyn, Manhattan, Queens, Staten Island). room_type produces 3 binary columns (Entire home/apt, Private room, Shared room). Total: 8 new binary features replacing the 2 original categorical columns.

**Justification:** Both categorical variables are **nominal** (no natural ordering). One-hot encoding treats each category independently without imposing a false ordinal relationship. Label encoding would imply an ordering (e.g., Bronx < Brooklyn < Manhattan) that does not exist. One-hot encoding is the standard approach for nominal variables in neural network inputs.

#### Numerical Feature Normalization

**Method: Z-score standardization** — each feature is transformed as (x - mean) / std using training set statistics.

**Justification:** Z-score normalization centers features to zero mean and unit variance, which is important for gradient-based optimization. Without normalization, features with larger scales (for example, availability_365 ranges 0–365, while amenity_score ranges 10–99) would dominate the gradient updates and make training unstable. Z-score is less sensitive to outliers (minimum_nights has extreme values up to 1000), and in practice I found that the network trained more smoothly with zero‑centered inputs.

#### Feature-Target Relationships

[See figures: results/eda/feature_target_boxplots.png, feature_target_violins.png, feature_target_countplots.png]

**Box and violin plots (numerical features vs. price class):**
- **amenity_score** shows the clearest separation: Budget listings cluster around a mean of 22.65 (range ~10-35), while Luxury listings cluster around 87.04 (range ~75-99). The four classes are almost completely separable by amenity_score alone in the training data.
- **minimum_nights, number_of_reviews, availability_365** show much less separation across price classes, with overlapping interquartile ranges.

**Count plots (categorical features vs. price class):**
- **room_type**: Budget listings are overwhelmingly Private rooms (87.1%), while Premium and Luxury listings are almost all Entire home/apt (~90%). This makes room_type a strong indicator.
- **neighbourhood_group**: Manhattan has a higher proportion of Premium and Luxury listings (64.8% and 73.8% respectively), while Bronx and Queens are more associated with lower price tiers.

#### Correlation Matrix

[See figure: results/eda/correlation_matrix.png]

No highly correlated feature pairs were found (all |r| < 0.7 among numerical features). The highest pairwise correlations are between availability_365 and minimum_nights (r = 0.135) and between minimum_nights and number_of_reviews (r = -0.082). Each numerical feature contributes relatively independent information.

#### Feature Importance Expectations

Based on correlation with the target, distribution separation across classes, and domain knowledge, the expected importance ranking is:

1. **amenity_score** — r = 0.8654 with price_class; nearly perfect class separation in training data. This is the listing quality/amenity indicator, which directly relates to the price tier a listing falls into.
2. **room_type_Entire home/apt** — r = 0.5382; Premium/Luxury listings are almost all entire homes.
3. **room_type_Private room** — r = -0.4948; Budget listings are mostly private rooms.
4. **neighbourhood_group_Manhattan** — r = 0.3193; Manhattan has a location premium.
5. **Other neighbourhood dummies, availability_365, minimum_nights, number_of_reviews** — weaker signals.

**Note on suspicious dominance:** amenity_score has a much higher correlation with the target (|r| = 0.87) than the second-ranked feature (|r| = 0.54). This could be a genuine strong signal (listing quality directly determines price tier), but it also raises a red flag that the model might end up relying too heavily on a single feature. I revisit this point in Part D.

---

### Part B(a): Two-Layer Perceptron from Scratch

#### Implementation

A feedforward neural network with two hidden layers was implemented from scratch using only NumPy. The architecture is:

- Input (12 features) -> Hidden Layer 1 (64 neurons) -> Hidden Layer 2 (32 neurons) -> Output (4 classes, softmax)
- Weights initialized with Xavier initialization
- Loss: cross-entropy
- Optimizer: vanilla batch gradient descent
- Training: 300 iterations

All three components (forward propagation, cross-entropy loss, and backward propagation) are implemented manually without any automatic differentiation.

#### Results

| Activation | Final Train Acc | Final Val Acc |
|-----------|----------------|--------------|
| Sigmoid | 56.32% | 56.32% |
| ReLU | 69.93% | 69.87% |

[See figure: results/training/training_curves.png]

The training curves show a stark contrast between the two activations:

- **Sigmoid** remains flat at 56.32% for all 300 iterations. This is exactly the majority-class proportion (Moderate = 56.32%), meaning the model never learned to distinguish between classes. It simply predicts the most common class for every input.
- **ReLU** steadily improves, reaching ~70% accuracy by iteration 300, with train and validation tracking closely (minimal overfitting).

#### Gradient Properties and Their Influence on Optimization

The sigmoid activation function outputs values in (0, 1), and its derivative has a maximum of 0.25 at z = 0. During backpropagation, gradients are multiplied by this derivative at each layer. When sigmoid saturates (inputs far from zero), the derivative approaches zero and gradients shrink as they move backwards through the network — the usual \"vanishing gradient\" issue. In my runs, the sigmoid network does exactly this: gradients are so small that the weights barely move and the model ends up predicting only the majority class.

ReLU, defined as max(0, x), has a derivative of either 0 or 1, so for positive inputs the gradient passes through unchanged. This keeps gradient magnitudes healthier across layers and lets deeper layers learn more easily. That is why the ReLU network steadily improves to about 70% accuracy while the sigmoid network stays stuck.

---

### Part B(b): Gradient Magnitude Comparison Across Layers

[See figure: results/training/gradient_comparison.png]

#### Quantitative Results

| Activation | Layer 1 Avg |grad| | Layer 2 Avg |grad| | Ratio (L1/L2) |
|-----------|--------------------|--------------------|---------------|
| Sigmoid | 0.000806 | 0.001110 | 0.7261 |
| ReLU | 0.004327 | 0.003445 | 1.2559 |

#### Observations

1. **Sigmoid gradient magnitudes are ~5x smaller than ReLU** across both layers. At layer 1, sigmoid averages 0.0008 while ReLU averages 0.0043. These tiny sigmoid gradients explain why the sigmoid model failed to learn — the weight updates were too small to move the parameters away from their initial values.

2. **Sigmoid exhibits the vanishing gradient pattern.** The L1/L2 ratio of 0.73 means layer 1 gradients are only 73% the size of layer 2 gradients. Gradients shrink as they travel backward through the network. With deeper architectures, this effect would be even more severe.

3. **ReLU maintains balanced gradient flow.** The L1/L2 ratio of 1.26 means gradients are slightly larger in layer 1, but close to equal. There is no systematic gradient decay. The gradient comparison plot confirms that ReLU gradient magnitudes are consistently larger and more stable across iterations, enabling effective learning throughout the network.

4. **Over training iterations**, ReLU gradients gradually decrease as the model converges (from ~0.006 early on to ~0.003 by epoch 300), which is expected as the loss decreases. Sigmoid gradients slowly increase but remain too small to drive meaningful learning.

Taken together, these numbers suggest that **gradient flow is the key difference**: ReLU lets gradients reach all layers with reasonable size, while sigmoid tends to choke gradients, especially in the early layers that are far from the output.

---

### Part C(a): Gradient-Based Feature Attribution — Analytical Derivation

#### Network Notation

Consider the two-hidden-layer MLP from Part B:
- Input: x (d-dimensional)
- Layer 1: z(1) = W(1)x + b(1), a(1) = g(z(1))
- Layer 2: z(2) = W(2)a(1) + b(2), a(2) = g(z(2))
- Output: z(3) = W(3)a(2) + b(3), y_hat = softmax(z(3))
- Loss: L = cross_entropy(y_hat, y)

#### Derivation of dL/dx

Standard backpropagation computes gradients with respect to weights. To get the gradient with respect to the input, we extend backprop by one additional step.

**Step 1 — Output layer:**
dL/dz(3) = y_hat - y  (for cross-entropy + softmax)

**Step 2 — Back through layer 2:**
dL/da(2) = W(3)^T * dL/dz(3)
dL/dz(2) = dL/da(2) . g'(z(2))   (element-wise multiply with activation derivative)

**Step 3 — Back through layer 1:**
dL/da(1) = W(2)^T * dL/dz(2)
dL/dz(1) = dL/da(1) . g'(z(1))

**Step 4 — Gradient with respect to input (the additional step):**
Since z(1) = W(1)x + b(1), we have dz(1)/dx = W(1), therefore:
dL/dx = W(1)^T * dL/dz(1)

Each component dL/dx_i measures the sensitivity of the loss to the i-th input feature.

#### Pseudocode

```
Algorithm: Input-gradient feature attribution

Input: Trained MLP (W1, b1, W2, b2, W3, b3), dataset D = {(x_n, y_n)}, N samples

1. Initialize: importance[1..d] = 0

2. For each sample (x, y) in D:
   a. Forward pass:
      z1 = W1 * x + b1; a1 = g(z1)
      z2 = W2 * a1 + b2; a2 = g(z2)
      z3 = W3 * a2 + b3; y_hat = softmax(z3)
   b. Compute loss: L = cross_entropy(y_hat, y)
   c. Backprop (standard steps):
      dL_dz3 = y_hat - y
      dL_dz2 = (W3^T * dL_dz3) . g'(z2)
      dL_dz1 = (W2^T * dL_dz2) . g'(z1)
   d. Extra step for input gradient:
      dL_dx = W1^T * dL_dz1
   e. Accumulate: For i = 1..d:
        importance[i] += |dL_dx[i]|

3. Average: importance[i] = importance[i] / N  for each feature i

4. Rank features by importance in descending order.
   Output: ranked list of (feature_name, avg |dL/dx_i|)
```

#### Justification for |dL/dx_i| as a Feature Importance Measure

The partial derivative dL/dx_i measures how much the loss function changes when the i-th input feature changes by a small amount. A larger |dL/dx_i| means the model's prediction is more sensitive to that feature — small perturbations in that feature cause large changes in the loss and hence the output.

From an optimization perspective, this is meaningful because gradient-based training adjusts model parameters in the direction that reduces the loss. The same mathematical framework applies to inputs: features with larger gradient magnitudes have more influence on the loss surface at the current operating point. Averaging over the dataset gives a stable, aggregate measure of which features the trained model relies on most.

This is a local measure (it depends on the current weights and each specific input), so it reflects the learned decision boundary rather than causal importance. Nevertheless, it is a well-established and interpretable attribution method from Section 2.8 of Aggarwal's textbook.

---

### Part C(b): Implementation and Results

A two-hidden-layer PyTorch MLP (64-32 neurons, ReLU activations) was trained using Adam optimizer for 300 epochs. This architecture is comparable to the one used in Part B.

**Model performance:** Train accuracy ≈ 83.7%, Validation accuracy ≈ 82.8%.

The gradient-based feature attribution (computing average |dL/dx_i| over the training set) produced the following ranking:

[See figure: results/attribution/feature_importance.png]

| Rank | Feature | Avg |dL/dx_i| |
|------|---------|----------------|
| 1 | amenity_score | 3.30e-05 |
| 2 | room_type_Entire home/apt | 1.10e-05 |
| 3 | room_type_Private room | 1.10e-05 |
| 4 | neighbourhood_group_Staten Island | 8.00e-06 |
| 5 | neighbourhood_group_Queens | 8.00e-06 |
| 6 | neighbourhood_group_Bronx | 8.00e-06 |
| 7 | neighbourhood_group_Brooklyn | 7.00e-06 |
| 8 | neighbourhood_group_Manhattan | 7.00e-06 |
| 9 | room_type_Shared room | 6.00e-06 |
| 10 | minimum_nights | 4.00e-06 |
| 11 | availability_365 | 2.00e-06 |
| 12 | number_of_reviews | 2.00e-06 |

#### Interpretation and Comparison with Part A

The gradient-based attribution **agrees with the Part A EDA findings**:

- **amenity_score is the most influential feature by a clear margin** (3x larger gradient than the second-ranked feature). This is consistent with the EDA, which showed r = 0.87 with the target and near-perfect class separation in the training data.
- **room_type features rank second and third**, matching the EDA finding that room type strongly differentiates price classes (Budget = mostly Private room, Premium/Luxury = mostly Entire home/apt).
- **Neighbourhood features are in the middle tier**, consistent with Manhattan's moderate correlation (r = 0.32) with higher price classes.
- **minimum_nights, availability_365, and number_of_reviews rank last**, consistent with their weak correlations and overlapping class distributions in Part A.

The model has learned to rely heavily on amenity_score, which is the feature that most cleanly separates the four price classes in the training data. This heavy reliance will be examined in Part D.

#### Pseudocode of Implemented Algorithm

```
Algorithm: Gradient-based feature attribution (implemented in PyTorch)

Input: Trained PyTorch MLP model, training data X (N x d), labels y, feature names

1. Set model to evaluation mode
2. Create input tensor from X with requires_grad = True
3. Create label tensor from y
4. Forward pass: logits = model(X_tensor)
5. Compute loss: L = CrossEntropyLoss(logits, y_tensor)
6. Backward pass: L.backward()
   (PyTorch automatically computes dL/dx for each sample since requires_grad=True)
7. Extract gradients: grads = X_tensor.grad   (shape: N x d)
8. Feature importance: importance[j] = mean(|grads[:, j]|) for each feature j
9. Rank features by importance in descending order
10. Output ranked list and visualization
```

---

### Part D: Test Evaluation and Generalization Analysis

#### Test Accuracy (NumPy and PyTorch Models)

First, I evaluated the **NumPy two-layer MLPs** from Part B(a) (Sigmoid and ReLU) on the held-out test set, using the same preprocessing pipeline as in Part A and the same train/validation split as in Part C:

| Model (NumPy) | Train Acc | Val Acc | Test Acc |
|--------------|-----------|---------|----------|
| Sigmoid | 56.32% | 56.32% | 56.31% |
| ReLU | 69.93% | 69.87% | 51.49% |

The Sigmoid network essentially behaves like a **majority-class baseline** across all splits: it matches the Moderate class proportion (~56%) on train, val, and test, confirming that it never really learned a useful decision boundary. The ReLU NumPy model learns a much better decision boundary on train/validation (~70%) but drops to ~51.5% on the test set, indicating some generalization issues even for the scratch implementation.

For the **PyTorch MLP** from Part C(b), the final accuracies are:

| Split | Accuracy |
|-------|----------|
| Training | 83.66% |
| Validation | 82.73% |
| Test | 37.95% |

[See figure: results/performance_comparison.png]

#### Performance Gap Analysis

For the PyTorch model (which the assignment specifically asks to evaluate in Part D), the model achieves about 83–84% on training/validation but only ~38% on the test set — a gap of roughly 45–46 percentage points. The train–validation gap is small (~1%), so this is **not classical overfitting** (where train >> val >> test). Instead, something fundamentally different about the test set is causing the failure.

#### Root Cause Identification

**The class distributions are identical** between train and test (Budget: 13.5%, Moderate: 56.3%, Premium: 23.8%, Luxury: 6.4%), so the issue is not a label shift.

**The root cause is a concept drift in the most important feature.** Investigating the feature distributions per class reveals:

| Metric | amenity_score in TRAIN | amenity_score in TEST |
|--------|----------------------|---------------------|
| Class 0 (Budget) mean | 22.65 | 53.25 |
| Class 1 (Moderate) mean | 46.94 | 54.71 |
| Class 2 (Premium) mean | 70.76 | 53.63 |
| Class 3 (Luxury) mean | 87.04 | 53.11 |
| Class 0 std | 7.18 | 26.02 |
| Class 1 std | 10.36 | 25.75 |
| Class 2 std | 8.30 | 25.74 |
| Class 3 std | 6.14 | 26.65 |

In the training data, amenity_score almost perfectly separates the four classes: Budget listings have scores around 10–35, Moderate around 28–68, Premium around 55–88, and Luxury around 75–99. The classes barely overlap.

In the test data, however, **all four classes share almost the same amenity_score distribution** — mean around 53 and standard deviation around 26, covering the full range uniformly. The feature that the model relies on most heavily (Part C confirmed amenity_score has about three times the gradient magnitude of any other feature) has become **essentially uninformative** in the test set.

Meanwhile, features like room_type keep roughly the same train–test relationship (Budget is still mostly Private rooms, Luxury is still mostly Entire home/apt), but the model was never forced to learn strong representations for these weaker signals because amenity_score alone already worked very well during training.

#### Why the Model Fails

To me this looks like a classic case of **concept drift combined with feature over‑reliance**:

1. In **Part A** I saw that amenity_score dominates with r = 0.87 and near-perfect class separation, and I already suspected it might be \"too\" strong.
2. In **Part C** the gradient-based attribution confirmed that the network leans very heavily on amenity_score (about three times the gradient magnitude of the next feature).
3. On the test set, the amenity_score–class relationship disappears, so the model’s main signal vanishes.

During training, the network can get very good performance just by following amenity_score, so it never really learns to use other features like room_type and neighbourhood in a robust way. When the amenity_score signal no longer works on test data, there is nothing solid for the model to fall back on, and accuracy drops sharply.

#### Mitigation Strategies

1. **Regularization and dropout** — L2 regularization and/or dropout would discourage the model from concentrating too much capacity on a single dominant feature, forcing it to distribute its learned representation across multiple features.

2. **Feature importance-aware training** — Since Part A flagged amenity_score as suspiciously dominant and Part C confirmed over-reliance, one could reduce or remove amenity_score, or apply feature-specific noise (data augmentation on the dominant feature) to force the model to learn from other signals.

3. **Class balancing (oversampling or class weights)** — The 8.79 imbalance ratio means the model may underperform on minority classes. Addressing this would improve generalization for underrepresented classes.

4. **Early stopping on validation** — While the train-val gap is small in this case, early stopping is a standard safeguard against overfitting as the model trains longer.

5. **Ensemble or feature subsetting** — Training multiple models on different feature subsets and ensembling their predictions would reduce dependence on any single feature and improve robustness to distribution shifts.

---

## Question 2: Bias Gradients, Parameter Sharing, and Activation Effects [30 marks]

### Network Definition

Consider the feedforward neural network:

- h1 = g(Wx + b)
- y_hat = g1(Uh1 + b)
- L = l(y_hat, y)

where x is the input, W and U are weight matrices, b is a single **shared** bias vector used in **both** layers (with m = k), g and g1 are element-wise activation functions, and l is a differentiable loss function.

### Computational Paths

The shared bias b influences the loss L through **two distinct paths**:

**Path 1:** b -> z(1) = Wx + b -> h1 = g(z(1)) -> z(2) = Uh1 + b -> y_hat -> L
(b affects the hidden layer activation, which propagates forward through the rest of the network)

**Path 2:** b -> z(2) = Uh1 + b -> y_hat -> L
(b directly affects the output layer pre-activation)

By the multivariable chain rule, when the same variable appears in multiple places in a computation graph, the total gradient is the **sum** of the gradient contributions from each path.

### Derivation of dL/db

**Step 1 — Output layer gradient:**

dL/dy_hat = dl/dy_hat

dL/dz(2) = dL/dy_hat . g1'(z(2))  (element-wise product)

**Step 2 — Contribution from Path 2 (b in output layer):**

Since z(2) = Uh1 + b, we have dz(2)/db = I (identity), so:

(dL/db)_path2 = dL/dz(2)

**Step 3 — Back through hidden layer:**

dL/dh1 = U^T * dL/dz(2)

dL/dz(1) = dL/dh1 . g'(z(1))

**Step 4 — Contribution from Path 1 (b in hidden layer):**

Since z(1) = Wx + b, we have dz(1)/db = I, so:

(dL/db)_path1 = dL/dz(1)

**Step 5 — Combine both contributions:**

**dL/db = dL/dz(1) + dL/dz(2)**

This is the sum of the two gradient vectors. Both are m-dimensional (since m = k), so the addition is well-defined. The backpropagation procedure is modified by computing both dL/dz(1) and dL/dz(2) using the standard chain rule steps and then adding them together to get the total gradient for the shared bias.

### How Gradient Contributions Are Combined

When a parameter appears once in a computation graph, its gradient has a single chain-rule path. When the same parameter appears in multiple places (as b does in both layers), the total gradient is the **sum** of the individual contributions — this follows directly from the multivariable chain rule: if L = f(b, b) where b appears in two arguments, then dL/db = df/d(arg1) + df/d(arg2). There is no averaging; the gradients add.

### Optimization and Convergence Effect

**Does bias sharing affect convergence speed or stability? Yes.**

**Justification:**

1. **Gradient magnitude:** With shared bias, dL/db = dL/dz(1) + dL/dz(2). This sum can be larger or smaller in magnitude than either term alone, depending on whether the two gradient vectors are constructive (point in the same direction) or destructive (partially cancel). In the independent-bias model, b1 receives only dL/dz(1) and b2 only dL/dz(2), each with its own natural magnitude. So the effective learning rate for the shared bias differs from the independent case, potentially causing faster or slower convergence.

2. **Parameter coupling:** With shared bias, updating b simultaneously changes the behavior of both layers. Layer 1 and layer 2 are forced to use the same bias values, creating a coupling between them. In the independent model, each layer's bias is optimized independently, allowing each layer to specialize. This coupling can make the loss landscape more constrained and potentially harder to navigate, affecting stability.

3. **Reduced degrees of freedom:** The shared model has m fewer parameters (one b instead of b1 and b2). Fewer parameters mean a more constrained solution space. If the optimal biases for the two layers are different (which is likely in practice), the shared model must find a compromise, which can slow convergence or lead to a suboptimal solution. Conversely, if the task happens to benefit from similar biases in both layers, the reduced parameter space could speed up convergence by simplifying the optimization.

---

## AI Usage Disclosure

Generative AI tools were used as a learning partner during this assignment. Below is a short summary of how they were used.

**Prompts used (examples):**
1. \"Can you read the assignment PDF and tell me what exactly we need to do for each part? I want to make sure I don't miss anything.\"
2. \"There are missing values in my data. What is a good way to handle them, and why is that better than just deleting the rows?\"
3. \"What does it mean to normalize numerical features? Which method should I use and why?\"
4. \"How do I plot the relationship between each feature and the target? What kind of plots make sense for this dataset?\"
5. \"The assignment says to encode categorical variables. What is one-hot encoding and why use it here instead of just giving each category a number?\"
6. \"How can I figure out which features will be most important for prediction before training the model? What should I look at in the data?\"
7. \"I finished Part A. Can you check my implementation against the PDF and tell me if I missed any requirement?\"
8. \"I need to implement a two-layer MLP from scratch with only NumPy. Can you help me understand the forward pass and backward pass step by step?\"
9. \"How do I compute and compare gradient magnitudes for Sigmoid and ReLU in Part B(b)?\"
10. \"What is gradient-based feature attribution and how do I get ∂L/∂x for my PyTorch model?\"
11. \"My model does well on training and validation but very bad on test. How do I find out why? What should I check?\"
12. \"For Question 2, the bias is shared in both layers. How do I derive the gradient of the loss with respect to this shared bias?\"

**Outputs:** The AI mostly helped by explaining ideas in simpler terms, suggesting possible approaches, and giving example code or derivation steps. I used that as a guide to write my own code, run the experiments, and organize the report.

**Edits made:** I changed parts of the code after testing (for example, the PyTorch model, optimizer, and learning rates). I rewrote the explanations in my own words and double‑checked all numbers and conclusions against my actual runs and the dataset.
