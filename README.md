# AI600 - Assignment 1: Feedforward Neural Networks

## Assignment Overview
This assignment focuses on Exploratory Data Analysis (EDA), Feedforward Neural Networks, and Multi-layer Perceptron (MLP) using Airbnb NYC listings data.

**Due Date:** Tuesday, Feb. 17th, 2026 11:55pm

## Dataset
- **Training Data:** `train.csv`
- **Test Data:** `test.csv` (held-out, use only for final evaluation)
- **Target Variable:** `price_class` (4 classes: 0=Budget, 1=Moderate, 2=Premium, 3=Luxury)
- **Features:**
  - `neighbourhood_group`: NYC borough (categorical)
  - `room_type`: Type of accommodation (categorical)
  - `minimum_nights`: Minimum nights required (numeric)
  - `number_of_reviews`: Total number of reviews (numeric)
  - `availability_365`: Available days in next year (numeric)
  - `amenity_score`: Listing amenity/quality score (numeric)

## Project Structure

```
Assignment1/
├── data/
│   ├── train.csv
│   └── test.csv
├── src/
│   ├── part_a_eda.py          # Part A: EDA and preprocessing
│   ├── part_b_mlp_scratch.py  # Part B(a): MLP from scratch (NumPy)
│   ├── part_b_gradients.py    # Part B(b): Gradient magnitude analysis
│   ├── part_c_attribution.py  # Part C(b): Feature attribution (PyTorch)
│   └── part_d_evaluation.py   # Part D: Test evaluation
├── models/                     # Saved model checkpoints
├── results/                    # Generated plots and results
│   ├── eda/                    # EDA visualizations
│   ├── training/               # Training curves
│   └── attribution/            # Feature attribution results
├── analytical/                 # Analytical derivations (LaTeX/hand-written)
│   ├── part_c_derivations.pdf  # Part C(a): Gradient derivations
│   └── question2_derivations.pdf # Question 2: Shared bias gradients
├── requirements.txt
├── README.md
└── .gitignore
```

## Implementation Plan

### Part A: Data Preprocessing and EDA
- [x] Dataset structure analysis
- [ ] Missing value identification and handling
- [ ] Class distribution analysis with visualization
- [ ] Categorical encoding (justify choice)
- [ ] Numerical feature normalization (justify method)
- [ ] Feature-target relationship visualizations
- [ ] Correlation matrix analysis
- [ ] Feature importance expectations

### Part B(a): Two-Layer MLP from Scratch
- [ ] Implement forward propagation
- [ ] Implement cross-entropy loss
- [ ] Implement backward propagation (manual)
- [ ] Train with Sigmoid activation (200+ iterations)
- [ ] Train with ReLU activation (200+ iterations)
- [ ] Plot training/validation accuracy curves
- [ ] Report final accuracies

### Part B(b): Gradient Magnitude Comparison
- [ ] Compute gradient magnitudes for layer 1 and layer 2
- [ ] Compare for both Sigmoid and ReLU
- [ ] Analyze gradient flow patterns

### Part C(a): Analytical Feature Attribution
- [ ] Derive ∂L/∂x symbolically
- [ ] Write pseudocode for gradient computation
- [ ] Justify gradient magnitude as feature importance measure

### Part C(b): Implementation and Results
- [ ] Implement gradient-based feature attribution (PyTorch)
- [ ] Rank features by importance
- [ ] Interpret results and relate to Part A findings
- [ ] Provide pseudocode in report

### Part D: Test Evaluation
- [ ] Evaluate on test set
- [ ] Compare train/validation/test performance
- [ ] Analyze generalization gaps
- [ ] Identify root causes using EDA and attribution
- [ ] Suggest mitigation strategies

### Question 2: Shared Bias Gradients
- [ ] Derive ∂L/∂b for shared bias
- [ ] Show gradient combination from multiple paths
- [ ] Analyze convergence effects (shared vs independent bias)

## Setup Instructions

1. **Create and activate virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On macOS/Linux
   # or
   venv\Scripts\activate  # On Windows
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run individual parts:**
   ```bash
   python src/part_a_eda.py
   python src/part_b_mlp_scratch.py
   python src/part_b_gradients.py
   python src/part_c_attribution.py
   python src/part_d_evaluation.py
   ```

## Notes
- All analytical derivations (Part C(a) and Question 2) should be done by hand/LaTeX
- Test set should only be used for final evaluation in Part D
- GitHub repository link should be included in the report

