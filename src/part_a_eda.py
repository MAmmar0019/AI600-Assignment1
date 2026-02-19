"""
Part A: Data Preprocessing and Exploratory Data Analysis

This script performs comprehensive EDA on the Airbnb NYC listings dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "results" / "eda"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def load_data():
    """Load training and test datasets."""
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    return train_df, test_df

def analyze_dataset_structure(df, name="Training"):
    """
    Analyze and describe dataset structure.
    
    Returns:
        dict: Dictionary containing structure information
    """
    print(f"\n{'='*60}")
    print(f"{name} Dataset Structure")
    print(f"{'='*60}")
    
    info = {
        'n_samples': len(df),
        'n_features': len(df.columns) - 1,  # Excluding target
        'features': list(df.columns),
        'data_types': df.dtypes.to_dict(),
        'memory_usage': df.memory_usage(deep=True).sum() / 1024**2  # MB
    }
    
    print(f"Number of samples: {info['n_samples']}")
    print(f"Number of features: {info['n_features']}")
    print(f"\nFeatures: {info['features']}")
    print(f"\nData types:")
    for col, dtype in info['data_types'].items():
        print(f"  {col}: {dtype}")
    print(f"\nMemory usage: {info['memory_usage']:.2f} MB")
    
    return info

def analyze_missing_values(df):
    """
    Identify and analyze missing values.
    
    Returns:
        dict: Missing value information and handling strategy
    """
    print(f"\n{'='*60}")
    print("Missing Value Analysis")
    print(f"{'='*60}")
    
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    
    missing_info = pd.DataFrame({
        'Missing Count': missing,
        'Missing Percentage': missing_pct
    })
    missing_info = missing_info[missing_info['Missing Count'] > 0]
    
    if len(missing_info) > 0:
        print("\nMissing values found:")
        print(missing_info)
        
        # Strategy: Imputation (not row deletion) because:
        # - All columns have low missingness (1.4%–3.2%); deleting rows would lose
        #   thousands of samples and risk selection bias.
        # - Categorical: mode imputation — stable when missing % is low; assumes
        #   missing-at-random; avoids adding an "Unknown" level that can overfit.
        # - Numerical: median imputation — robust to skew and outliers (e.g.
        #   number_of_reviews, minimum_nights are typically right-skewed).
        # Handling is implemented in handle_missing_values() and applied in main().
        print("\nStrategy: Imputation (see handle_missing_values() and report).")
        
    else:
        print("\nNo missing values found in the dataset.")
    
    return missing_info


def handle_missing_values(df):
    """
    Apply the chosen missing-value strategy. Returns a copy of the dataframe
    with missing values filled. Use this on training data and reuse the same
    statistics (mode/median) when preprocessing the test set.
    
    Strategy:
    - Categorical (neighbourhood_group, room_type): mode imputation.
    - Numerical: median imputation (robust to skew and outliers).
    """
    df_filled = df.copy()
    categorical = ['neighbourhood_group', 'room_type']
    numerical = ['minimum_nights', 'number_of_reviews', 'availability_365', 'amenity_score']
    
    for col in categorical:
        if col in df_filled.columns and df_filled[col].isnull().any():
            mode_val = df_filled[col].mode()
            fill_val = mode_val[0] if len(mode_val) > 0 else df_filled[col].dropna().iloc[0]
            df_filled[col] = df_filled[col].fillna(fill_val)
    
    for col in numerical:
        if col in df_filled.columns and df_filled[col].isnull().any():
            df_filled[col] = df_filled[col].fillna(df_filled[col].median())
    
    return df_filled

def analyze_class_distribution(df, target_col='price_class'):
    """
    Analyze and visualize class distribution.
    
    Returns:
        dict: Class distribution statistics
    """
    print(f"\n{'='*60}")
    print("Class Distribution Analysis")
    print(f"{'='*60}")
    
    class_counts = df[target_col].value_counts().sort_index()
    class_proportions = df[target_col].value_counts(normalize=True).sort_index()
    
    class_labels = {0: 'Budget', 1: 'Moderate', 2: 'Premium', 3: 'Luxury'}
    
    print("\nClass distribution:")
    for cls, count in class_counts.items():
        pct = class_proportions[cls] * 100
        print(f"  {class_labels[cls]} ({cls}): {count} ({pct:.2f}%)")
    
    # Check for imbalance
    max_pct = class_proportions.max() * 100
    min_pct = class_proportions.min() * 100
    imbalance_ratio = max_pct / min_pct
    
    print(f"\nImbalance ratio: {imbalance_ratio:.2f}")
    if imbalance_ratio > 2.0:
        print("⚠️  Dataset appears imbalanced")
    else:
        print("✓ Dataset appears relatively balanced")
    
    # Visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar chart
    bars = ax1.bar([class_labels[c] for c in class_counts.index], 
                    class_counts.values, 
                    color=['#3498db', '#2ecc71', '#f39c12', '#e74c3c'])
    ax1.set_xlabel('Price Class', fontsize=12)
    ax1.set_ylabel('Count', fontsize=12)
    ax1.set_title('Class Distribution (Count)', fontsize=14, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=10)
    
    # Pie chart
    ax2.pie(class_counts.values, 
            labels=[class_labels[c] for c in class_counts.index],
            autopct='%1.1f%%',
            colors=['#3498db', '#2ecc71', '#f39c12', '#e74c3c'],
            startangle=90)
    ax2.set_title('Class Distribution (Percentage)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "class_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    return {
        'counts': class_counts.to_dict(),
        'proportions': class_proportions.to_dict(),
        'imbalance_ratio': imbalance_ratio
    }

def encode_categorical_features(df):
    """
    Encode categorical variables.
    
    Strategy: One-hot encoding for nominal variables (neighbourhood_group, room_type)
    Justification: These are nominal categories with no inherent order.
    
    Returns:
        pd.DataFrame: DataFrame with encoded features
        dict: Encoding mappings
    """
    print(f"\n{'='*60}")
    print("Categorical Encoding")
    print(f"{'='*60}")
    
    categorical_cols = ['neighbourhood_group', 'room_type']
    categorical_cols = [c for c in categorical_cols if c in df.columns]
    if not categorical_cols:
        print("\nNo categorical columns found to encode.")
        return df.copy(), {}

    df_encoded = df.copy()
    # One-hot encode: each category becomes a binary column (0/1). drop_first=False
    # keeps all levels so we can align the test set to the same columns later.
    df_encoded = pd.get_dummies(df_encoded, columns=categorical_cols, drop_first=False, dtype=float)
    new_cols = [c for c in df_encoded.columns if c not in df.columns]
    encoding_maps = {'categorical_columns': categorical_cols, 'dummy_columns': new_cols}

    print("\nEncoding strategy: One-hot encoding")
    print("Justification: Nominal variables (neighbourhood_group, room_type) have no inherent order")
    print(f"Encoded columns: {new_cols}")

    return df_encoded, encoding_maps


def apply_categorical_encoding(df, encoding_maps):
    """
    Apply the same one-hot encoding (from training) to a dataframe, e.g. test set.
    Adds 0 for train dummy columns missing in test; drops test-only dummy columns
    so the result has the same columns as the training encoding.
    """
    if not encoding_maps or 'categorical_columns' not in encoding_maps:
        return df.copy()
    cat_cols = [c for c in encoding_maps['categorical_columns'] if c in df.columns]
    if not cat_cols:
        return df.copy()
    df_out = pd.get_dummies(df.copy(), columns=cat_cols, drop_first=False, dtype=float)
    want_cols = encoding_maps['dummy_columns']
    for c in want_cols:
        if c not in df_out.columns:
            df_out[c] = 0
    other_cols = [c for c in df_out.columns if c not in want_cols]
    df_out = df_out[other_cols + want_cols]
    return df_out


def normalize_numerical_features(df, method='standard'):
    """
    Normalize numerical features.
    
    Args:
        method: 'standard' (z-score) or 'minmax'
    
    Returns:
        pd.DataFrame: DataFrame with normalized features
        dict: Normalization parameters (for test set application)
    """
    print(f"\n{'='*60}")
    print(f"Numerical Feature Normalization ({method})")
    print(f"{'='*60}")
    
    numerical_cols = ['minimum_nights', 'number_of_reviews',
                      'availability_365', 'amenity_score']
    # Only normalize columns that exist and are numeric
    numerical_cols = [c for c in numerical_cols if c in df.columns and np.issubdtype(df[c].dtype, np.number)]

    df_normalized = df.copy()
    norm_params = {'method': method, 'columns': numerical_cols}

    if method == 'standard':
        # Z-score: (x - mean) / std. Use training stats for test set later.
        for col in numerical_cols:
            mean = df_normalized[col].mean()
            std = df_normalized[col].std()
            if std == 0 or np.isnan(std):
                std = 1.0  # avoid division by zero for constant columns
            norm_params[col] = {'mean': mean, 'std': std}
            df_normalized[col] = (df_normalized[col] - mean) / std
        print("\nMethod: Z-score (StandardScaler-style) — (x - mean) / std")
        print("Why: Puts features on similar scale; stable for gradient-based optimization.")
        print("     Less sensitive to outliers than min-max; NN inputs benefit from zero-mean, comparable variance.")
    else:
        # MinMax: (x - min) / (max - min)
        for col in numerical_cols:
            min_val = df_normalized[col].min()
            max_val = df_normalized[col].max()
            range_val = max_val - min_val
            if range_val == 0:
                range_val = 1.0
            norm_params[col] = {'min': min_val, 'max': max_val}
            df_normalized[col] = (df_normalized[col] - min_val) / range_val
        print("\nMethod: MinMax — (x - min) / (max - min), output in [0, 1]")
        print("Why: Bounded range; useful when bounds are meaningful (e.g. scores 0–100).")

    return df_normalized, norm_params


def apply_normalization(df, norm_params):
    """
    Apply previously computed normalization (e.g. from training) to a dataframe.
    Use this for the test set so the same mean/std or min/max from training is used.
    """
    if not norm_params or 'columns' not in norm_params:
        return df.copy()
    df_out = df.copy()
    method = norm_params.get('method', 'standard')
    for col in norm_params['columns']:
        if col not in df_out.columns:
            continue
        p = norm_params[col]
        if method == 'standard':
            mean, std = p['mean'], p['std']
            if std == 0:
                std = 1.0
            df_out[col] = (df_out[col] - mean) / std
        else:
            min_val, max_val = p['min'], p['max']
            range_val = max_val - min_val or 1.0
            df_out[col] = (df_out[col] - min_val) / range_val
    return df_out


def visualize_feature_target_relationships(df, target_col='price_class'):
    """
    Create visualizations showing relationships between features and target.
    - Box plots: numerical feature value distribution per price class.
    - Violin plots: same, showing full distribution shape.
    - Count plots: for categoricals, count of samples per category per price class.
    """
    CLASS_LABELS = {0: 'Budget', 1: 'Moderate', 2: 'Premium', 3: 'Luxury'}

    print(f"\n{'='*60}")
    print("Feature-Target Relationship Visualizations")
    print(f"{'='*60}")

    # Columns to use (only those present in df)
    numerical_cols = [c for c in ['minimum_nights', 'number_of_reviews', 'availability_365', 'amenity_score']
                      if c in df.columns and np.issubdtype(df[c].dtype, np.number)]
    categorical_cols = [c for c in ['neighbourhood_group', 'room_type']
                         if c in df.columns and (df[c].dtype == object or pd.api.types.is_string_dtype(df[c]))]

    # Optional: label target for nicer axis (copy so we don't mutate caller's df)
    plot_df = df.copy()
    if target_col in plot_df.columns:
        plot_df['_price_label'] = plot_df[target_col].map(CLASS_LABELS)

    # ----- 1. Box plots: numerical features vs target -----
    # One subplot per numerical feature: y = feature value, x = price class.
    # Shows median, quartiles, and outliers per class so we can compare distributions.
    if numerical_cols:
        n_num = len(numerical_cols)
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        for i, col in enumerate(numerical_cols):
            ax = axes[i]
            sns.boxplot(data=plot_df, x='_price_label', y=col, ax=ax, hue='_price_label', palette='Set2', legend=False)
            ax.set_xlabel('Price class', fontsize=11)
            ax.set_ylabel(col.replace('_', ' ').title(), fontsize=11)
            ax.set_title(f'{col.replace("_", " ").title()} by price class', fontsize=12, fontweight='bold')
            ax.tick_params(axis='x', rotation=0)
        # Hide unused subplots if fewer than 4 numerical columns
        for j in range(len(numerical_cols), 4):
            axes[j].set_visible(False)
        plt.suptitle('Numerical features vs target (box plots)', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "feature_target_boxplots.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: feature_target_boxplots.png")

    # ----- 2. Violin plots: numerical features vs target -----
    # Same as box but shows full density shape (good for bimodal or skewed per-class distributions).
    if numerical_cols:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        for i, col in enumerate(numerical_cols):
            ax = axes[i]
            sns.violinplot(data=plot_df, x='_price_label', y=col, ax=ax, hue='_price_label', palette='Set2', legend=False)
            ax.set_xlabel('Price class', fontsize=11)
            ax.set_ylabel(col.replace('_', ' ').title(), fontsize=11)
            ax.set_title(f'{col.replace("_", " ").title()} by price class', fontsize=12, fontweight='bold')
            ax.tick_params(axis='x', rotation=0)
        for j in range(len(numerical_cols), 4):
            axes[j].set_visible(False)
        plt.suptitle('Numerical features vs target (violin plots)', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "feature_target_violins.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: feature_target_violins.png")

    # ----- 3. Count plots: categorical features vs target -----
    # For each categorical, bars show count of samples per (category, price class).
    # x = price class, hue = category (or vice versa) so we see class balance per category.
    if categorical_cols:
        n_cat = len(categorical_cols)
        fig, axes = plt.subplots(1, n_cat, figsize=(7 * n_cat, 5))
        if n_cat == 1:
            axes = [axes]
        for i, col in enumerate(categorical_cols):
            ax = axes[i]
            sns.countplot(data=plot_df, x='_price_label', hue=col, ax=ax, palette='Set3')
            ax.set_xlabel('Price class', fontsize=11)
            ax.set_ylabel('Count', fontsize=11)
            ax.set_title(f'Count by price class and {col.replace("_", " ").title()}', fontsize=12, fontweight='bold')
            ax.legend(title=col.replace('_', ' ').title(), bbox_to_anchor=(1.02, 1), loc='upper left')
            ax.tick_params(axis='x', rotation=0)
        plt.suptitle('Categorical features vs target (count plots)', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "feature_target_countplots.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: feature_target_countplots.png")

    # Brief analysis (assignment: "plot and analyze")
    print("\n  Brief analysis: Box and violin plots show how each numerical feature")
    print("  differs across price classes; count plots show how categorical breakdown")
    print("  (borough, room type) varies by price tier. Use these to spot which")
    print("  features separate Budget vs Luxury (e.g. higher amenity_score in higher classes).")

def compute_correlation_matrix(df):
    """
    Compute and visualize correlation matrix for numerical features.
    """
    print(f"\n{'='*60}")
    print("Correlation Matrix Analysis")
    print(f"{'='*60}")
    
    numerical_cols = ['minimum_nights', 'number_of_reviews',
                      'availability_365', 'amenity_score']
    numerical_cols = [c for c in numerical_cols if c in df.columns and np.issubdtype(df[c].dtype, np.number)]
    if not numerical_cols:
        print("No numerical columns found for correlation matrix.")
        return pd.DataFrame(), []

    corr_matrix = df[numerical_cols].corr()
    
    print("\nCorrelation matrix:")
    print(corr_matrix.round(3))
    
    # Identify highly correlated pairs
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > 0.7:
                high_corr_pairs.append((
                    corr_matrix.columns[i],
                    corr_matrix.columns[j],
                    corr_val
                ))
    
    if high_corr_pairs:
        print("\n⚠️  Highly correlated feature pairs (|r| > 0.7):")
        for feat1, feat2, corr in high_corr_pairs:
            print(f"  {feat1} - {feat2}: {corr:.3f}")
        print("  Discussion: High correlation between features can cause redundancy")
        print("  and affect interpretability; consider keeping one or combining in modeling.")
    else:
        print("\n✓ No highly correlated pairs found")
        print("  Discussion: Numerical features are not strongly linearly related;")
        print("  each adds relatively independent information.")

    # Visualization
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Correlation Matrix of Numerical Features', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "correlation_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    return corr_matrix, high_corr_pairs

def summarize_feature_importance_expectations(df, target_col='price_class'):
    """
    Based on EDA, state which features are expected to be most influential.
    Uses: (1) correlation with target, (2) distribution separation across classes,
    (3) domain knowledge (e.g. amenity_score, neighbourhood, room_type).
    """
    print(f"\n{'='*60}")
    print("Feature Importance Expectations")
    print(f"{'='*60}")

    feature_cols = [c for c in df.columns if c != target_col]
    if not feature_cols:
        print("No feature columns found.")
        return

    # ----- 1. Correlation with target -----
    # Pearson r: strength of linear relationship with price_class (0–3).
    # |r| large => feature moves with price tier; sign indicates direction.
    print("\n--- 1. Correlation with target (price_class) ---")
    corr_with_target = df[feature_cols].corrwith(df[target_col])
    corr_with_target = corr_with_target.reindex(corr_with_target.abs().sort_values(ascending=False).index)
    for feat in corr_with_target.index:
        print(f"  {feat}: r = {corr_with_target[feat]:.4f}")
    # Store for ranking
    corr_abs = corr_with_target.abs()

    # ----- 2. Distribution differences across classes -----
    # For each feature: do class means differ? We use (a) mean per class and
    # (b) "separation": std of the 4 class means (higher = more between-class variation).
    print("\n--- 2. Distribution across classes (mean per price class) ---")
    class_means = df.groupby(target_col)[feature_cols].mean()
    # Separation score: std of class means (across the 4 classes). Higher = feature
    # discriminates more between price classes.
    separation = class_means.std(axis=0).sort_values(ascending=False)
    print("  Separation score (std of class means; higher = more discriminative):")
    for feat in separation.index:
        print(f"  {feat}: {separation[feat]:.4f}")
    print("\n  Class means (rows = price class 0–3, cols = feature):")
    print(class_means.round(4).to_string())

    # ----- 3. Combined expectation and domain knowledge -----
    # Rank by a simple combo: |correlation| + normalized separation (so both signals count).
    # Then we overlay domain knowledge.
    sep_norm = separation / (separation.max() + 1e-10)
    combined = (corr_abs + sep_norm) / 2
    combined = combined.sort_values(ascending=False)

    print("\n--- 3. Expected feature importance (EDA + domain knowledge) ---")
    print("  Ranked by correlation and class separation, then adjusted by domain logic:\n")

    # Domain knowledge: amenity_score = listing quality, directly tied to price tier.
    # Neighbourhood (e.g. Manhattan) and room_type (Entire home/apt) are strong market signals.
    # minimum_nights often higher for premium/luxury; reviews and availability noisier.
    domain_boost = {}
    for c in feature_cols:
        c_lower = c.lower()
        if 'amenity' in c_lower:
            domain_boost[c] = " (domain: listing quality → price tier)"
        elif 'neighbourhood' in c_lower or 'borough' in c_lower:
            domain_boost[c] = " (domain: location premium, e.g. Manhattan)"
        elif 'room_type' in c_lower or 'entire' in c_lower or 'private' in c_lower or 'shared' in c_lower:
            domain_boost[c] = " (domain: accommodation type drives price)"
        elif 'minimum_nights' in c_lower:
            domain_boost[c] = " (domain: luxury often has longer min stay)"
        elif 'review' in c_lower or 'availability' in c_lower:
            domain_boost[c] = " (domain: noisier / indirect signal)"
        else:
            domain_boost[c] = ""

    for i, feat in enumerate(combined.index, 1):
        comment = domain_boost.get(feat, "")
        print(f"  {i}. {feat}{comment}")

    print("\n  Summary: We expect amenity_score and location/room_type to be among the")
    print("  most influential; correlation and class separation above support this.")
    print("  Part C (gradient-based attribution) will confirm or revise this.")

    # Unusually dominant? If top feature's |r| or separation is far above the rest, flag it.
    if len(corr_abs) >= 2:
        top_r, second_r = corr_abs.iloc[0], corr_abs.iloc[1]
        if top_r > 1.5 * second_r:
            print(f"\n  Note: {corr_abs.index[0]} has notably higher |correlation| than others;")
            print("  consider whether it is suspiciously dominant or a genuine strong signal.")

def main():
    """Main EDA pipeline."""
    print("="*60)
    print("PART A: EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    # Load data
    train_df, test_df = load_data()
    
    # 1. Dataset structure
    train_info = analyze_dataset_structure(train_df, "Training")
    test_info = analyze_dataset_structure(test_df, "Test")
    
    # 2. Missing values
    missing_info = analyze_missing_values(train_df)
    train_df = handle_missing_values(train_df)
    
    # 3. Class distribution
    class_dist = analyze_class_distribution(train_df)
    
    # 4. Feature-target relationships (use train_df so categoricals exist for count plots)
    visualize_feature_target_relationships(train_df)
    
    # 5. Categorical encoding
    train_encoded, encoding_maps = encode_categorical_features(train_df)
    
    # 6. Normalization
    train_normalized, norm_params = normalize_numerical_features(train_encoded)
    
    # 7. Correlation matrix (numerical features only)
    corr_matrix, high_corr = compute_correlation_matrix(train_normalized)
    
    # 8. Feature importance expectations (on encoded+normalized data)
    summarize_feature_importance_expectations(train_normalized)
    
    print("\n" + "="*60)
    print("EDA Complete! Results saved to results/eda/")
    print("="*60)
    
    # Save processed data for next parts
    train_normalized.to_csv(DATA_DIR / "train_processed.csv", index=False)
    
    return train_normalized, norm_params, encoding_maps

if __name__ == "__main__":
    main()

