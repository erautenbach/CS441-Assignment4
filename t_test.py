import pandas as pd
import numpy as np
from scipy.stats import ttest_ind
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# Load accuracy results
# -------------------------------
rf_file = "rf_accuracies.csv"
hetero_file = "hetero_accuracies.csv"

rf_df = pd.read_csv(rf_file)
hetero_df = pd.read_csv(hetero_file)

rf_acc = rf_df.iloc[:, 0].values
hetero_acc = hetero_df.iloc[:, 0].values

# -------------------------------
# Summary statistics
# -------------------------------
rf_mean, rf_std = np.mean(rf_acc), np.std(rf_acc)
hetero_mean, hetero_std = np.mean(hetero_acc), np.std(hetero_acc)

print("\n=== Summary Statistics ===")
print(f"Random Forest  : mean = {rf_mean:.4f}, std = {rf_std:.4f}")
print(f"Heterogeneous  : mean = {hetero_mean:.4f}, std = {hetero_std:.4f}")

# -------------------------------
# Independent two-sample t-test
# -------------------------------
t_stat, p_val = ttest_ind(rf_acc, hetero_acc, equal_var=False)  # Welch's t-test

# -------------------------------
# Interpretation
# -------------------------------
alpha = 0.05
if p_val < alpha:
    significance = "Significant difference (p < 0.05)"
    better_model = (
        "Random Forest" if rf_mean > hetero_mean else "Heterogeneous Ensemble"
    )
    interpretation = f"{significance}. {better_model} performs better."
else:
    interpretation = "No statistically significant difference (p ≥ 0.05)."

print("\n=== T-Test Results ===")
print(f"T-statistic = {t_stat:.4f}")
print(f"P-value = {p_val:.6f}")
print(f"Interpretation: {interpretation}")

# -------------------------------
# Save results to CSV
# -------------------------------
results = {
    "Model": ["Random Forest", "Heterogeneous Ensemble"],
    "Mean Accuracy": [rf_mean, hetero_mean],
    "Std Accuracy": [rf_std, hetero_std],
    "T-statistic": [t_stat, t_stat],
    "P-value": [p_val, p_val],
    "Interpretation": [interpretation, interpretation],
}

results_df = pd.DataFrame(results)
results_df.to_csv("rf_vs_hetero_ttest_results.csv", index=False)
print("\nSaved results to 'rf_vs_hetero_ttest_results.csv'.")

# -------------------------------
# Plot distributions
# -------------------------------
plt.figure(figsize=(8, 5))
sns.histplot(rf_acc, bins=10, color="steelblue", label="Random Forest", kde=True, stat="density", alpha=0.6)
sns.histplot(hetero_acc, bins=10, color="orange", label="Heterogeneous Ensemble", kde=True, stat="density", alpha=0.6)
plt.axvline(rf_mean, color="steelblue", linestyle="--", label=f"RF mean = {rf_mean:.3f}")
plt.axvline(hetero_mean, color="orange", linestyle="--", label=f"Hetero mean = {hetero_mean:.3f}")
plt.title("Accuracy Distributions (30 Independent Runs)")
plt.xlabel("Accuracy")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.savefig("rf_vs_hetero_accuracy_distributions.png", bbox_inches="tight")
plt.show()

# -------------------------------
# Boxplot comparison
# -------------------------------
plt.figure(figsize=(6, 5))
sns.boxplot(data=[rf_acc, hetero_acc], palette=["steelblue", "orange"])
plt.xticks([0, 1], ["Random Forest", "Heterogeneous Ensemble"])
plt.ylabel("Accuracy")
plt.title("Accuracy Comparison (Boxplot)")
plt.tight_layout()
plt.savefig("rf_vs_hetero_accuracy_boxplot.png", bbox_inches="tight")
plt.show()
