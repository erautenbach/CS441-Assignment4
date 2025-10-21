import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os


def save_missing_value_reports(df):
    """Generate and save missing value reports."""

    # --- Report 1: Features with missing values ---
    feature_missing = df.isnull().sum()
    feature_missing = feature_missing[feature_missing > 0].sort_values(ascending=False)

    feature_missing.to_csv("missing_features.csv", header=["MissingCount"])
    print("Missing features report saved to missing_features.csv")

    # --- Report 2: Entries (rows) with missing values ---
    missing_rows = df[df.isnull().any(axis=1)].copy()

    missing_data = []
    missing_id_counter = 1

    for idx, row in missing_rows.iterrows():
        # Handle ID
        if pd.notna(row.get("id")):
            try:
                row_id = int(float(row["id"]))  # convert safely to int
            except:
                row_id = str(row["id"])
        else:
            row_id = f"missing_id_{missing_id_counter}"
            missing_id_counter += 1

        # Collect missing features
        missing_features = row[row.isnull()].index.tolist()
        missing_count = len(missing_features)

        missing_data.append({
            "id": row_id,
            "missing_count": missing_count,
            "missing_features": ", ".join(missing_features)
        })

    missing_df = pd.DataFrame(missing_data)
    missing_df.to_csv("missing_entries.csv", index=False)
    print("Missing entries report saved to missing_entries.csv")

def generate_data_quality_report(df):
    """Generate a simple data quality report for the given DataFrame."""
    
    # Convert object columns except 'diagnosis' and 'gender' to numeric
    obj_cols = df.select_dtypes(include="object").columns.tolist()
    obj_cols_to_convert = [col for col in obj_cols if col not in ["diagnosis", "gender"]]
    for col in obj_cols_to_convert:
        # Try conversion
        converted = pd.to_numeric(df[col], errors="coerce")
        # Find values that failed conversion
        
        df[col] = converted  # assign back converted column
        
        
    report = pd.DataFrame({
        "Data Type": df.dtypes,
        "Non-Null Count": df.notnull().sum(),
        "Null Count": df.isnull().sum(),
        "Unique Values": df.nunique(),
        "Min": df.min(numeric_only=True),
        "Max": df.max(numeric_only=True),
        "Mean": df.mean(numeric_only=True),
        "Std": df.std(numeric_only=True)
    })
    return report



# --- Plot distributions ---
def plot_distributions(df):
    # Keep gender and diagnosis as categorical
    obj_cols = df.select_dtypes(include="object").columns.tolist()
    obj_cols_to_convert = [col for col in obj_cols if col not in ["diagnosis", "gender"]]
    df[obj_cols_to_convert] = df[obj_cols_to_convert].apply(pd.to_numeric, errors="coerce")

    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
    n = len(numeric_cols)
    '''
    # Split into 3 chunks
    chunks = np.array_split(numeric_cols, 3)

    for idx, cols_chunk in enumerate(chunks, 1):
        rows = (len(cols_chunk) + 3) // 4
        fig, axes = plt.subplots(rows, 4, figsize=(16, 4*rows))
        axes = axes.flatten()

        for i, col in enumerate(cols_chunk):
            sns.histplot(df[col].dropna(), kde=True, ax=axes[i], bins=30, color="steelblue")
            #axes[i].set_title(col, fontsize=10)
            axes[i].tick_params(axis='x', rotation=30, labelsize=8)
            axes[i].tick_params(axis='y', labelsize=8)

        # Remove unused subplots
        for j in range(i+1, len(axes)):
            fig.delaxes(axes[j])

        plt.tight_layout(h_pad=3.0, w_pad=3.0)
        plt.suptitle(f"Numeric Feature Distributions (Part {idx})", fontsize=14, y=1.02)
        plt.savefig(f"numeric_feature_distributions_part_{idx}.png", bbox_inches='tight')
        plt.show()
        
    # --- Bar plots for categorical columns ---
    for cat_col in ["diagnosis", "gender"]:
        plt.figure(figsize=(6,4))
        ax = sns.countplot(x=cat_col, data=df, palette="Set2")
        total = len(df)
        for p in ax.patches:
            count = int(p.get_height())
            percentage = 100 * count / total
            ax.annotate(f'{percentage:.1f}%', 
                        (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='bottom', fontsize=10, color='black')
        plt.title(f"{cat_col.capitalize()} Distribution")
        plt.savefig(f"{cat_col}_distribution.png", bbox_inches='tight')
        plt.show()
        
    '''
        # --- Boxplots for selected features ---
    features_for_boxplot = ["id", "texture_mean", "smoothness_mean"]
    for col in features_for_boxplot:
        if col in df.columns:
            plt.figure(figsize=(6,4))
            sns.boxplot(x=df[col], color="lightblue")
            plt.title(f"Boxplot of {col}")
            plt.savefig(f"boxplot_{col}.png", bbox_inches='tight')
            plt.show()

def main(file_path):
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        return
    
    # Load dataset
    df = pd.read_csv(file_path, delimiter='\t')
    #print("\n--- Data Quality Report ---\n")
    report = generate_data_quality_report(df)
    #print(report)
    
    # Save report
    #report.to_csv("data_quality_report.csv")
    #print("\nData quality report saved to data_quality_report.csv\n")
    
    save_missing_value_reports(df)
    
    #plot_distributions(df)

if __name__ == "__main__":
    main('breastCancer.csv')
