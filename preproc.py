import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os


df = pd.read_csv("breastCancer.csv", delimiter="\t")

df.drop(columns=["gender", "id"], inplace=True)
obj_cols = df.select_dtypes(include="object").columns.tolist()
obj_cols_to_convert = [col for col in obj_cols if col not in ["diagnosis", "gender"]]
for col in obj_cols_to_convert:
    # Try conversion
    converted = pd.to_numeric(df[col], errors="coerce")
    # Find values that failed conversion
    
    df[col] = converted 

#Mean impute missing values
for col in df.columns:
    if df[col].dtype in [np.float64, np.int64]:
        mean_value = df[col].mean()
        df[col].fillna(mean_value, inplace=True)
#Mean impute invalid values

# Impute outliers in 'smoothness_mean' using the mean without the outlier(s)
outlier_mask = df['texture_mean'] <0
mean_without_outlier = df.loc[~outlier_mask, 'texture_mean'].mean()
df.loc[outlier_mask, 'texture_mean'] = mean_without_outlier

# Impute outliers in 'smoothness_mean' using the mean without the outlier(s)
outlier_mask = df['smoothness_mean'] > 10
mean_without_outlier = df.loc[~outlier_mask, 'smoothness_mean'].mean()
df.loc[outlier_mask, 'smoothness_mean'] = mean_without_outlier

'''
features_for_boxplot = [ "texture_mean", "smoothness_mean"]
for col in features_for_boxplot:
    if col in df.columns:
        plt.figure(figsize=(6,4))
        sns.boxplot(x=df[col], color="lightblue")
        plt.title(f"Boxplot of {col}")
        plt.savefig(f"boxplot_{col}_preproc.png", bbox_inches='tight')
        plt.show()
'''
df.to_csv("breastCancer_preproc.csv", index=False)
#Transform skewed features with log transformation
non_skewed_features = ['diagnosis', 'Bratio', 'smoothness_worst', 'texture_worst','texture_mean','concave points_worst','symmetry_mean']       
for col in df.columns:
    if col not in non_skewed_features and df[col].dtype in [np.float64, np.int64]:
        # Apply log transformation
        df[col] = df[col].apply(lambda x: np.log(x + 1) if x >= 0 else -np.log(-x + 1))

df.to_csv("breastCancer_preproc_trans.csv", index=False)