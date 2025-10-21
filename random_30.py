from sklearn.ensemble import RandomForestClassifier as RFC
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Load the preprocessed dataset
df = pd.read_csv("breastCancer_preproc.csv")
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"].map({'M': 1, 'B': 0})  # Convert labels to binary

# --- Fixed model parameters ---
n_estimators = 50
criterion = 'entropy'
class_weight = {0: 1, 1: 5}

# --- Run 30 independent runs ---
n_runs = 30
accuracies = []
reports = []

for i in range(n_runs):
    random_state = np.random.randint(0, 10000)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    # Train model
    model = RFC(
        n_estimators=n_estimators,
        criterion=criterion,
        oob_score=True,
        class_weight=class_weight,
        random_state=random_state
    )
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)

    # Save classification report
    report = classification_report(y_test, y_pred, output_dict=True)
    reports.append(pd.DataFrame(report).transpose())

# --- Compute mean and std of accuracies ---
mean_acc = np.mean(accuracies)
std_acc = np.std(accuracies)
print(f"\nFinal Report over {n_runs} independent runs:")
print(f"Mean Test Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")

# --- Aggregate classification reports: mean and std ---
report_concat = pd.concat(reports, axis=0, keys=range(n_runs))  # MultiIndex by run
report_mean = report_concat.groupby(level=1).mean()  # mean across runs
report_std = report_concat.groupby(level=1).std()    # std across runs

# Save mean and std separately or combined
report_mean.to_csv("classification_report_RF_trans_mean.csv")
report_std.to_csv("classification_report_RF_trans_std.csv")
print("Saved mean and std of classification reports to CSV.")

# --- Save all accuracies for t-test ---
pd.DataFrame(accuracies, columns=["accuracy"]).to_csv("rf_accuracies.csv", index=False)
print("\nSaved per-run accuracies to 'rf_accuracies.csv'.")

# --- Confusion matrix (last run) ---
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Confusion Matrix - Random Forest (Last Run)")
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ['Benign', 'Malignant'])
plt.yticks(tick_marks, ['Benign', 'Malignant'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')

# Annotate counts
thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], 'd'),
                 ha="center", va="center",
                 color="white" if cm[i, j] > thresh else "black")
plt.tight_layout()
plt.savefig("confusion_matrix_RF_trans_last_run.png", bbox_inches='tight')
plt.show()
