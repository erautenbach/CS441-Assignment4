from sklearn.ensemble import BaggingClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Load the preprocessed dataset
df = pd.read_csv("breastCancer_preproc_trans.csv")
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"].map({'M': 1, 'B': 0})  # Convert labels to binary

# --- Tune Logistic Regression once ---
lr_param_grid = {
    'C': [0.01, 0.1, 1, 10],
    'class_weight': [None, 'balanced', {0: 1, 1: 2}, {0: 1, 1: 5}]
}
lr_grid = GridSearchCV(
    LogisticRegression(max_iter=20000),
    lr_param_grid,
    cv=5,
    n_jobs=-1
)
lr_grid.fit(X, y)
lr_best = lr_grid.best_estimator_
print(f"Best Logistic Regression Params: {lr_grid.best_params_}")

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

    # Base learners
    dt = DecisionTreeClassifier(max_depth=3, random_state=random_state)
    bagged_dt = BaggingClassifier(estimator=dt, n_estimators=50, random_state=random_state)

    svm = SVC(kernel="rbf", probability=True, class_weight='balanced', random_state=random_state)
    bagged_svm = BaggingClassifier(estimator=svm, n_estimators=10, random_state=random_state)

    mlp = MLPClassifier(hidden_layer_sizes=(20,), max_iter=500, random_state=random_state)
    bagged_mlp = BaggingClassifier(estimator=mlp, n_estimators=10, random_state=random_state)

    # Heterogeneous ensemble
    ensemble = VotingClassifier(
        estimators=[
            ("bagged_dt", bagged_dt),
            ("lr", lr_best),
            ("bagged_svm", bagged_svm),
            ("bagged_mlp", bagged_mlp),
        ],
        voting="soft"
    )

    # Train and evaluate
    ensemble.fit(X_train, y_train)
    y_pred = ensemble.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)

    report = classification_report(y_test, y_pred, output_dict=True)
    reports.append(pd.DataFrame(report).transpose())

# --- Compute mean and std of accuracies ---
mean_acc = np.mean(accuracies)
std_acc = np.std(accuracies)
print(f"\nFinal Report over {n_runs} independent runs:")
print(f"Mean Ensemble Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")

# --- Aggregate classification reports: mean and std ---
report_concat = pd.concat(reports, axis=0, keys=range(n_runs))  # MultiIndex by run
report_mean = report_concat.groupby(level=1).mean()  # mean across runs
report_std = report_concat.groupby(level=1).std()    # std across runs

# Save mean and std separately or combined
report_mean.to_csv("classification_report_het_trans_mean.csv")
report_std.to_csv("classification_report_het_trans_std.csv")
print("Saved mean and std of classification reports to CSV.")

# --- Save all accuracies for t-test ---
pd.DataFrame(accuracies, columns=["accuracy"]).to_csv("hetero_accuracies.csv", index=False)
print("\nSaved per-run accuracies to 'hetero_accuracies.csv'.")

# --- Confusion matrix (last run) ---
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
plt.title("Confusion Matrix - Heterogeneous Ensemble (Last Run)")
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ["Benign", "Malignant"])
plt.yticks(tick_marks, ["Benign", "Malignant"])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

# Annotate counts
thresh = cm.max() / 2.0
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j, i, format(cm[i, j], "d"),
            ha="center", va="center",
            color="white" if cm[i, j] > thresh else "black",
        )
plt.tight_layout()
plt.savefig("confusion_matrix_hetero_trans_last_run.png", bbox_inches="tight")
plt.show()
