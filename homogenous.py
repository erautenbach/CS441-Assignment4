from sklearn.ensemble import RandomForestClassifier as RFC
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Load the preprocessed dataset
df = pd.read_csv("breastCancer_preproc_trans.csv")
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"].map({'M': 1, 'B': 0})  # Convert labels to binary

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


#Tuning parameters
n_estimators = [50, 100, 200,300]
criterions = ['gini', 'entropy', 'log_loss']
class_weights = [None, 'balanced', {0: 1, 1: 2}, {0:1,1:5},{0:1,1:3}] #Balanced- inverseley proportional to class frequencies, dict: FP better than FN
'''
for n in n_estimators:
    for crit in criterions:
        for cw in class_weights:
            model = RFC(n_estimators=n, random_state=42, criterion=crit, oob_score=True, class_weight=cw)
            model.fit(X_train, y_train)
            oob_score = model.oob_score_ if model.oob_score else None
            print(f"n_estimators: {n}, criterion: {crit}, class_weight: {cw} => OOB accuracy: {oob_score:.4f}")
'''
#BEST PARAMS (Best score, comp efficient): n_estimators=50, criterion='entropy', class_weight={0:1,1:5}


# Initialize and train the Random Forest Classifier
model = RFC(n_estimators=50, random_state=42,criterion='entropy',oob_score=True, class_weight={0:1,1:5})
model.fit(X_train, y_train)
print(f"OOB Score: {model.oob_score_:.4f}")
# Make predictions
y_pred = model.predict(X_test)
# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy:.2f}")

# Save classification report to CSV
report_dict = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()
report_df.to_csv("classification_report_RF_trans.csv")
print("Classification Report:")
print(classification_report(y_test, y_pred))
# Plot Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ['Benign', 'Malignant'])
plt.yticks(tick_marks, ['Benign', 'Malignant'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')

# Add text annotations
thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], 'd'),
                 ha="center", va="center",
                 color="white" if cm[i, j] > thresh else "black")
plt.tight_layout()
plt.savefig("confusion_matrix_RF_trans.png", bbox_inches='tight')
plt.show()
'''
# Feature importance
importances = model.feature_importances_ 
feature_names = X.columns
feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)
feature_importance_df.to_csv("feature_importance_RF.csv", index=False)
'''