# Breast Cancer Classification using Artificial Neural Network (ANN)
# With Classification Plotting

# Step 1: Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# Step 2: Load Dataset
data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset Shape:", X.shape)
print("Number of Features:", X.shape[1])
print("Number of Records:", X.shape[0])

# Step 3: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 4: Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 5: Build ANN Model
ann = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    activation='relu',
    solver='adam',
    max_iter=1000,
    random_state=42
)

# Step 6: Train ANN Model
ann.fit(X_train, y_train)

print("\nANN Model Training Completed!")

# Step 7: Predict Test Data
y_pred = ann.predict(X_test)

# Step 8: Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# Step 9: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Step 10: Classification Report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=data.target_names
))

# Step 11: Plot Confusion Matrix
plt.figure(figsize=(6, 5))

plt.imshow(cm, cmap="Blues")
plt.title("Breast Cancer Classification - ANN")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks([0, 1], ["Malignant", "Benign"])
plt.yticks([0, 1], ["Malignant", "Benign"])

for i in range(2):
    for j in range(2):
        plt.text(
            j, i, cm[i, j],
            ha="center",
            va="center",
            fontsize=14
        )

plt.colorbar()
plt.tight_layout()
plt.show()

# Step 12: Plot Actual vs Predicted Classification
actual_counts = np.bincount(y_test, minlength=2)
predicted_counts = np.bincount(y_pred, minlength=2)

labels = ["Malignant", "Benign"]
x = np.arange(2)
width = 0.35

plt.figure(figsize=(8, 5))

plt.bar(
    x - width / 2,
    actual_counts,
    width,
    label="Actual"
)

plt.bar(
    x + width / 2,
    predicted_counts,
    width,
    label="Predicted"
)

plt.xticks(x, labels)
plt.ylabel("Number of Samples")
plt.title("Actual vs Predicted Classification")
plt.legend()
plt.grid(axis="y")

plt.tight_layout()
plt.show()

# Step 13: Plot ANN Accuracy
plt.figure(figsize=(6, 4))

plt.bar(["ANN Accuracy"], [accuracy * 100])

plt.ylim(0, 100)
plt.ylabel("Accuracy (%)")
plt.title("Artificial Neural Network Accuracy")

plt.text(
    0,
    accuracy * 100 + 1,
    f"{accuracy * 100:.2f}%",
    ha="center"
)

plt.tight_layout()
plt.show()

# Step 14: Predict Sample Data
sample = data.data[0].reshape(1, -1)

sample_scaled = scaler.transform(sample)

prediction = ann.predict(sample_scaled)

print("\nSample Prediction:")

if prediction[0] == 0:
    print("Predicted Result: Malignant")
else:
    print("Predicted Result: Benign")

print("\nProject Completed Successfully!")