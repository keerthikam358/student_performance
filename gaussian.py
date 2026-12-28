# Naive Bayes - Full Code with Data
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report

# 1. CREATE DATA - 200 samples
# 4 features, 2 classes (Pass / Fail)
X, y = make_classification(n_samples=200, n_features=4,
                           n_informative=3, n_redundant=1,
                           n_classes=2, random_state=42)
print(f"Data Shape: {X.shape}")

# 2. SPLIT INTO TRAIN / TEST
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# 3. YOUR CODE - GaussianNB Model
nb = GaussianNB()

# Train the model
nb.fit(X_train, y_train)

# Predict the class
pred = nb.predict(X_test)

# Predict the probability for each class
proba = nb.predict_proba(X_test)

# 4. CHECK THE RESULT
print("\n--- Naive Bayes Result ---")
print(f"Accuracy: {accuracy_score(y_test, pred):.4f}")
print(classification_report(y_test, pred))

print("\nFirst 5 Predictions:")
print(pred[:5])

print("\nFirst 5 Probabilities:")
print(proba[:5])
print("Meaning: [Chance for Class 0, Chance for Class 1]")