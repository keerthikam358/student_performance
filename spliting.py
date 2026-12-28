from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Data load
X, y = load_iris(return_X_y=True)

# Train 70%, Temp 30%
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# Temp ah Val 50%, Test 50% ah pirikalam
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

# Model create + train
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Validation la check
val_pred = model.predict(X_val)
print("Validation Accuracy:", accuracy_score(y_val, val_pred))

# Test la final check
test_pred = model.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, test_pred))