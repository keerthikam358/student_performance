# ==========================================
# CNN IMAGE CLASSIFICATION USING CIFAR-10
# ==========================================

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from keras import layers, models
from keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix, classification_report

# 1. LOAD DATASET
print("\nLoading CIFAR-10 Dataset...")

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

x_train = x_train[:1000]
y_train = y_train[:1000]

x_test = x_test[:200]
y_test = y_test[:200]

class_names = [
    'Airplane', 'Automobile', 'Bird', 'Cat', 'Deer',
    'Dog', 'Frog', 'Horse', 'Ship', 'Truck'
]

y_train = y_train.flatten()
y_test = y_test.flatten()

print("Training Data:", x_train.shape)
print("Testing Data:", x_test.shape)

# 2. NORMALIZATION
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# 3. DATA AUGMENTATION
data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1)
])

# 4. CNN MODEL
model = models.Sequential([

    layers.Input(shape=(32, 32, 3)),

    data_augmentation,

    # CNN Layer 1
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # CNN Layer 2
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # CNN Layer 3
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),

    # Fully Connected Layer
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),

    # Output Layer
    layers.Dense(10, activation='softmax')
])

# 5. COMPILE MODEL
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nCNN Model Summary:")
model.summary()

# 6. EARLY STOPPING
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

# 7. TRAIN MODEL
print("\nTraining CNN Model...")

history = model.fit(
    x_train,
    y_train,
    epochs=1,
    batch_size=64,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1
)

# 8. MODEL EVALUATION
print("\nEvaluating Model...")

test_loss, test_accuracy = model.evaluate(x_test, y_test)

print("\n========== MODEL RESULTS ==========")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")
print("Completed Epochs:", len(history.history['loss']))

# 9. PREDICTIONS
predictions = model.predict(x_test)
predicted_labels = np.argmax(predictions, axis=1)

# ==========================================
# GRAPH 1: ACCURACY
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(history.history['accuracy'], marker='o',
         label='Training Accuracy')

plt.plot(history.history['val_accuracy'], marker='o',
         label='Validation Accuracy')

plt.title('CNN Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('accuracy_graph.png')
plt.show()

# ==========================================
# GRAPH 2: LOSS
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(history.history['loss'], marker='o',
         label='Training Loss')

plt.plot(history.history['val_loss'], marker='o',
         label='Validation Loss')

plt.title('CNN Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('loss_graph.png')
plt.show()

# ==========================================
# GRAPH 3: CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, predicted_labels)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title('CNN Confusion Matrix')
plt.xlabel('Predicted Class')
plt.ylabel('Actual Class')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()

# ==========================================
# GRAPH 4: IMAGE PREDICTIONS
# ==========================================

plt.figure(figsize=(14, 7))

for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(x_test[i])

    actual = class_names[y_test[i]]
    predicted = class_names[predicted_labels[i]]

    color = 'green' if actual == predicted else 'red'

    plt.title(
        f"Actual: {actual}\nPredicted: {predicted}",
        color=color
    )

    plt.axis('off')

plt.suptitle('CIFAR-10 Image Classification Predictions')
plt.tight_layout()
plt.savefig('prediction_results.png')
plt.show()

# ==========================================
# 10. CLASSIFICATION REPORT
# ==========================================

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    y_test,
    predicted_labels,
    target_names=class_names
))

# ==========================================
# 11. SAVE TRAINED MODEL
# ==========================================

model.save('cifar10_cnn_model.keras')

print("\n========== PROJECT COMPLETED ==========")
print("1. Accuracy Graph Saved")
print("2. Loss Graph Saved")
print("3. Confusion Matrix Saved")
print("4. Prediction Results Saved")
print("5. CNN Model Saved Successfully")

print("\nCNN IMAGE CLASSIFICATION COMPLETED!")