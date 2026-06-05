"""
Simple MNIST digit classifier for my Bachelor in AI application (China).
Runs in ~2 minutes, ~98% accuracy.
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load & normalize data
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

# Quick peek at 5 first images
plt.figure(figsize=(10, 2))
for i in range(5):
    plt.subplot(1, 5, i+1)
    plt.imshow(x_train[i], cmap='gray')
    plt.title(f"{y_train[i]}")
    plt.axis('off')
plt.show()

# Build model: flatten -> 128 neurons -> 10 outputs
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28,28)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train (only 5 epochs, but enough)
history = model.fit(x_train, y_train, epochs=5, validation_split=0.1, verbose=1)

# Test accuracy
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")

# Save model for later
model.save('mnist_model.h5')
print("Model save as mnist_model.h5")

# Show 10 predictions from test set
preds = np.argmax(model.predict(x_test[:10]), axis=1)
plt.figure(figsize=(12, 4))
for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(x_test[i], cmap='gray')
    plt.title(f"Pred: {preds[i]} | True: {y_test[i]}")
    plt.axis('off')
plt.tight_layout()
plt.show()

# Plot learning curves
plt.figure(figsize=(12, 4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'], label='val')
plt.title('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='val')
plt.title('Loss')
plt.legend()
plt.savefig('training_curves.png')
plt.show()

print(" Done.Check training_curves.png")
