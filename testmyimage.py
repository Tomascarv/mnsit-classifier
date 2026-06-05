import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Load saved model
model = tf.keras.models.load_model('mnist_model.h5')

# Load and prepare image
img = Image.open('testnumber.png').convert('L')  # gray level
img = img.resize((28, 28))
img_array = np.array(img) / 255.0   # normalisation
img_array = img_array.reshape(1, 28, 28)  # add dimension batch

# Predict
prediction = model.predict(img_array)
chiffre = np.argmax(prediction)
print(f"🔢 Le modèle pense que c'est un : {chiffre}")

# Show image
plt.imshow(img_array[0], cmap='gray')
plt.title(f"Prédiction : {chiffre}")
plt.show()
