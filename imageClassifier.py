# Import necessary libraries
import numpy as np
import tensorflow as tf
from tensorflow.python.keras import layers, models
import keras
from keras.utils import to_categorical
import matplotlib.pyplot as plt

# Load and MNIST dataset
(train_images, train_labels), (test_images, test_labels) =  keras.datasets.mnist.load_data()

# Preprocess the data:Normalize the pixel values to be between 0 and 1
train_images= train_images/255.0
test_images= test_images/255.0

# Reshape the images to (28, 28, 1) as they are grayscale images
train_images= train_images.reshape((train_images.shape[0], 28, 28, 1))
test_images= test_images.reshape((test_images.shape[0], 28, 28,1))

# Convert labels to one-hot encoding
train_labels= to_categorical(train_labels)
test_labels= to_categorical(test_labels)

# Build the CNN model
model= models.Sequential()

#first convolutional layer
model.add(layers.Conv2D(32,(3,3), activation='relu', input_shape=(28,28,1)))
model.add(layers.MaxPooling2D((2,2)))

#second convolutional layer
model.add(layers.Conv2D(64,(3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))

# third convolutional layer
model.add(layers.Conv2D(64,(3,3), activation='relu'))

# Flatten the output and add dense layers
model.add(layers.Flatten())
model.add(layers.Dense(64, activation='relu'))

# Output layer with 10 neurons (digits 0-9)
model.add(layers.Dense(10, activation='softmax'))

# Compile the model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train the model
model.fit(train_images, train_labels, epochs=5, batch_size=64, validation_data=(test_images, test_labels))

# Evaluate the model on the test set
test_loss, test_accuracy = model.evaluate(test_images, test_labels)
print(f"Test accuracy: {test_accuracy *100:.2f}%")

# Make predictions on the test set
predictions = model.predict(test_images)
print(f"Prediction for the first test image: {np.argmax(predictions[1])}")

plt.imshow(test_images[1].reshape(28, 28), cmap=plt.cm.binary)
plt.title(f"Predicted Label: {np.argmax(predictions[1])}")
plt.show()