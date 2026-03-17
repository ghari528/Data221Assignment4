"""
CNN Error Analysis and Misclassification Study (10 points)

In practical machine learning systems, analyzing model errors is
just as important as reporting accuracy.

Using your trained CNN from Question 6:
Tasks:

• Generate predictions on the test set.
• Compute and display the confusion matrix.
• Identify and visualize at least three misclassified images.
• For each displayed image, clearly show:
    – the true label,
    – the predicted label.

In Python comments, briefly discuss:
• one pattern you observe in the misclassifications, and
• one realistic method to improve the CNN performance.
"""
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras import layers, models
from tensorflow.keras.layers import Flatten
#Load the Fashion MNIST dataset
(X_train ,y_train), (X_test ,y_test) = fashion_mnist.load_data()

# Normalize pixel values(0–255 to 0–1)
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

#Reshape the images to include the channel dimension.
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

#Build CNN
fashionMNISTCNNModel = models.Sequential(
    [layers.Input(shape=(28, 28, 1)),
     layers.Conv2D(16, 3, padding="same", activation="relu"), # add non-linearity so network can learn complex patterns.
     layers.MaxPool2D()])

fashionMNISTCNNModel.add(Flatten())  # 2D to 1D, import package for this as well
fashionMNISTCNNModel.add(layers.Dense(128, activation="relu"))
fashionMNISTCNNModel.add(layers.Dense(10, activation="softmax")) #Softmax maps real numbers to probabilities that sum to 1

#First, compile
fashionMNISTCNNModel.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
#Train:
fashionMNISTCNNModel.fit(X_train, y_train,
                         validation_split=0.1,
                         epochs=15, batch_size=64)


# Report the test accuracy.
test_loss, test_accuracy = fashionMNISTCNNModel.evaluate(X_test, y_test, verbose=0)

print(f"Test accuracy: {test_accuracy}")

fashionMNISTCNNModel.summary()

#NOW, generate predictions on the test set. To do so,
import numpy as np
from sklearn.metrics import confusion_matrix

#**Inference**
fashionMNISTCNNProbability = fashionMNISTCNNModel.predict(X_test) #[:1], verbose=0)[0] --> for only one image
fashionMNISTCNNPredictions = np.argmax(fashionMNISTCNNProbability, axis=1) # Convert probabilities to class labels (0-9)

#Confusion matrix
fashionMNISTCNNConfMatrix = confusion_matrix(y_test, fashionMNISTCNNPredictions)
print("CNN Confusion Matrix:")
print(fashionMNISTCNNConfMatrix)

import matplotlib.pyplot as plt
#Identify misclassified images
misclassifiedImages = np.where(fashionMNISTCNNPredictions != y_test)[0] #y_test is same as y_true(true label)

print(f"Number of misclassified images: {len(misclassifiedImages)}")

#visualize at least 3 misclassified images
plt.figure(figsize=(10, 4))  # Optional: make figure wider
for i in range(3):
    idx = misclassifiedImages[i] # get index of misclassified image
    plt.subplot(1, 3, i + 1)  # 1 row, 3 columns, current position
    plt.imshow(X_test[idx].reshape(28,28), cmap='gray')
    plt.title(f"True: {y_test[idx]}\nPred: {fashionMNISTCNNPredictions[idx]}")  # numeric labels. True and predicted
    plt.axis('off')
plt.show()

#• one pattern you observe in the misclassifications, and

# One pattern I observed is misclassification between 2 similar items,
# one is normal sneakers and the other are shoes but have a heel on them kind of like a boot.

#• one realistic method to improve the CNN performance.

# The dropout idea(better generalization): during training randomly set some activations to 0.
# This prevents network from relying solely on specific neurons(overfitting)
# which reduces overfitting. This forces network to learn more robust
# and general features, not just memorize training images.

#Drops(ignores) a fraction of neurons in a layer on each forward pass

# Or to improve CNN performance can add more convolutional layers or
# increase the number of filters to capture more complex patterns