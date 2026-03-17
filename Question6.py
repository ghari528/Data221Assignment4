"""
Convolutional Neural Network with Built-in Dataset (10 points)

Convolutional Neural Networks (CNNs) are widely used for image
classification because they can automatically learn spatial patterns
from pixel data. In this question, you will train a basic CNN
using a built-in TensorFlow dataset.

Use the Fashion MNIST dataset available in TensorFlow.
Tasks:
• Load the Fashion MNIST dataset.
• Normalize the pixel values to the range [0,1].
• Reshape the images to include the channel dimension.
• Build a CNN that includes at least:
– one Conv2D layer,
– one MaxPooling2D layer,
– one Dense output layer.
• Train the model for at least 15 epochs.
• Report the test accuracy.

In Python comments, briefly explain:
• why CNNs are generally preferred over fully connected networks for
image data, and
• what the convolution layer is learning in this task
"""

#• 60,000 training images and 10,000 test images
#• Image size: 28 × 28 pixels (grayscale) (28*28 = 784 features)
#• 10 clothing categories (multi-class classification)


from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras import layers, models
from tensorflow.keras.layers import Flatten
#Load the Fashion MNIST dataset
(X_train ,y_train), (X_test ,y_test) = fashion_mnist.load_data()

#Normalize pixel values to the range [0,1]
# Normalize (0–255 to 0–1)
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

#Reshape the images to include the channel dimension.
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

"""
Build a CNN that includes at least:
– one Conv2D layer,
– one MaxPooling2D layer,
– one Dense output layer.
"""
#Build CNN. Import package: from tensorflow.keras import layers, models
fashionMNISTCNNModel = models.Sequential(
    [layers.Input(shape=(28, 28, 1)),
     layers.Conv2D(16, 3, padding="same", activation="relu"), # add non-linearity so network can learn complex patterns.
     layers.MaxPool2D()])

fashionMNISTCNNModel.add(Flatten())  # 2D to 1D, import package for this as well
fashionMNISTCNNModel.add(layers.Dense(128, activation="relu"))
fashionMNISTCNNModel.add(layers.Dense(10, activation="softmax")) #Softmax maps real numbers to probabilities that sum to 1

# Train the model for at least 15 epochs.

#First, compile
fashionMNISTCNNModel.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
#Now train(at least 15 epochs)
#Train:
fashionMNISTCNNModel.fit(X_train, y_train,
                         validation_split=0.1,
                         epochs=15, batch_size=64)


# Report the test accuracy.
test_loss, test_accuracy = fashionMNISTCNNModel.evaluate(X_test, y_test, verbose=0)

print(f"Test accuracy: {test_accuracy}")

#Summary:
fashionMNISTCNNModel.summary()

#Note:
# Conv2D: finds patterns (edges, shapes)
# MaxPool2D: reduces image size
# Flatten: prepares for decision
# Dense(128): learns deeper patterns
# Dense(10): outputs final class

#Report:
#      Test accuracy: 0.9165999889373779
# CNN correctly classifies roughly 92 out of 100 fasion MNIST images.

#• why CNNs are generally preferred over fully connected networks for
#  image data

# For image data because they can understand spatial pattern
# (edges,shapes,textures) in images. Also reduces overfitting because
# they use fewer parameters by sharing weights.

# Also CNN learns filters(small matrices) that detect patterns and
# these filters slide across an image to create feature maps.

#• what the convolution layer is learning in this task
# The convolution layer is learning small patterns in the images
# such as edges, corners, shapes. As the model trains it combines
# these patterns to recognize more complex features like parts of
# clothing(e.g., sleeves, soles, or straps).