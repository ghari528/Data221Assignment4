"""
Neural Network for Binary Classification (10 points)

Neural networks approach learning differently, relying on optimization
rather than rule-based splitting.

Using the same training and testing data:
• Standardize the input features.
• Train a neural network with at least one hidden layer and a sigmoid
  output unit.
• Report training accuracy and test accuracy.

In Python comments, explain:
• why feature scaling is necessary for neural networks, and
• what an epoch represents during neural network training
"""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler #need in this to standardize
from tensorflow.keras.models import Sequential # to create model need to first define a model as a sequence of layers.
from tensorflow.keras.layers import Dense, InputLayer
#Load dataset
loadBreastCancerData = load_breast_cancer()

#Tumor measurements
featureMatX = loadBreastCancerData.data

#Malighnant or benign
targetVectorY = loadBreastCancerData.target

#Train-test split (80/20). Here using entropy as criterion
featureMatX_train, featureMatX_test, targetVectorY_train, targetVectorY_test = train_test_split(
    featureMatX,targetVectorY, test_size=0.20, random_state=42)

#Stadardize input features.
scaler = StandardScaler()
#REMEMBER FIT SCALAR ON TRAINING DATA ONLY
XTrainScaled = scaler.fit_transform(featureMatX_train)
#Transform test data using same scalar
XTestScaled = scaler.transform(featureMatX_test)
# Always fit on training data only. After then transform the test data.
# This prevents data leakage.

#Creating model. Step one define a model as a sequence of layers
neuralNetworkModelForBreastCancer = Sequential()
#After importing Sequential: Define input and hidden layyer, then add them to model via .add
#Will need to import Dense, InputLayer
#input_layer = InputLayer(input_shape=(2,))
#neural_network_model.add(input_layer)

#This case add at least 1 hidden layer
# .add counts as one layer, can keep doing this over again to keep
# .add new layers.
hidden_layer = Dense(3)
neuralNetworkModelForBreastCancer.add(hidden_layer)

#Sigmoid output unit. note: if problem was regression don't need activation argument
firstOutputLayer = Dense(1, activation='sigmoid') #firstOutputLayer better than out_layer name --> more descriptive
neuralNetworkModelForBreastCancer.add(firstOutputLayer)

"""
- Could also add one hidden layer with 3 neurons and ReLU activation.ReLU activation helps 
  the network learn nonlinear patterns.
- input_shape should match the number of features in your dataset
neuralNetworkModel.add(Dense(3, activation='relu', input_shape=(featureMatX_train.shape[1],)))
"""

#After creating model, now configure it using 'compile' method
neuralNetworkModelForBreastCancer.compile(
    loss='binary_crossentropy', metrics=['accuracy'])
# the line metrics=['accuracy'] fixed the biggest issue I was having in
# this code which was that it was only printing loss after .evaluate.
# After adding this the list now doesn't just have [loss] but also [loss, accuracy]
#Reference to notes: This list should be giving 2 items([loss, accuracy(between 0 and 1)])
#loss function that is minimized in the training process.
#                            especially appropriate for classification with 2 classes(use for project).
#                            Other choices too like categorical_crossentropy for classification with many classes
#                            mean_absolute_error for regression problems

#Now train the model using 'fit'. import pandas if CSV
neuralNetworkModelForBreastCancer.fit(
    XTrainScaled, targetVectorY_train, epochs=50, batch_size=16) # 'epochs' specifies the
#                                             number of iterations to train the model

#LAST STEP: predict the class of new data samples. DON'T USE HERE/YET

#Evaluate Training and test accuracy using .evaluate
train_loss, train_accuracy = neuralNetworkModelForBreastCancer.evaluate(XTrainScaled, targetVectorY_train) #use scaled X don't use the normal one
test_loss, test_accuracy = neuralNetworkModelForBreastCancer.evaluate(XTestScaled, targetVectorY_test)


print("Training Set Accuracy:", train_accuracy)
print("Test Set Accuracy:", test_accuracy)

#Report:
#      Training Set Accuracy: 0.9868131875991821
#      Test Set Accuracy: 0.9824561476707458
#VERY small difference between both so model is working very well and generalizing well, and not significantly overfitting.


#why feature scaling is necessary for neural networks, and

#It is important because neural networks learn using gradient descent(optimization).
#If features have different ranges(one is 0-0 and other is 0-1000), the model:
#Will learn unevenly, takes longer to train, may not converge properly
#Standardization makes all features have similar scale. Better performance, stable, faster learning.


#• what an epoch represents during neural network training
# For instance if you set epochs=10, the model sees the whole dataset 10 times
#Each epoch helps the model adjust its weights and improve predictions.
#Each pass helps the model learn better.