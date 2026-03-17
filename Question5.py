"""
Model Evaluation and Comparison (5 points)

Different models may perform similarly in terms of accuracy, yet
behave very differently in practice.

For the constrained Decision Tree(max_depth,..,etc.) and the Neural Network(epochs):

• Compute and display the confusion matrix for each model.

In Python comments, provide a concise comparison addressing:
• which model you would prefer for this task, and
• one advantage and one limitation of each model.
"""



from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

from sklearn.metrics import confusion_matrix


loadBreastCancerData = load_breast_cancer()
featureMatX = loadBreastCancerData.data
targetVectorY = loadBreastCancerData.target

#Train-test split (80/20). Here using entropy as criterion
featureMatX_train, featureMatX_test, targetVectorY_train, targetVectorY_test = train_test_split(
    featureMatX,targetVectorY, test_size=0.20, random_state=42)

decisionTreeClassifierForBreastCancerDataset = DecisionTreeClassifier(
    criterion='entropy', random_state=42,
    max_depth=4,              # limits tree height
    min_samples_split=5,      # prevents tiny splits
    min_impurity_decrease=0.01)

#Train data
decisionTreeClassifierForBreastCancerDataset.fit(featureMatX_train, targetVectorY_train)

#Report training accuracy and test accuracy of the model
predictedLabelsTrainingSet = decisionTreeClassifierForBreastCancerDataset.predict(featureMatX_train)
trainingSetAccuracy = accuracy_score(targetVectorY_train, predictedLabelsTrainingSet)

predictedLabelsTestSet = decisionTreeClassifierForBreastCancerDataset.predict(featureMatX_test)
testSetAccuracy = accuracy_score(targetVectorY_test, predictedLabelsTestSet)
print("Training Set Accuracy:", trainingSetAccuracy)
print("Test Set Accuracy:", testSetAccuracy)

#Confusion matrix for Decision Tree model

# Confusion matrix
decisionTreeConfMatrix = confusion_matrix(targetVectorY_test, predictedLabelsTestSet)

print("Decision Tree Confusion Matrix:")
print(decisionTreeConfMatrix)


from sklearn.preprocessing import StandardScaler #need in this to standardize
from tensorflow.keras.models import Sequential # to create model need to first define a model as a sequence of layers.
from tensorflow.keras.layers import Dense, InputLayer

scaler = StandardScaler()
XTrainScaled = scaler.fit_transform(featureMatX_train)
XTestScaled = scaler.transform(featureMatX_test)


#Creating model. Step one define a model as a sequence of layers
neuralNetworkModelForBreastCancer = Sequential()

#This case add at least 1 hidden layer
hidden_layer = Dense(3)
neuralNetworkModelForBreastCancer.add(hidden_layer)

firstOutputLayer = Dense(1, activation='sigmoid') #firstOutputLayer better than out_layer name --> more descriptive
neuralNetworkModelForBreastCancer.add(firstOutputLayer)

#After creating model, now configure it using 'compile' method
neuralNetworkModelForBreastCancer.compile(
    loss='binary_crossentropy', metrics=['accuracy'])

#Now train the model using 'fit'. import pandas if CSV
neuralNetworkModelForBreastCancer.fit(
    XTrainScaled, targetVectorY_train, epochs=50, batch_size=16)

#NOW FIRST, predict probabilities
neuralNetworkProbabilities = neuralNetworkModelForBreastCancer.predict(XTestScaled)

# Convert to 0 or 1
neuralNetworkPredictions = (neuralNetworkProbabilities > 0.5)

# Confusion matrix
neuralNetworkConfMatrix = confusion_matrix(targetVectorY_test, neuralNetworkPredictions)

print("Neural Network Confusion Matrix:")
print(neuralNetworkConfMatrix)


#• which model you would prefer for this task, and

#I would prefer the Neural Netwrok for this because it makes fewer mistakes.
#From the confusion matrix it has fewer false positives(1(NN) vs 4(DT)).
#Meaning it is better at correctly identifying benign cases.


#• one advantage and one limitation of each model.

#Decision Tree:
#Advantage: Easy to understand
#Limitations: Makes more mistakes compared to NN and may not capture complex patterns well.

#Neural Network:
#Advantage: Higher accuracy and fewer prediction errors
#Limitations: Hard to interpret because it works like a "black box".