"""Decision Tree Model Using Entropy (10 points)

Decision trees aim to reduce uncertainty in the target variable by
selecting splits that maximize information gain.

Using an 80/20 train–test split with stratification:
• Train a Decision Tree classifier using entropy as the splitting
  criterion.
• Report the training accuracy and test accuracy of the model.

In Python comments, explain:

• what entropy represents in the context of decision trees, and
• whether the observed results suggest overfitting or good generalization. """

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

#Load dataset
loadBreastCancerData = load_breast_cancer()

#Tumor measurements
featureMatX = loadBreastCancerData.data

#Malighnant or benign
targetVectorY = loadBreastCancerData.target

#Train-test split (80/20). Here using entropy as criterion
featureMatX_train, featureMatX_test, targetVectorY_train, targetVectorY_test = train_test_split(
    featureMatX,targetVectorY, test_size=0.20, random_state=42)

decisionTreeClassifierForBreastCancerDataset = DecisionTreeClassifier(criterion='entropy', random_state=42)

#Train data
decisionTreeClassifierForBreastCancerDataset.fit(featureMatX_train, targetVectorY_train)

#Report training accuracy and test accuracy of the model

# Training accuracy: predict labels on the training data then calculate training accuracy
predictedLabelsTrainingSet = decisionTreeClassifierForBreastCancerDataset.predict(featureMatX_train)
trainingSetAccuracy = accuracy_score(targetVectorY_train, predictedLabelsTrainingSet)

# Test accuracy: predict labels on the test data then calculate test accuracy
predictedLabelsTestSet = decisionTreeClassifierForBreastCancerDataset.predict(featureMatX_test)
testSetAccuracy = accuracy_score(targetVectorY_test, predictedLabelsTestSet)

# Print the results
print("Training Set Accuracy:", trainingSetAccuracy)
print("Test Set Accuracy:", testSetAccuracy)

#• what entropy represents in the context of decision trees?

# Entropy represents the measure of uncertainty(mixedness) in the target labels at a node.
# In decision trees, entropy determines how mixed the target classes are
# at a specific node. Higher the entropy higher the impurity, where classes
# are evenly mixed(50/50 split), making predictions difficult.
# Maximum information gain is when the tree chooses splits that reduce entropy the most.

#• whether the observed results suggest overfitting or good generalization.

# I got training accuracy as 1.0, meaning the model fits the training data perfectly.
# Test accuracy is 0.956 which is very high but still lower than the training set.
# This shows the model is generalized well, but small overfitting. This just means the
# model learned the patterns in the training data very well, and still
# performs well on unseen test data.
