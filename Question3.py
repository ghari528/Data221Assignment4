"""
Controlling Tree Complexity and Interpretability (10 points)

Unconstrained decision trees can easily overfit training data.

Modify the Decision Tree model by introducing at least one constraint
(e.g., max depth, min samples split, or a similar parameter):
• Train the constrained model and report training and test accuracy.
• Display the top five most important features according to the model.

In Python comments, briefly discuss:
• how controlling model complexity affects overfitting, and
• how feature importance contributes to the interpretability of decision trees
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

loadBreastCancerData = load_breast_cancer()
featureMatX = loadBreastCancerData.data
targetVectorY = loadBreastCancerData.target

#ADDED THIS FOR WHEN NEED TO DISPLAY TOP 5 MOST IMPORTANT FEATURES
featureNames = loadBreastCancerData.feature_names

#Train-test split (80/20). Here using entropy as criterion
featureMatX_train, featureMatX_test, targetVectorY_train, targetVectorY_test = train_test_split(
    featureMatX,targetVectorY, test_size=0.20, random_state=42)

#ADDED max_depth=10 as a constraint first(only), but did nothing because dataset isn't too big.
#A tree can easily fully split all the way and still fit the data perfectly. max_depth may
#stil allow the tree to perfectly memorize the training data, so training accuracy doesn't drop.

#Lesson: sometimes one constraint alone is not enough to noticeably
#        reduce overfitting, may need to combine constraints.

#So finally, I added min_samples_split and min_impurity_decrease. And changed max_depth to 4 instead of 10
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

# Top 5 features: use feature_importance_ --> provides score for each feature based on how much it reduced the criterion
#                 (e.g, gini impurity or entropy)
#Get feature importances and map to names, combine feature names with their importance
#Note: could also use a list and then 'sort', if not, dict and 'sorted'
featureImportances = decisionTreeClassifierForBreastCancerDataset.feature_importances_
feature_importance_dict = dict(zip(featureNames, featureImportances))

#sorted features by importance(highest first, descending order)
sorted_features = sorted(feature_importance_dict.items(), key=lambda item: item[1], reverse=True)


# Print the top 5 most important features

print("\nTop 5 most important features in the decision tree model:")
for i, (feature, score) in enumerate(sorted_features[:5]):
    print(f"{i + 1}. {feature}: {score:.4f}")



#Notes:
# max_depth            : Limits how many layers the tree can grow.
#                        Smaller depth → simpler tree, easier to interpret,
#                        less overfitting.
# min_samples_split    : Minimum number of samples needed to split a node.
#                        Larger value → prevents splits on tiny subsets,
#                        reduces overfitting.
# min_impurity_decrease : Minimum reduction in impurity (entropy) needed
#                         to make a split. If the split doesn’t reduce
#                         entropy enough, it won’t happen → simpler tree,
#                         less overfitting.


#Report for accuracy:
#                    Training Set Accuracy: 0.989010989010989
#                    Test Set Accuracy: 0.956140350877193
# Now there is a even smaller difference between training/testing accuracy.
# This means that now with these contraints the model generalizes even better than before.
# This suggests there is only a minor amount of overfitting.
# Overall better generalization form before and, good balance between learning the data
# and avoiding overfitting. It worked because traning accuracy dropped a bit but test
# accuracy stayed high, good generalization.


#• how controlling model complexity affects overfitting, and

# - It forces the model to learn underlying patterns rather than
#   memorizing training data. When a model is too complex
#   (too many parameters, layers, features relative to amount of data),
#   it becomes flexible enough to fit noise and outliers, resulting in
#   high training accuracy but poor generalization.
# - Introducing these constraints tree is forced to be simpler, reducing
#   overfitting while still keeping testing accuracy high.


#• how feature importance contributes to the interpretability of decision trees

# - shows which input features tree used most to make decision.
# - By qualifying how much each input variable contributes to reducing uncertainty(impurity),
#   allowing me to understand the key factors that most strongly influence predictions.
# - Allows to see why tree classifies a tumor as benign or malignant.