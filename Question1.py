#Q1 — Dataset Exploration and Understanding (5 points)

# • Construct the feature matrix X and target vector y.
# • Report the shape of X and y.
# • Report the number of samples belonging to each class.

# In Python comments, provide a brief discussion addressing:
# • whether the dataset is balanced or imbalanced, and
# • why class balance is an important consideration for classification models.

#Data set has:
#- 569 samples
#- 30 numeric features
#- Binary target variable(malignant vs benign)

from sklearn.datasets import load_breast_cancer

#Load dataset
loadBreastCancerData = load_breast_cancer()

#Tumor measurements
featureMatX = loadBreastCancerData.data

#Malighnant or benign
targetVectorY = loadBreastCancerData.target

#Report the shape of X and y(derives from feature and target variable use '.shape')
print(f"Shape of X: {featureMatX.shape}. ")
print(f"Shape of y: {targetVectorY.shape}. ")

#Report number of samples belonging to each class
print(loadBreastCancerData.target_names) #do this before to see the index for malignant and benign targets.

malignant_count = sum(targetVectorY == 0) #adding the true values(it's 0 because, the index malignant is in is 0)
benign_count = sum(targetVectorY == 1)

print("Malignant:", malignant_count)
print("Benign:", benign_count)

# • whether the dataset is balanced or imbalanced
# Imbalances because there are more benign tumors than malignant ones.

# • why class balance is an important consideration for classification models.
# It is very important because imbalanced datasets cause machine
# learning models to favor the majority class(benign). This leads to
# high overall accuracy and the model learns to always perdict the majority class
# (and still achieve high accuracy). Especially for something like breast we don't
# want to create a model that favors non-cancerous tumors in the data. Because of this
# imbalance, the minority class(malignant) won't be detected properly thus model performance will be low.


