"""
Data Classification Using AI
----------------------------
This project demonstrates a basic supervised machine learning
classification workflow using the Iris dataset.

Project Features:
- Load and explore a dataset
- Split data into training and testing sets
- Train a classification model
- Make predictions
- Evaluate model accuracy

Libraries Used:
- pandas
- scikit-learn

Dataset:
- Iris Dataset (built into scikit-learn)
"""

# =========================
# IMPORT REQUIRED LIBRARIES
# =========================

import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================
# LOAD THE DATASET
# =========================

# Load the Iris dataset
iris = load_iris()

# Create a pandas DataFrame for easier data handling
data = pd.DataFrame(
    data=iris.data,
    columns=iris.feature_names
)

# Add target labels to the DataFrame
data["target"] = iris.target

# =========================
# DATA EXPLORATION
# =========================

print("\n========== DATASET OVERVIEW ==========\n")

# Display the first 5 rows
print("First 5 Rows:")
print(data.head())

# Display dataset shape
print("\nDataset Shape:")
print(data.shape)

# Display column names
print("\nColumn Names:")
print(data.columns.tolist())

# Display missing values
print("\nMissing Values:")
print(data.isnull().sum())

# =========================
# PREPARE FEATURES AND LABELS
# =========================

# Features (input variables)
X = data[iris.feature_names]

# Target labels (output classes)
y = data["target"]

# =========================
# SPLIT DATA INTO TRAINING
# AND TESTING SETS
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,      # 20% testing data
    random_state=42     # Ensures reproducible results
)

print("\n========== DATA SPLIT ==========\n")

print(f"Training Data Size: {X_train.shape[0]}")
print(f"Testing Data Size: {X_test.shape[0]}")

# =========================
# CREATE THE CLASSIFICATION MODEL
# =========================

# Initialize the Decision Tree classifier
model = DecisionTreeClassifier(random_state=42)

# =========================
# TRAIN THE MODEL
# =========================

model.fit(X_train, y_train)

print("\nModel training completed successfully.")

# =========================
# MAKE PREDICTIONS
# =========================

# Predict labels for testing data
y_pred = model.predict(X_test)

# =========================
# EVALUATE THE MODEL
# =========================

print("\n========== MODEL EVALUATION ==========\n")

# Accuracy score
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy Score: {accuracy:.2f}")

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))

# =========================
# DISPLAY SAMPLE PREDICTIONS
# =========================

print("\n========== SAMPLE PREDICTIONS ==========\n")

for i in range(5):
    actual_class = iris.target_names[y_test.iloc[i]]
    predicted_class = iris.target_names[y_pred[i]]

    print(f"Sample {i + 1}")
    print(f"Actual Class:    {actual_class}")
    print(f"Predicted Class: {predicted_class}")
    print("-" * 35)

# =========================
# PROJECT COMPLETE
# =========================

print("\nClassification project completed successfully.")