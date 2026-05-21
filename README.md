# 🌸 Data Classification with Machine Learning

> A beginner-friendly supervised learning project that trains a Decision Tree classifier on the classic Iris dataset — from raw data to evaluated predictions in one clean Python script.

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn)](https://scikit-learn.org)
[![pandas](https://img.shields.io/badge/pandas-Data-green?logo=pandas)](https://pandas.pydata.org)

---

## 📌 Project Overview

This project walks through a complete **supervised machine learning classification workflow** using the well-known [Iris dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-dataset). It covers every stage of a typical ML pipeline: loading data, exploring it, splitting it, training a model, and evaluating its performance — all in a single, well-commented Python script.

---

![Data Classification](/images/1.png)

---

## 🎯 Goals

- Load and explore a real-world dataset using pandas
- Split data into training and testing sets for unbiased evaluation
- Train a Decision Tree classifier using scikit-learn
- Make predictions and measure model accuracy
- Output a full classification report and confusion matrix

---

![Data Classification](/images/2.png)

---

## 📁 Project Structure

```
data-classification/
│
└── main.py          # Full ML pipeline — data loading through evaluation
```

---

## ⚙️ Tech Stack

| Library | Purpose |
|---|---|
| `pandas` | Loading and exploring the dataset as a DataFrame |
| `scikit-learn` | Dataset, model, train/test split, and evaluation metrics |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.x
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/qubinqalati/data-classification.git

# Navigate into the project folder
cd data-classification

# Install required libraries
pip install pandas scikit-learn
```

### Run the Script

```bash
python main.py
```

---

## 📊 Sample Output

```
========== DATASET OVERVIEW ==========

First 5 Rows:
   sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm)  target
0                5.1               3.5                1.4               0.2       0
1                4.9               3.0                1.4               0.2       0
...

Dataset Shape: (150, 5)

========== DATA SPLIT ==========

Training Data Size: 120
Testing Data Size: 30

Model training completed successfully.

========== MODEL EVALUATION ==========

Accuracy Score: 1.00

Confusion Matrix:
[[10  0  0]
 [ 0  9  0]
 [ 0  0 11]]

Classification Report:
              precision    recall  f1-score   support
      setosa       1.00      1.00      1.00        10
  versicolor       1.00      1.00      1.00         9
   virginica       1.00      1.00      1.00        11

========== SAMPLE PREDICTIONS ==========

Sample 1
Actual Class:    versicolor
Predicted Class: versicolor
-----------------------------------
```

---

## 🧠 How It Works

The script follows a standard ML pipeline from start to finish:

```
Raw Data  →  Explore  →  Split (80/20)  →  Train Model  →  Predict  →  Evaluate
```

**Step-by-step breakdown:**

**1. Load the Dataset**
The Iris dataset is loaded directly from scikit-learn and converted to a pandas DataFrame for easy exploration. It contains 150 samples across 3 flower species, with 4 numeric features each.

**2. Explore the Data**
The script prints the first 5 rows, dataset shape, column names, and a check for missing values — a habit that's essential in real-world data science.

**3. Split into Training and Testing Sets**
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Result: 120 training samples, 30 testing samples
```

**4. Train the Model**
A `DecisionTreeClassifier` is trained on the 80% training slice. Decision trees learn a series of feature-based rules to classify new data.

**5. Evaluate**
The model is assessed using:
- **Accuracy Score** — overall percentage of correct predictions
- **Confusion Matrix** — shows correct vs. misclassified results per class
- **Classification Report** — precision, recall, and F1-score per class

---

![ML pipeline](/images/ml-development-lifecycle-diagram.jpg)

---

## 🔑 Key Concepts Demonstrated

- **Supervised Learning** — the model learns from labelled examples (features + known class)
- **Train/Test Split** — holding out unseen data ensures honest evaluation
- **Decision Tree Classifier** — a model that learns if-then rules from features
- **Evaluation Metrics** — accuracy, precision, recall, and F1-score explained in output
- **Data Handling with pandas** — real-world data manipulation patterns

---

## 🔮 Future Improvements

- [ ] Add matplotlib/seaborn visualisations (scatter plots, heatmap, decision tree)
- [ ] Try alternative classifiers: K-Nearest Neighbours, Random Forest, SVM
- [ ] Load an external dataset from a CSV file instead of a built-in
- [ ] Add cross-validation for more robust accuracy estimates
- [ ] Build a simple prediction interface with user input
- [ ] Export the trained model using `joblib` for reuse

---

## 📚 What I Learned

This project introduced the core stages of a supervised machine learning workflow. Training a classifier on the Iris dataset is a rite of passage for ML beginners — it demonstrates that with the right data and a simple algorithm, a model can learn to distinguish between categories with very high accuracy, purely from numeric measurements.

---

## 🔗 Repository

[github.com/qubinqalati/data-classification](https://github.com/qubinqalati/data-classification)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

*From raw data to accurate predictions — one decision at a time. 🌸*