# Implementation-of-Decision-Tree-Classifier-Model-for-Predicting-Employee-Churn

## AIM:
To write a program to implement the Decision Tree Classifier Model for Predicting Employee Churn.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import libraries (pandas, sklearn, matplotlib, etc.).  

2. Load dataset (CSV) into a DataFrame.  

3. Inspect data head(), info(), isnull().sum(), target distribution.  

4. Handle missing values (drop or impute) and encode categorical variables (LabelEncoder).  

5. Select features (X) and target (y).  

6. Split data into train and test sets (e.g., 80/20, set random_state for reproducibility).  

7. Initialize DecisionTreeClassifier (criterion = "entropy" or "gini").  

8. Train model with .fit(X_train, y_train).  

9. Predict on X_test and optionally on new samples.  

10. Evaluate using accuracy_score, confusion_matrix, classification_report.  

11. Visualize the trained tree with plot_tree and save/show the plot.  

12. Tune hyperparameters or perform cross-validation for better performance. 


## Program:
```
/*
Program to implement the Decision Tree Classifier Model for Predicting Employee Churn.
Developed by: Imesh Karthick P R
RegisterNumber: 212225060092 
*/

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn import metrics
import warnings
warnings.filterwarnings("ignore")
csv_path = "Employee.csv"   # <-- change if file is somewhere else
try:
    data = pd.read_csv(csv_path)
except FileNotFoundError:
    raise FileNotFoundError(f"File not found at {csv_path}. Update 'csv_path' to the correct location.")
print("Data shape:", data.shape)
display(data.head())
print("\nInfo:")
display(data.info())
print("\nMissing values per column:\n", data.isnull().sum())
print("\nTarget distribution (left):")
display(data["left"].value_counts())
if data.isnull().any().any():
    print("\nDropping rows with missing values...")
    data = data.dropna()
    print("New shape after dropna:", data.shape)
if 'salary' in data.columns:
    le = LabelEncoder()
    data['salary'] = le.fit_transform(data['salary'].astype(str))
    print("\nSalary classes (label encoding mapping):")
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print(mapping)
feature_cols = [
    "satisfaction_level", "last_evaluation", "number_project",
    "average_montly_hours", "time_spend_company",
    "Work_accident", "promotion_last_5years", "salary"]
missing_feats = [c for c in feature_cols if c not in data.columns]
if missing_feats:
    raise ValueError(f"Missing expected feature columns in dataset: {missing_feats}")

X = data[feature_cols]
y = data["left"]

display(X.head())
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=100, stratify=y if len(y.unique())>1 else None
)
print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")
dt = DecisionTreeClassifier(criterion="entropy", random_state=42)
dt.fit(X_train, y_train)
y_pred = dt.predict(X_test)
acc = metrics.accuracy_score(y_test, y_pred)
print(f"\nAccuracy on test set: {acc:.4f}")

print("\nConfusion Matrix:")
cm = metrics.confusion_matrix(y_test, y_pred)
print(cm)

print("\nClassification Report:")
print(metrics.classification_report(y_test, y_pred, digits=4))
new_employee = [[0.5, 0.8, 9, 260, 6, 0, 1, 2]]  # example values
pred = dt.predict(new_employee)
print(f"\nPrediction for new employee {new_employee[0]}: {pred} ->", "left" if pred[0]==1 else "stayed")
plt.figure(figsize=(14,10))
plot_tree(
    dt,
    feature_names=feature_cols,
    class_names=['stayed','left'],
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title("Decision Tree for Employee Churn")
plt.show()
importances = pd.Series(dt.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\nFeature importances:")
display(importances)


```

## Output:
<img width="1242" height="536" alt="image" src="https://github.com/user-attachments/assets/6e904b5b-db2f-4e25-9a15-ba8afe2fec72" />
<img width="1132" height="630" alt="image" src="https://github.com/user-attachments/assets/0a12586d-3527-473a-8df5-79076b25e367" />
<img width="733" height="333" alt="image" src="https://github.com/user-attachments/assets/a476edb2-75b9-47ca-9fc5-0df539b416db" />
<img width="862" height="528" alt="image" src="https://github.com/user-attachments/assets/951acb90-b719-4809-8800-2664b398479d" />
<img width="237" height="221" alt="image" src="https://github.com/user-attachments/assets/28104f1c-9ce2-44cc-8af6-ae70ac79a9a1" />



## Result:
Thus the program to implement the  Decision Tree Classifier Model for Predicting Employee Churn is written and verified using python programming.
