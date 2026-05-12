import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning Libraries

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================
# Step 1: Load Dataset
# =========================

df = pd.read_csv("diabetic_data.xls")

# =========================
# Step 2: Show Dataset Info
# =========================

print("First 5 Rows:\n")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:\n")
print(df.columns)

# =========================
# Step 3: Handle Missing Values
# =========================

# Replace ? with NaN
df.replace('?', np.nan, inplace=True)

# Fill missing values
df.fillna(0, inplace=True)

# =========================
# Step 4: Visualization
# =========================

plt.figure(figsize=(6, 4))

sns.countplot(x='readmitted', data=df)

plt.title("Readmitted Patients Count")
plt.xlabel("Readmitted")
plt.ylabel("Count")

plt.show()

# =========================
# Step 5: Convert Target Column
# =========================

# Convert readmitted column into binary
# NO = 0
# >30 or <30 = 1

df['readmitted'] = df['readmitted'].replace({
    'NO': 0,
    '>30': 1,
    '<30': 1
})

# =========================
# Step 6: Convert Text Columns to Numbers
# =========================

df = pd.get_dummies(df, drop_first=True)

# =========================
# Step 7: Split Data
# =========================

X = df.drop("readmitted", axis=1)

y = df["readmitted"]

# =========================
# Step 8: Train-Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# Step 9: Train Model
# =========================

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# =========================
# Step 10: Predictions
# =========================

y_pred = model.predict(X_test)

# =========================
# Step 11: Accuracy
# =========================

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(round(accuracy * 100, 2), "%")

# =========================
# Classification Report
# =========================

print("\nClassification Report:\n")

print(classification_report(y_test, y_pred))

# =========================
# Confusion Matrix
# =========================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:\n")

print(cm)

# =========================
# Confusion Matrix Visualization
# =========================

plt.figure(figsize=(5, 4))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.title("Confusion Matrix")

plt.show()