
import pandas as pd
import numpy as np

import joblib

import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


df = pd.read_csv("dataset/Lung Cancer Dataset.csv")

# df["PULMONARY_DISEASE"].value_counts()

# for col in df.columns:
#     print(f"{col}: {df[col].nunique()} unique values")



# sns.countplot(x="PULMONARY_DISEASE", data=df)

# plt.title("Pulmonary Disease Distribution")
# plt.show()



# distribution = df["PULMONARY_DISEASE"].value_counts(normalize=True) * 100

# for label, percentage in distribution.items():
#     print(f"Class {label}: {percentage:.2f}%")

df = df.replace({
    "Yes": 1,
    "No": 0,
    "YES": 1,
    "NO": 0
})
# plt.figure(figsize=(15,10))

# sns.heatmap(df.corr(), annot=True, cmap="coolwarm")

# plt.title("Correlation Matrix")

# plt.show()

# total_missing = df.isnull().sum().sum()

# print(f"\nTotal Missing Values: {total_missing}")

# if total_missing == 0:
#     print("No missing values found.")
# else:
#     print("Dataset contains missing values.")
# print("Data Types:\n")
# print(df.dtypes)

# for col in df.columns:
#     print(f"\n{col}")
#     print(df[col].value_counts())

# print("=" * 50)
# print("DATA TYPES BEFORE ENCODING")
# print("=" * 50)

# print(df.dtypes)


# print("=" * 50)
# print("UNIQUE VALUES")
# print("=" * 50)

# for col in df.columns:
#     print(f"\n{col}")
#     print(df[col].unique())

df["PULMONARY_DISEASE"] = df["PULMONARY_DISEASE"].astype(int)
# print(df.dtypes) 

X = df.drop("PULMONARY_DISEASE", axis=1)

y = df["PULMONARY_DISEASE"]

# print("FEATURES (X)")
# print(X.head())
# print("\nShape of X:", X.shape)
  
# print("=" * 50)
# print("DATA PREPROCESSING SUMMARY")
# print("=" * 50)

# print(f"Number of Features : {X.shape[1]}")
# print(f"Number of Samples  : {X.shape[0]}")
# print(f"Target Name        : {y.name}")

# print("\nTarget Distribution:")
# print(y.value_counts())

# print("\n Data Preprocessing Completed Successfully!")  

# correlation = df.corr()["PULMONARY_DISEASE"].sort_values(ascending=False)

# print(correlation)

# numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns

continuous_cols = ["AGE", "ENERGY_LEVEL", "OXYGEN_SATURATION"]

for col in continuous_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = ((df[col] < lower) | (df[col] > upper)).sum()

    print(f"{col}: {outliers} outliers")


target = "PULMONARY_DISEASE"

print("Target Variable:")
print(target)

X = df.drop(columns=[target])
y = df[target]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)



scaler = StandardScaler()
continuous_cols = ["AGE", "ENERGY_LEVEL", "OXYGEN_SATURATION"]

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[continuous_cols] = scaler.fit_transform(X_train[continuous_cols])
X_test_scaled[continuous_cols] = scaler.transform(X_test[continuous_cols])

X_train_scaled = X_train_scaled.reset_index(drop=True)
X_test_scaled = X_test_scaled.reset_index(drop=True)

# print(X_train_scaled[["AGE", "ENERGY_LEVEL", "OXYGEN_SATURATION"]].head())


lr = LogisticRegression(random_state=42)

lr.fit(X_train_scaled, y_train)


dt = DecisionTreeClassifier(random_state=42)

dt.fit(X_train, y_train)

rf = RandomForestClassifier(random_state=42)

rf.fit(X_train, y_train)


xgb = XGBClassifier(
    random_state=42,
    eval_metric="logloss"
)

xgb.fit(X_train, y_train)


lr_pred = lr.predict(X_test_scaled)

print("="*60)
print("LOGISTIC REGRESSION")
print("="*60)

print("Accuracy :", accuracy_score(y_test, lr_pred))
print("Precision:", precision_score(y_test, lr_pred))
print("Recall   :", recall_score(y_test, lr_pred))
print("F1-Score :", f1_score(y_test, lr_pred))

print("\nClassification Report")
print(classification_report(y_test, lr_pred))

print("Confusion Matrix")
print(confusion_matrix(y_test, lr_pred))

dt_pred = dt.predict(X_test)

print("="*60)
print("DECISION TREE")
print("="*60)

print("Accuracy :", accuracy_score(y_test, dt_pred))
print("Precision:", precision_score(y_test, dt_pred))
print("Recall   :", recall_score(y_test, dt_pred))
print("F1-Score :", f1_score(y_test, dt_pred))

print("\nClassification Report")
print(classification_report(y_test, dt_pred))

print("Confusion Matrix")
print(confusion_matrix(y_test, dt_pred))


rf_pred = rf.predict(X_test)

print("="*60)
print("RANDOM FOREST")
print("="*60)

print("Accuracy :", accuracy_score(y_test, rf_pred))
print("Precision:", precision_score(y_test, rf_pred))
print("Recall   :", recall_score(y_test, rf_pred))
print("F1-Score :", f1_score(y_test, rf_pred))

print("\nClassification Report")
print(classification_report(y_test, rf_pred))

print("Confusion Matrix")
print(confusion_matrix(y_test, rf_pred))


xgb_pred = xgb.predict(X_test)

print("="*60)
print("XGBOOST")
print("="*60)

print("Accuracy :", accuracy_score(y_test, xgb_pred))
print("Precision:", precision_score(y_test, xgb_pred))
print("Recall   :", recall_score(y_test, xgb_pred))
print("F1-Score :", f1_score(y_test, xgb_pred))

print("\nClassification Report")
print(classification_report(y_test, xgb_pred))

print("Confusion Matrix")
print(confusion_matrix(y_test, xgb_pred))

results = {
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost"
    ],
    "Accuracy": [
        accuracy_score(y_test, lr_pred),
        accuracy_score(y_test, dt_pred),
        accuracy_score(y_test, rf_pred),
        accuracy_score(y_test, xgb_pred)
    ],
    "Precision": [
        precision_score(y_test, lr_pred),
        precision_score(y_test, dt_pred),
        precision_score(y_test, rf_pred),
        precision_score(y_test, xgb_pred)
    ],
    "Recall": [
        recall_score(y_test, lr_pred),
        recall_score(y_test, dt_pred),
        recall_score(y_test, rf_pred),
        recall_score(y_test, xgb_pred)
    ],
    "F1-Score": [
        f1_score(y_test, lr_pred),
        f1_score(y_test, dt_pred),
        f1_score(y_test, rf_pred),
        f1_score(y_test, xgb_pred)
    ]
}

results_df = pd.DataFrame(results)

print("="*60)
print("MODEL COMPARISON")
print("="*60)
print(results_df)

# joblib.dump(rf, "best_model.pkl")

# print("Best model saved successfully!")

# model = joblib.load("models/best_model.pkl")

# print(model)

# joblib.dump(scaler, "scaler.pkl")

# print("Scaler saved successfully!")

model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")

df["PULMONARY_DISEASE"] = df["PULMONARY_DISEASE"].map({
    0: "No",
    1: "Yes"
})

print(df["PULMONARY_DISEASE"].value_counts())

print(df["PULMONARY_DISEASE"].unique())




# importance = pd.DataFrame({
#     "Feature": X_train.columns,
#     "Importance": rf.feature_importances_
# })

# importance = importance.sort_values(by="Importance", ascending=False)

# print("=" * 50)
# print("FEATURE IMPORTANCE")
# print("=" * 50)
# print(importance)

# low_importance = importance[importance["Importance"] < 0.01]

# print("=" * 50)
# print("LOW IMPORTANCE FEATURES")
# print("=" * 50)

# print(low_importance)


# importance = importance.sort_values(by="Importance")

# plt.figure(figsize=(8,6))
# plt.barh(importance["Feature"], importance["Importance"])
# plt.title("Feature Importance - Random Forest")
# plt.xlabel("Importance Score")
# plt.ylabel("Features")
# plt.show()


print("="*70)
print("SANITY CHECKS - MODEL COMPARISON")
print("="*70)

# ==========================================
# EDIT THIS PATIENT DATA ANYTIME
# ==========================================

sample = pd.DataFrame({

    "AGE": [45],
    "GENDER": [1],
    "SMOKING": [1],
    "FINGER_DISCOLORATION": [0],
    "MENTAL_STRESS": [1],
    "EXPOSURE_TO_POLLUTION": [1],
    "LONG_TERM_ILLNESS": [0],
    "ENERGY_LEVEL": [70],
    "IMMUNE_WEAKNESS": [1],
    "BREATHING_ISSUE": [1],
    "ALCOHOL_CONSUMPTION": [0],
    "THROAT_DISCOMFORT": [1],
    "OXYGEN_SATURATION": [94],
    "CHEST_TIGHTNESS": [1],
    "FAMILY_HISTORY": [0],
    "SMOKING_FAMILY_HISTORY": [1],
    "STRESS_IMMUNE": [1]

})

sample_scaled = sample.copy()

sample_scaled[continuous_cols] = scaler.transform(
    sample[continuous_cols]
)


lr_pred = lr.predict(sample_scaled)[0]
dt_pred = dt.predict(sample)[0]
rf_pred = rf.predict(sample)[0]
xgb_pred = xgb.predict(sample)[0]

print("\nPatient Data")
print(sample)

print("\nPredictions")
print("-"*50)

print(f"Logistic Regression : {'Yes' if lr_pred == 1 else 'No'}")
print(f"Decision Tree       : {'Yes' if dt_pred == 1 else 'No'}")
print(f"Random Forest       : {'Yes' if rf_pred == 1 else 'No'}")
print(f"XGBoost             : {'Yes' if xgb_pred == 1 else 'No'}")


lr_prob = lr.predict_proba(sample_scaled)[0]
dt_prob = dt.predict_proba(sample)[0]
rf_prob = rf.predict_proba(sample)[0]
xgb_prob = xgb.predict_proba(sample)[0]

print("\nPredictions")
print("-"*70)

print(f"Logistic Regression : {'Yes' if lr_pred == 1 else 'No'} ({max(lr_prob)*100:.2f}%)")

print(f"Decision Tree       : {'Yes' if dt_pred == 1 else 'No'} ({max(dt_prob)*100:.2f}%)")

print(f"Random Forest       : {'Yes' if rf_pred == 1 else 'No'} ({max(rf_prob)*100:.2f}%)")

print(f"XGBoost             : {'Yes' if xgb_pred == 1 else 'No'} ({max(xgb_prob)*100:.2f}%)")

