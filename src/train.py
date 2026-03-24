import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ======================
# 1. Load Dataset
# ======================
# Base directory (project root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "diabetes.csv")

df = pd.read_csv(DATA_PATH)

print("Dataset Loaded ✅")
print(df.head())

# ======================
# 2. Data Preprocessing
# ======================

# Replace zero values in specific columns with median (for medical data)
cols_with_zero_as_nan = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in cols_with_zero_as_nan:
    df[col] = df[col].replace(0, np.nan)
    df[col].fillna(df[col].median(), inplace=True)

# Features & Target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save the scaler for later use in Flask app
os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)
joblib.dump(scaler, os.path.join(BASE_DIR, "models", "scaler.pkl"))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# ======================
# 3. Model Training with Grid Search
# ======================

# Logistic Regression
log_reg_params = {'C': [0.01, 0.1, 1, 10]}
log_reg = GridSearchCV(LogisticRegression(max_iter=500), log_reg_params, cv=5, scoring='accuracy')
log_reg.fit(X_train, y_train)

# Random Forest
rf_params = {'n_estimators': [100, 200], 'max_depth': [4, 6, 8]}
rf = GridSearchCV(RandomForestClassifier(), rf_params, cv=5, scoring='accuracy')
rf.fit(X_train, y_train)

# XGBoost
xgb_params = {'n_estimators': [100, 200], 'max_depth': [3, 5], 'learning_rate': [0.01, 0.1]}
xgb = GridSearchCV(XGBClassifier(eval_metric='logloss'), xgb_params, cv=5, scoring='accuracy')
xgb.fit(X_train, y_train)

# ======================
# 4. Model Evaluation
# ======================
models = {
    "Logistic Regression": log_reg.best_estimator_,
    "Random Forest": rf.best_estimator_,
    "XGBoost": xgb.best_estimator_
}

best_model = None
best_score = 0

for name, model in models.items():
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    if acc > best_score:
        best_score = acc
        best_model = model

# Save best model
joblib.dump(best_model, os.path.join(BASE_DIR, "models", "best_model.pkl"))
print(f"\nBest model saved: {type(best_model).__name__} ✅ with accuracy {best_score:.4f}")

# ======================
# 5. Feature Importance Visualization
# ======================
os.makedirs(os.path.join(BASE_DIR, "reports"), exist_ok=True)

if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
    features = df.drop("Outcome", axis=1).columns
    sns.barplot(x=importances, y=features)
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "reports", "feature_importance.png"))
    plt.show()

# Confusion Matrix
cm = confusion_matrix(y_test, best_model.predict(X_test))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(os.path.join(BASE_DIR, "reports", "confusion_matrix.png"))
plt.show()

# ======================
# 6. Save CSV Template for Users
# ======================
template_path = os.path.join(BASE_DIR, "data", "prediction_template.csv")
template_df = pd.DataFrame(columns=X.columns)

# Add example row (optional)
template_df.loc[0] = [
    2,    # Pregnancies
    120,  # Glucose
    70,   # BloodPressure
    20,   # SkinThickness
    85,   # Insulin
    25.5, # BMI
    0.35, # DiabetesPedigreeFunction
    33    # Age
]

template_df.to_csv(template_path, index=False)
print(f"Template CSV saved at: {template_path} ✅")
