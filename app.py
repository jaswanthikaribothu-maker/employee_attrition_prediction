
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# --------------------------------
# STEP 1: Load Dataset
# --------------------------------

df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

# --------------------------------
# STEP 2: Data Preprocessing
# --------------------------------

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

# Remove unnecessary columns
df = df.drop(columns=[
    "EmployeeNumber",
    "EmployeeCount",
    "Over18",
    "StandardHours"
])

# Separate input and target
X = df.drop("Attrition", axis=1)
y = df["Attrition"].map({"Yes": 1, "No": 0})

# Convert categorical columns into numerical values
X = pd.get_dummies(X, drop_first=True)

print("\nPreprocessing Completed!")
print("Input Features:", X.shape)
print("Target Values:", y.shape)

print("\nAttrition Distribution:")
print(y.value_counts())

# --------------------------------
# STEP 3: Split Dataset
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nDataset Splitting Completed!")
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# --------------------------------
# STEP 4: Train Random Forest Model
# --------------------------------

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel Training Completed!")

# --------------------------------
# STEP 5: Make Predictions
# --------------------------------


from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score

# Get prediction probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# Compare different thresholds
print("\nThreshold Comparison")

for threshold in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:

    y_pred = (y_prob >= threshold).astype(int)

    print("\nThreshold:", threshold)
    print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2))
    print("Precision:", round(precision_score(y_test, y_pred), 2))
    print("Recall:", round(recall_score(y_test, y_pred), 2))
    print("F1 Score:", round(f1_score(y_test, y_pred), 2))
    # Save trained model
joblib.dump(model, "attrition_model.pkl")

# Save feature columns
joblib.dump(X.columns.tolist(), "model_columns.pkl")

# Save threshold
joblib.dump(0.35, "threshold.pkl")

print("\nModel saved successfully!")
print("Feature columns saved successfully!")
print("Threshold saved successfully!")
