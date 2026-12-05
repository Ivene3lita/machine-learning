import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/default%20of%20credit%20card%20clients.xls"
try:
    df = pd.read_excel(url, header=1)
except Exception:
    df = pd.read_excel("default of credit card clients.xls", header=1)

df.columns = [c.strip() for c in df.columns]
if "ID" in df.columns:
    df = df.drop(columns=["ID"])

target_col = "default.payment.next.month"
if target_col not in df.columns and "default payment next month" in df.columns:
    df = df.rename(columns={"default payment next month": target_col})

# Clean undocumented codes
df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

cat_cols = ["SEX", "EDUCATION", "MARRIAGE"]
num_cols = [
    "LIMIT_BAL", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]

X = df[cat_cols + num_cols]
y = df[target_col].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols),
    ]
)

pipeline = Pipeline(
    steps=[
        ("prep", preprocessor),
        (
            "clf",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)

pipeline.fit(X_train, y_train)

probs = pipeline.predict_proba(X_test)[:, 1]
preds = (probs >= 0.50).astype(int)
print("Held-out ROC-AUC:", round(roc_auc_score(y_test, probs), 4))
print(classification_report(y_test, preds, target_names=["No Default (0)", "Default (1)"]))

joblib.dump(pipeline, "borrower_model.joblib")
print("Saved borrower_model.joblib")