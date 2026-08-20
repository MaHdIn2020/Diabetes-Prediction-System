import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier


def preprocess(df):
    bp_mean = round(df.loc[df["BloodPressure"] > 40, "BloodPressure"].mean())
    df.loc[df["BloodPressure"] <= 40, "BloodPressure"] = bp_mean

    bmi_mean = round(df.loc[df["BMI"] > 18, "BMI"].mean())
    df.loc[df["BMI"] < 18, "BMI"] = bmi_mean

    glucose_mean = round(df.loc[df["Glucose"] > 0, "Glucose"].mean())
    df.loc[df["Glucose"] == 0, "Glucose"] = glucose_mean

    Q1 = df["Insulin"].quantile(0.25)
    Q3 = df["Insulin"].quantile(0.75)
    IQR = Q3 - Q1
    upper_limit = round(Q3 + 1.5 * IQR)
    df["Insulin"] = df["Insulin"].clip(upper=upper_limit)

    insulin_mean = round(df.loc[df["Insulin"] > 0, "Insulin"].mean())
    df.loc[df["Insulin"] == 0, "Insulin"] = insulin_mean

    skin_median = round(df.loc[df["SkinThickness"] > 0, "SkinThickness"].median())
    df.loc[df["SkinThickness"] <= 0, "SkinThickness"] = skin_median

    return df


def train():
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    columns = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
    ]
    df = pd.read_csv(url, names=columns)

    df = preprocess(df)

    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "logistic regression": LogisticRegression(),
        "naive bayes": GaussianNB(),
        "decision tree": DecisionTreeClassifier(),
        "svm": SVC(),
        "knn": KNeighborsClassifier(),
        "adaboost": AdaBoostClassifier(n_estimators=100, random_state=42),
        "gradient boost": GradientBoostingClassifier(n_estimators=100, random_state=42),
        "random forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "xgboost": XGBClassifier(n_estimators=100, random_state=42),
    }

    best_f1 = 0
    best_model_name = None
    best_trained_model = None

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        f1 = f1_score(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        print(f"{name}: Accuracy={acc:.4f}, F1={f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_trained_model = model

    print(f"\nBest model: {best_model_name} (F1={best_f1:.4f})")

    joblib.dump(best_trained_model, "diabetes.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(X.columns.tolist(), "columns.pkl")
    print("Model artifacts saved.")


if __name__ == "__main__":
    train()
