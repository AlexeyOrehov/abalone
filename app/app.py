from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from explainerdashboard import RegressionExplainer, ExplainerDashboard


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "abalone" / "abalone.csv"
MODEL_PATH = BASE_DIR / "abalone" / "model.joblib"

df = pd.read_csv(DATA_PATH)


missing_columns = [
    "Diameter",
    "Whole weight",
    "Shell weight"
]

for column in missing_columns:
    df[column] = df[column].fillna(df[column].median())


numeric_features = [
    "Length",
    "Diameter",
    "Height",
    "Whole weight",
    "Shucked weight",
    "Viscera weight",
    "Shell weight"
]

categorical_features = ["Sex"]

X = df[numeric_features + categorical_features]
y = df["Rings"]


_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)


pipeline = joblib.load(MODEL_PATH)

preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["knn"]


X_test_transformed = preprocessor.transform(X_test)

if hasattr(X_test_transformed, "toarray"):
    X_test_transformed = X_test_transformed.toarray()

feature_names = preprocessor.get_feature_names_out()

X_test_explain = pd.DataFrame(
    X_test_transformed,
    columns=feature_names,
    index=X_test.index
)


X_explain = X_test_explain.iloc[:100]
y_explain = y_test.iloc[:100]


explainer = RegressionExplainer(
    model,
    X_explain,
    y_explain
)

dashboard = ExplainerDashboard(
    explainer,
    title="Abalone Rings Explainer Dashboard"
)


if __name__ == "__main__":
    dashboard.run(
        host="0.0.0.0",
        port=9050,
        use_waitress=True
    )
