import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("abalone.csv")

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

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

preprocessor = ColumnTransformer([
    (
        "num",
        StandardScaler(),
        numeric_features
    ),
    (
        "cat",
        OneHotEncoder(handle_unknown="ignore"),
        categorical_features
    )
])

model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "knn",
        KNeighborsRegressor(
            n_neighbors=20,
            weights="distance",
            p=2
        )
    )
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

print(f"MAE: {mae:.3f}")

joblib.dump(model, "model.joblib")

print("Модель сохранена в model.joblib")