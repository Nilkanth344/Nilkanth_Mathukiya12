import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
 
FEATURES = ["Outlook", "Temperature", "Humidity", "Wind"]
TARGET = "Play_Football"
 
df = pd.read_csv("football_weather_dataset_600.csv")
X, y = df[FEATURES], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
 
model = Pipeline([
    ("encode", ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), FEATURES)]
    )),
    ("clf", DecisionTreeClassifier(max_depth=5, random_state=42)),
])
model.fit(X_train, y_train)
print(f"Test accuracy: {model.score(X_test, y_test):.2%}")

joblib.dump(model, "football.pkl")
print("Saved football.pkl")