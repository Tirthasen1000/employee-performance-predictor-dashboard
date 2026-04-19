import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

df = pd.read_csv("data/employee_data.csv")

dept_encoder = LabelEncoder()
perf_encoder = LabelEncoder()

df["Department"] = dept_encoder.fit_transform(df["Department"])
df["Performance"] = perf_encoder.fit_transform(df["Performance"])

X = df.drop("Performance", axis=1)
y = df["Performance"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)
print("Model Accuracy:", round(acc*100,2), "%")

joblib.dump(model, "models/employee_model.pkl")
joblib.dump(dept_encoder, "models/dept_encoder.pkl")
joblib.dump(perf_encoder, "models/perf_encoder.pkl")

print("Model Saved Successfully")