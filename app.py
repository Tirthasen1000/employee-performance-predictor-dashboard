import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Employee Performance Dashboard", layout="wide")

st.title("📊 Employee Performance Predictor Dashboard")

df = pd.read_csv("data/employee_data.csv")

model = joblib.load("models/employee_model.pkl")
dept_encoder = joblib.load("models/dept_encoder.pkl")
perf_encoder = joblib.load("models/perf_encoder.pkl")

menu = st.sidebar.selectbox(
    "Select Option",
    ["Home", "Dataset", "Analytics", "Predict"]
)

if menu == "Home":
    st.subheader("Project Overview")
    st.write("Predict employee performance using machine learning.")

elif menu == "Dataset":
    st.subheader("Employee Dataset")
    st.dataframe(df)

elif menu == "Analytics":
    st.subheader("Charts")

    fig, ax = plt.subplots()
    sns.countplot(x="Performance", data=df, ax=ax)
    st.pyplot(fig)

    fig2, ax2 = plt.subplots()
    sns.boxplot(x="Performance", y="Salary", data=df, ax=ax2)
    st.pyplot(fig2)

elif menu == "Predict":
    st.subheader("Predict Employee Performance")

    age = st.slider("Age", 22, 55, 30)
    exp = st.slider("Experience", 1, 20, 5)
    salary = st.number_input("Salary", 25000, 120000, 40000)
    training = st.slider("Training Hours", 5, 100, 20)
    attendance = st.slider("Attendance", 60, 100, 85)
    dept = st.selectbox("Department", ['HR','IT','Sales','Finance','Marketing'])
    satisfaction = st.slider("Satisfaction", 1, 10, 7)
    overtime = st.selectbox("Overtime", [0,1])

    if st.button("Predict"):
        dept_encoded = dept_encoder.transform([dept])[0]

        input_data = pd.DataFrame([{
            "Age": age,
            "Experience": exp,
            "Salary": salary,
            "Training_Hours": training,
            "Attendance": attendance,
            "Department": dept_encoded,
            "Satisfaction": satisfaction,
            "Overtime": overtime
        }])

        prediction = model.predict(input_data)
        result = perf_encoder.inverse_transform(prediction)

        st.success(f"Predicted Performance: {result[0]}")