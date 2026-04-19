import pandas as pd
import numpy as np

np.random.seed(42)

n = 500
departments = ['HR', 'IT', 'Sales', 'Finance', 'Marketing']

df = pd.DataFrame({
    'Age': np.random.randint(22, 55, n),
    'Experience': np.random.randint(1, 20, n),
    'Salary': np.random.randint(25000, 120000, n),
    'Training_Hours': np.random.randint(5, 100, n),
    'Attendance': np.random.randint(60, 100, n),
    'Department': np.random.choice(departments, n),
    'Satisfaction': np.random.randint(1, 10, n),
    'Overtime': np.random.choice([0,1], n)
})

score = (
    df['Experience'] * 2 +
    df['Training_Hours'] * 0.3 +
    df['Attendance'] * 0.5 +
    df['Satisfaction'] * 5 -
    df['Overtime'] * 3
)

df['Performance'] = pd.cut(
    score,
    bins=[0,70,120,1000],
    labels=['Low','Medium','High']
)

df.to_csv("data/employee_data.csv", index=False)

print("Dataset Created Successfully")