import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("data/employee_data.csv")

plt.figure(figsize=(8,5))
sns.countplot(x="Performance", data=df)
plt.title("Performance Distribution")
plt.savefig("outputs/performance_chart.png")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x="Performance", y="Salary", data=df)
plt.title("Salary vs Performance")
plt.show()