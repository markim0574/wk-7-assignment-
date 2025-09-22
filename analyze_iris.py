# 📊 Assignment: Data Analysis with Pandas & Visualization with Matplotlib
# Dataset: Iris (from sklearn.datasets)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ================================
# Task 1: Load and Explore the Dataset
# ================================

iris_data = load_iris(as_frame=True)
df = iris_data.frame
df['species'] = df['target'].map(dict(enumerate(iris_data.target_names)))

print("✅ Dataset loaded successfully!")
print(df.head())

# Check dataset structure
print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Missing Values ---")
print(df.isnull().sum())

# ================================
# Task 2: Basic Data Analysis
# ================================

# Summary statistics
print("\n--- Summary Statistics ---")
print(df.describe())

# Grouping: average petal length by species
grouped = df.groupby("species")["petal length (cm)"].mean()
print("\n--- Average Petal Length by Species ---")
print(grouped)

# ================================
# Task 3: Data Visualization
# ================================

# 1. Line Chart (sepal length trends by index)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
plt.title("Line Chart - Sepal Length Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart (average petal length per species)
plt.figure(figsize=(6,4))
grouped.plot(kind="bar", color=["red", "green", "blue"])
plt.title("Bar Chart - Average Petal Length by Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal width)
plt.figure(figsize=(6,4))
plt.hist(df["sepal width (cm)"], bins=15, color="purple", edgecolor="black")
plt.title("Histogram - Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot (sepal length vs petal length)
plt.figure(figsize=(6,4))
sns.scatterplot(data=df, x="sepal length (cm)", y="petal length (cm)", hue="species", palette="Set2")
plt.title("Scatter Plot - Sepal Length vs Petal Length by Species")
plt.show()

# ================================
# Findings / Observations
# ================================
print("\n📌 Observations:")
print("1. Iris-setosa has the shortest petals, while Iris-virginica has the longest.")
print("2. Sepal width distribution is slightly skewed with most values between 2.5–3.5 cm.")
print("3. Scatter plot shows clear separation between species based on petal size.")
print("4. Strong positive correlation between sepal length and petal length.")
