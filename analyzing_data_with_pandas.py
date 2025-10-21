# ==============================================
# Analyzing Data with Pandas and Visualizing Results with Matplotlib
# Author: Lourine Otieno
# ==============================================

# Step 1: Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Step 2: Load and Explore Dataset
try:
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    print("✅ Dataset loaded successfully.\n")
except FileNotFoundError:
    print("❌ File not found.")
except Exception as e:
    print("❌ Unexpected error:", e)

# Display first few rows
print("First 5 rows of the dataset:")
print(df.head())

# Display dataset information
print("\nDataset Info:")
print(df.info())

# Check for missing values
print("\nMissing Values:\n", df.isnull().sum())

# Clean dataset (no missing values in Iris)
df = df.dropna()

# Step 3: Basic Data Analysis
print("\nBasic Statistics:")
print(df.describe())

# Grouping by species and computing mean
group_means = df.groupby('species').mean(numeric_only=True)
print("\nAverage measurements per species:\n", group_means)

# Step 4: Observations
print("\nObservations:")
print("1️⃣ Iris-setosa has the smallest petal and sepal sizes.")
print("2️⃣ Iris-virginica generally has the largest measurements.")
print("3️⃣ There is a clear distinction between species based on petal length.")

# Step 5: Data Visualization
sns.set(style="whitegrid")   # prettier plots

# 1. Line Chart - Petal length trend (first 30 samples)
plt.figure(figsize=(8,5))
plt.plot(df.index[:30], df['petal length (cm)'][:30], marker='o', color='purple')
plt.title("Line Chart: Petal Length Trend (First 30 Samples)")
plt.xlabel("Sample Index")
plt.ylabel("Petal Length (cm)")
plt.show()

# 2. Bar Chart - Average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x='species', y='petal length (cm)', data=df, ci=None, palette='Set2')
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram - Distribution of sepal length
plt.figure(figsize=(8,5))
plt.hist(df['sepal length (cm)'], bins=15, color='teal', edgecolor='black')
plt.title("Histogram: Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot - Sepal vs Petal Length
plt.figure(figsize=(8,5))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df, palette='deep')
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# Step 6: Findings
print("\n📊 Final Findings:")
print("- Iris-setosa has smaller petals and sepals.")
print("- Iris-virginica has the largest petal dimensions.")
print("- Sepal length and petal length show a positive correlation.")
print("- Dataset is clean and balanced across species.")
print("\n✅ Analysis Complete!")
