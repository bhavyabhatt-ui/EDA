# Exploratory Data Analysis (EDA)
# Dataset: Iris Dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the dataset
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
df = pd.read_csv(url)

# 2. Display first 5 rows
print("First 5 rows:")
print(df.head())

# 3. Dataset information
print("\nDataset Information:")
print(df.info())

# 4. Dataset shape
print("\nDataset Shape:")
print(df.shape)

# 5. Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# 6. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 7. Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# 8. Data types
print("\nData Types:")
print(df.dtypes)

# 9. NumPy operations
print("\nMean of Numeric Columns:")
print(np.mean(df.select_dtypes(include=np.number), axis=0))

print("\nStandard Deviation:")
print(np.std(df.select_dtypes(include=np.number), axis=0))

# 10. Correlation matrix
correlation = df.select_dtypes(include=np.number).corr()

print("\nCorrelation Matrix:")
print(correlation)

# 11. Plot correlation heatmap
plt.figure(figsize=(8, 5))
sns.heatmap(correlation, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# 12. Pair plot
sns.pairplot(df, hue="species")
plt.show()

# 13. Histograms
df.hist(figsize=(10, 8))
plt.suptitle("Distribution of Numerical Features")
plt.show()