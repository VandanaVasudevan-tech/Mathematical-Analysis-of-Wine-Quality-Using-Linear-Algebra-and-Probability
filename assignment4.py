import pandas as pd
import numpy as np

df = pd.read_csv('winequality-red.csv', sep=';')
print(df.isnull().sum())  # checking for missing values
# observation: The dataset contains no null (missing) values. Hence, no mean imputation was required.

print(df.duplicated().sum())
# observation: seen 240 duplicate records but retained as they represent valid repeated measurements.

print(df.dtypes)

alcohol_vector = df["alcohol"].values
citric_acid_vector = df["citric acid"].values
print(alcohol_vector.shape)
print(citric_acid_vector.shape)

X = df[["alcohol", "density"]].values
cov_matrix = np.cov(X.T)
print("covariance matrix:", cov_matrix)
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
print("Top 2 eigenvalues of the covariance matrix:")
print("Largest eigenvalue :", eigenvalues[0])
print("Smallest eigenvalue:", eigenvalues[1])

print("\nEigenvector corresponding to the largest eigenvalue:")
print(eigenvectors[:, 0])

print("\nEigenvector corresponding to the smallest eigenvalue:")
print(eigenvectors[:, 1])
print("""Interpretation: The eigenvector corresponding to the largest eigenvalue represents the direction of maximum 
variance in the data, while the eigenvector corresponding to the smallest eigenvalue represents the direction of minimum
variance.""")

Quality = df["quality"].value_counts()
print(Quality)
print("""Interpretation: The most common wine quality score in the dataset is 5.The distribution
of wine quality scores is approximately normal,centered around average-quality wines (scores 5 and 6), 
with fewer samples at very low or very high quality levels.This indicates that most wines in the dataset 
are of moderate quality.""")
