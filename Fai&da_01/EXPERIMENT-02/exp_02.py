
import pandas as pd
import numpy as np

# 1. Load the Titanic dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

df = pd.read_csv(url)

print("Original Dataset:")
print(df.head())

# 2. Inspect the dataset
print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Shape:")
print(df.shape)

# 3. Handle missing values
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Remove Cabin column because it has many missing values
df.drop(columns=['Cabin'], inplace=True)

# 4. Remove duplicate records
df.drop_duplicates(inplace=True)

# 5. Correct data types
df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
df['Fare'] = pd.to_numeric(df['Fare'], errors='coerce')

print("\nCleaned Dataset:")
print(df.head())

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# 6. Filter the data
print("\nPassengers above 30 years:")
print(df[df['Age'] > 30][['Name', 'Age', 'Fare']].head())

# 7. Sort the data
print("\nPassengers sorted by Fare:")
print(df.sort_values(by='Fare', ascending=False)[['Name', 'Fare']].head())

# 8. Group and aggregate the data
print("\nAverage Age and Fare by Passenger Class:")
print(df.groupby('Pclass')[['Age', 'Fare']].mean())

print("\nSurvival Count:")
print(df.groupby('Survived').size())

# 9. NumPy vectorised calculation
fares = df['Fare'].to_numpy()

# Vectorised calculation
vector_result = fares * 2

# Equivalent Python loop
loop_result = []
for fare in fares:
    loop_result.append(fare * 2)

print("\nNumPy Vectorised Result:")
print(vector_result[:5])

print("\nPython Loop Result:")
print(loop_result[:5])

# 10. Compare the results
print("\nAre both results equal?")
print(np.allclose(vector_result, loop_result))

print("\nData cleaning and manipulation completed successfully!")
