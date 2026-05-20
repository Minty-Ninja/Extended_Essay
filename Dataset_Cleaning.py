import pandas as pd # type: ignore


df = pd.read_csv("data.csv")


print("Original Dataset Shape:", df.shape)
print("\nMissing Values:\n")
print(df.isnull().sum())



if "Unnamed: 32" in df.columns:
    df.drop(columns=["Unnamed: 32"], inplace=True)


duplicates = df.duplicated().sum()
df.drop_duplicates(inplace=True)


if "id" in df.columns:
    df.drop(columns=["id"], inplace=True)


df["diagnosis"] = df["diagnosis"].map({
    "M": 1, #Malignant = 1
    "B": 0. #Benign = 0
})


print("\nDuplicates Removed:", duplicates)

print("\nFinal Dataset Shape:", df.shape)

print("\nRemaining Missing Values:\n")
print(df.isnull().sum())

df.to_csv("cleaned_breast_cancer_dataset.csv", index=False)

print("\nCleaned dataset saved successfully.")