import pandas as pd #type: ignore
import sklearn.model_selection # type: ignore

df = pd.read_csv("cleaned_breast_cancer_dataset.csv")



# Target + Feature
y = df["diagnosis"]

X = df.drop(columns=["diagnosis"])



#80:20 Train test Split
# random_state ensures reproducibility
# stratify=y preserves class distribution

X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

#Info 
print("Preprocessing Complete\n")

print("Feature Matrix Shape:", X.shape)
print("Target Variable Shape:", y.shape)

print("\nTraining Feature Shape:", X_train.shape)
print("Testing Feature Shape:", X_test.shape)

print("\nTraining Labels Shape:", y_train.shape)
print("Testing Labels Shape:", y_test.shape)


#Final dataset saving - Cleande + Prepd
X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)

y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

print("\nPreprocessed datasets saved successfully.")