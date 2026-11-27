
# STEP 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib


# STEP 2: LOAD DATASET

df = pd.read_csv("Salary_data.csv")

print(df.describe())
print(df.tail())
print(df.shape)
print(df.head())


# STEP 3: OUTLIER DETECTION

num_cols = df.select_dtypes(include="number").columns

for i in num_cols:

    Q1 = df[i].quantile(0.25)
    Q3 = df[i].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    count = ((df[i] < lower) | (df[i] > upper)).sum()

    print(i, "outliers:", count)


# STEP 4: FIND MISSING VALUES

print(df.isnull().sum())


# STEP 5: HANDLE MISSING VALUES

for i in df.columns:

    if df[i].dtype == "object":
        df[i] = df[i].fillna(df[i].mode()[0])

    else:
        df[i] = df[i].fillna(df[i].median())


# STEP 6: OUTLIER CAPPING

for i in num_cols:

    Q1 = df[i].quantile(0.25)
    Q3 = df[i].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df[i] = df[i].clip(lower, upper)


# STEP 7: SPLIT X AND Y

from sklearn.model_selection import train_test_split

X = df[["Hours_Studied"]]
y = df["Exam_Marks"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# STEP 8: TRAIN MODEL

from sklearn.linear_model import LinearRegression

reg = LinearRegression()

model = reg.fit(X_train, y_train)


# STEP 9: PREDICTION

y_pred = model.predict(X_test)


# STEP 10: EVALUATION

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))


# STEP 11: VISUALIZATION

plt.scatter(X_test, y_test)

plt.plot(X_test, y_pred, color="red")

plt.xlabel("Hours Studied")
plt.ylabel("Exam Marks")
plt.title("Simple Linear Regression")

plt.show()


# STEP 12: SAVE MODEL

joblib.dump(model, "salary_training_model.pkl")

print("Model saved successfully!")
