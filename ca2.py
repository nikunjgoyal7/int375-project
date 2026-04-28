# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score

path = "/Users/nikutani/Downloads/A-1_NO_OF_VILLAGES_TOWNS_HOUSEHOLDS_POPULATION_AND_AREA.xlsx"

data = pd.read_excel(path, skiprows=3, usecols=[3,4,10,13,14])

data.columns = ["Level","Name","Population","Area","Density"]

data = data.dropna()
data = data.drop_duplicates()

data = data[data["Level"] == "STATE"]

data["State"] = data["Name"]

data = data[["State","Population","Area","Density"]]

data_original = data.copy()

print(data_original.head())
print(data_original.describe())

state_pop = data_original.groupby("State")["Population"].sum().sort_values(ascending=False).head(10)
print(state_pop)

state_pop.plot(kind="bar")
plt.xticks(rotation=45)
plt.title("Top 10 States by Population")
plt.show()

top5 = state_pop.head(5)

plt.pie(top5, labels=top5.index, autopct='%1.1f%%')
plt.title("Top 5 States Population Share")
plt.show()

plt.scatter(data_original["Area"], data_original["Population"])
plt.xlabel("Area")
plt.ylabel("Population")
plt.title("Area vs Population")
plt.show()

plt.scatter(data_original["Density"], data_original["Population"])
plt.xlabel("Density")
plt.ylabel("Population")
plt.title("Density vs Population")
plt.show()

sns.histplot(data_original["Population"], bins=20)
plt.title("Population Distribution")
plt.show()

sns.boxplot(x=data_original["Population"])
plt.title("Population Boxplot")
plt.show()

scaler = MinMaxScaler()
data[["Population","Area","Density"]] = scaler.fit_transform(data[["Population","Area","Density"]])

X = data[["Area","Density"]]
y = data[["Population"]]

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

plt.scatter(data["Area"], data["Population"])
plt.plot(data["Area"], model.predict(X))
plt.title("Regression Line")
plt.show()

sns.heatmap(data.select_dtypes(include=np.number).corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()