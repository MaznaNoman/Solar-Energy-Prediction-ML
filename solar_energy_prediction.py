#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Converted from Jupyter Notebook: notebook.ipynb
Conversion Date: 2025-08-29T09:31:35.965Z
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

data=pd.read_csv(r"C:\Users\Boss\Downloads\NASA POWER DATA(2015-20).csv",skiprows=15)

data.head(10)

data.shape

data.info()

data.isnull().sum()

import seaborn as sns
import matplotlib.pyplot as plt

input_vars = ["T2M", "RH2M", "WS2M", "PS", "ALLSKY_SFC_SW_DIFF", "ALLSKY_SFC_SW_DNI"]
output = "ALLSKY_SFC_SW_DWN"
output_var = "ALLSKY_SFC_SW_DWN"

# Pairplot (Inputs + Output)
sns.pairplot(data[input_vars + [output_var]])
plt.suptitle("Pairplot of Inputs vs Output")
plt.show()



a = data[input_vars + [output_var]].corr()

sns.heatmap(data=a.corr(),annot=True)
plt.show()

data.info()

inputt= ["T2M", "RH2M", "WS2M", "PS", "ALLSKY_SFC_SW_DIFF", "ALLSKY_SFC_SW_DNI"]

output = "ALLSKY_SFC_SW_DWN"

x=data[inputt]
y = data[output] 

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(x,y, test_size=0.2, random_state=42)

from sklearn.linear_model import LinearRegression

lr= LinearRegression()
lr.fit(x_train, y_train)

y_pred = lr.predict(x_test)

comparison = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print(comparison.head(10))

(lr.score(x_test, y_test))*100

plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, color="blue", alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')  

plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted(using Linear Regression)")
plt.show()


rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(x_train, y_train)

y_pred_rf=rf.predict(x_test)

comparison_rf = pd.DataFrame({'Actual': y_test, 'Predicted_RF': y_pred_rf})
print(comparison_rf.head(10))

(rf.score(x_test, y_test))*100

plt.figure(figsize=(6,4))
plt.scatter(y_test, y_pred_rf, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted - Random Forest(using Random Forest Regression)")
plt.show()

from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error

mae_lr=mean_absolute_error(y_test,y_pred)
mse_lr=mean_squared_error(y_test,y_pred)

r2_lr=r2_score(y_test,y_pred)

mae_rf=mean_absolute_error(y_test,y_pred_rf)
mse_rf=mean_squared_error(y_test,y_pred_rf)

r2_rf=r2_score(y_test,y_pred_rf)

COMPARISON=pd.DataFrame({
    "Metric":["mae","mse","R^2_Score"],
    "Linear Regression":[mae_lr,mse_lr,r2_lr],
    "Random Forest":[mae_rf,mse_rf,r2_rf]})

print(COMPARISON)