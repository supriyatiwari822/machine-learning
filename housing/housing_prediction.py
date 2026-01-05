from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import os
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

data = pd.read_csv("housing/Housing.csv")
# print(data.head())
# print(data.info())
# print (data.dropna(inplace=True))
# print(data.info())


yes_no_cols = ['mainroad', 'guestroom', 'basement',
               'hotwaterheating', 'airconditioning', 'prefarea']

for col in yes_no_cols:
    data[col] = data[col].map({'yes': 1, 'no': 0})
# print(data.head())

data = pd.get_dummies(data, columns=['furnishingstatus'], drop_first=True)


X = data.drop(['price'], axis=1)
y = data['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True)

train_data = X_train.join(y_train)
# train_data.hist(figsize=(15,8))
# plt.show()

# train data.corr()


model = LinearRegression()
model.fit(X_train, y_train)

# try:
#     sample_prediction = model.predict(X_test.head(1))
#     print("\nModel can successfully make predictions.")
# except Exception as e:
#     print(f"\nModel fitting might have failed. Error during prediction: {e}")


print("Current working directory:", os.getcwd())

filename = "linear_model.pkl"

with open(filename, "wb") as file:
    pickle.dump(model, file)


y_pred = model.predict(X_test)
# print(y_pred)
# print(y_test)


r2 = r2_score(y_test, y_pred)
print("R2 score:", r2)


rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("RMSE:", rmse)


model.intercept_

# slope
model.coef_[0]


# Suppose new_data is a DataFrame of the new rows
data['furnishingstatus_semi-furnished'] = data['furnishingstatus_semi-furnished'].astype(
    int)
data['furnishingstatus_unfurnished'] = data['furnishingstatus_unfurnished'].astype(
    int)
# print(X_train.columns)
# print(len(X_train.columns))


newdata = int(input("Enter 1 if you want to predict the price of house on basis of 'area', 'bedrooms', 'bathrooms', 'stories', 'mainroad', 'guestroom','basement', 'hotwaterheating', 'airconditioning', 'parking', 'prefarea','furnishingstatus_semi-furnished', 'furnishingstatus_unfurnished' "))
if newdata == 1:
    to_predict_value =input(
        "input data in this format 'area', 'bedrooms', 'bathrooms', 'stories', 'mainroad', 'guestroom','basement', 'hotwaterheating', 'airconditioning', 'parking', 'prefarea','furnishingstatus_semi-furnished', 'furnishingstatus_unfurnished'")
# first_house = [[7420, 4, 2, 3, 1, 0, 0, 0, 1, 2, 1, 0,0]]  # adjust column order exactly

string_list = to_predict_value.split(',')  
number_list = [float(x.strip()) for x in string_list]

first_house = [number_list]



predicted_price = model.predict(first_house)
print("Predicted Price:", predicted_price[0])
