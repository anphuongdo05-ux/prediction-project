import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# đọc dữ liệu
data = pd.read_csv("data/housing.csv")

# chia input và output
X = data[['area', 'bedrooms']]
y = data['price']

# train model
model = LinearRegression()
model.fit(X, y)

# lưu model
joblib.dump(model, "model.pkl")

print("Done training!")