
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


data = pd.read_csv("house_prices.csv")

print("✅ Dataset Loaded Successfully!\n")
print(data.head())

X = data[['SquareFootage', 'Bedrooms', 'Bathrooms']]
y = data['Price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)


mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n📊 Model Evaluation:")
print("Mean Squared Error (MSE):", round(mse, 2))
print("R² Score:", round(r2, 4))

results = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print("\n🔍 Actual vs Predicted Prices:")
print(results)

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, color='blue', edgecolors='k', alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.grid(True)
plt.show()

new_house = np.array([[2000, 3, 2]])
predicted_price = model.predict(new_house)
print(f"\n🏠 Predicted Price for 2000 sq.ft, 3BHK, 2 Bath: ${predicted_price[0]:,.2f}")
