
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
data = pd.read_csv("Salary.csv")
print(data.columns)
X = data[['YearsExperience']] 
y = data['Salary'] 
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Coefficient:", model.coef_)
print("Intercept:", model.intercept_)
print("Predicted Salary:", y_pred)