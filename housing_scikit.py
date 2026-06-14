from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
import pandas as pd

df = pd.read_csv("./HousingPricePredicter/california_housing.csv")


X = df.iloc[:,:-1]
Y = df.iloc[:,-1]

xtrain, xtest, ytrain, ytest = train_test_split(X, Y, test_size=0.3, random_state=34)

scaler = MinMaxScaler()

xtrain = scaler.fit_transform(xtrain)
xtest = scaler.transform(xtest)


lin_reg = LinearRegression()

lin_reg.fit(xtrain, ytrain)

ypred = lin_reg.predict(xtest)

print("Mean Squared Error: ", mean_squared_error(ytest, ypred))
print("R² Score: ", r2_score(ytest, ypred))