import numpy as np
import pandas as pd

df = pd.read_csv("./HousingPricePredicter/california_housing.csv").to_numpy()

np.random.seed(np.random.randint(0, 4294967296))
np.random.shuffle(df)

X = df[:, :-1]
Y = df[:, -1]

train_size = int(0.9*df.shape[0])

XTR = X[:train_size]
YTR = Y[:train_size]

XTE = X[train_size:]
YTE = Y[train_size:]

xmin = XTR.min(axis=0)
xmax = XTR.max(axis=0)

XTR = (XTR-xmin)/(xmax-xmin)
YTR = (YTR/10).reshape(-1, 1)

W = np.random.rand(8, 1)
B = np.zeros((1,1))



def h(X, W, B):
    return np.dot(X, W)+B

def cost(H, Y):
    m = H.shape[0]
    return (1/m) * np.sum((H-Y)**2)

def weights_gradient(H, Y, X):
    m = H.shape[0]
    return (2/m) * np.dot(X.T, H-Y)

def bias_gradient(H, Y):
    m = H.shape[0]
    return (2/m) * np.sum(H-Y, axis=0)

lr = 0.06

epochs = 100000
for i in range(epochs):
    H = h(XTR, W, B)
    c = cost(H, YTR)
    wg = weights_gradient(H, YTR, XTR)
    bg = bias_gradient(H, YTR)

    W -= lr*wg
    B -= lr*bg

    if i % 10 == 0:
        print(i, c)

H = h(XTR, W, B)

ss_res = np.sum((YTR - H)**2)
ss_tot = np.sum((YTR - np.mean(YTR))**2)

r2 = 1 - ss_res / ss_tot

print(r2)