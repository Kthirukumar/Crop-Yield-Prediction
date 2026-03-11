
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
import pickle

data = pd.read_csv("../data/crop_yield.csv")
X = data.drop("yield",axis=1)
y = data["yield"]

model = GradientBoostingRegressor()
model.fit(X,y)

pickle.dump(model, open("yield_model.pkl","wb"))
