import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import joblib

mydata = pd.read_csv("real_estate.csv")
print(mydata)

se_le = LabelEncoder()
mydata["Furnishing_enc"] = se_le.fit_transform(mydata["Furnishing"])

x = mydata[["Area_sqft", "Bedrooms", "Bathrooms", "City_Tier", "Furnishing_enc"]]
y = mydata["Price"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

model = Sequential()
model.add(Dense(5, activation="relu", input_shape=(5,)))  

model.add(Dense(50, activation="relu"))
model.add(Dense(50, activation="relu"))
model.add(Dense(1))

model.compile(optimizer="adam", loss="mse")
model.fit(x_train, y_train, epochs=100)

y_pred = model.predict(x_test)
r2 = r2_score(y_test, y_pred)
print("R2 Score:", r2)

joblib.dump(model, "real_model.pkl")
print("Model trained and saved as real_model.pkl")