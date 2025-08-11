import joblib
import numpy as np

model = joblib.load("real_model.pkl")

ar = float(input("Enter the Area_sqft: "))
bd = float(input("Enter the Bedrooms : "))
ba = float(input("Enter the Bathrooms : "))     
ct = float(input("Enter the City_Tier : "))
fu = float(input("Enter the Furnishing : "))



res = model.predict(np.array([[ar, bd, ba, ct,fu]]))
print("Price is: ",res)