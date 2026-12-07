from pathlib import Path
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "resources" / "Polynomial_Salary_Data.csv"

st.title("Polynomial Regression-Salary Prediction")
st.header("Load and display data")
uploaded_file = st.file_uploader("Upload CSV file", type="csv")

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
else:
    data = pd.read_csv(DEFAULT_DATA_PATH)
    st.info("Using default dataset: resources/Polynomial_Salary_Data.csv")

st.dataframe(data)

#visualization of data
st.header("Step 2- Visualization")
fig, ax = plt.subplots()
ax.scatter(data["YearsExperience"], data["Salary"], color='blue')
ax.set_xlabel("Years of Experience")
ax.set_ylabel("Salary")
ax.set_title("Scatter Plot")
st.pyplot(fig)

#step 3
st.header("Step 3: Train Polynomial Regression Model")
x = data[["YearsExperience"]]
y = data["Salary"]
degree = st.slider("Select Polynomial Degree", min_value=1, max_value=10, value=3)

#Step 4
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
poly = PolynomialFeatures(degree=degree)
x_train_poly = poly.fit_transform(x_train)
x_test_poly = poly.transform(x_test)

#step 5 train the model
regressor = LinearRegression()
regressor.fit(x_train_poly, y_train)
st.success("Model Trained Successfully!")

#step 6
st.header("Visualization")
fig2, ax2 = plt.subplots()
ax2.scatter(x, y, color='blue', label='Actual Data')
x_sorted = x.sort_values(by="YearsExperience")
ax2.plot(x_sorted, regressor.predict(poly.transform(x_sorted)), color='red', label='Polynomial Curve')
ax2.set_xlabel("Years of Experience")
ax2.set_ylabel("Salary")
ax2.set_title(f"Polynomial Regression Result (Degree {degree})")
ax2.legend()
st.pyplot(fig2)

#step 7
st.header("Step 7- Predict Salary")
experience = st.number_input("Enter Years of Experience", min_value=0.0, step=0.1)
if st.button("Predict Salary"):
    prediction = regressor.predict(poly.transform([[experience]]))
    st.success(f"Predicted salary=: {prediction[0]:,.2f}")

