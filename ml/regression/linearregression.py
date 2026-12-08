import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
st.title("Simple Linear Regression-Salary Prediction")
st.header("Load and display data")
uploaded_file=st.file_uploader("Upload CSV file", type="csv")

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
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
    st.header("Step 3: Train Linear Regression Model")
    x = data[["YearsExperience"]]
    y = data["Salary"]

    #Step 4
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    #step 5 train the model
    regressor = LinearRegression()
    regressor.fit(x_train, y_train)
    st.success("Model Trained Successfully!")

    #step 6
    st.header("Visualization")
    fig2, ax2= plt.subplots()
    ax2.scatter(x,y, color='blue', label='Actual Data')
    ax2.plot(x, regressor.predict(x), color='red', label='Regression line')
    ax2.set_xlabel("Years of Experience")
    ax2.set_ylabel("Salary")
    ax2.set_title("Linear Regression Result")
    ax2.legend()
    st.pyplot(fig2)

    #step 7 
    st.header("Step 7- Predict Salary")
    experience= st.number_input("Enter Years of Experience", min_value=0.0, step=0.1)
    if st.button("Predict Salary"):
        prediction= regressor.predict([[experience]])
        st.success(f"Predicted salary=: {prediction [0]:,.2f}")