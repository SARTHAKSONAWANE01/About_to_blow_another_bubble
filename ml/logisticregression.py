import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.title("Logistic Regression - Purchase Prediction")
st.header("Step 1 - Load and Display Data")
uploaded_file = st.file_uploader("Upload CSV file", type="csv")

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
else:
    data = pd.read_csv("resources/Social_Network_Ads.csv")
    st.info("Using default dataset: resources/Social_Network_Ads.csv")

st.dataframe(data)

# Step 2 - Visualization
st.header("Step 2 - Visualization")
fig, ax = plt.subplots()
ax.scatter(data["Age"], data["EstimatedSalary"], c=data["Purchased"])
ax.set_xlabel("Age")
ax.set_ylabel("Estimated Salary")
ax.set_title("Age vs Estimated Salary")
st.pyplot(fig)

# Step 3 - Feature selection, split, and scaling
st.header("Step 3 - Train Logistic Regression Model")
x = data[["Age", "EstimatedSalary"]]
y = data["Purchased"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=0)

sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

# Train the model
classifier = LogisticRegression()
classifier.fit(x_train, y_train)
st.success("Model Trained Successfully!")

# Evaluate the model
y_pred = classifier.predict(x_test)
acc = accuracy_score(y_test, y_pred)
st.write("Model Accuracy:", acc)

# Step 4 - Simple Actual vs Predicted plot
st.header("Step 4 - Actual vs Predicted")
fig2, ax2 = plt.subplots()
ax2.scatter(range(len(y_test)), y_test, color="blue", label="Actual")
ax2.scatter(range(len(y_pred)), y_pred, color="red", marker="x", label="Predicted")
ax2.set_xlabel("Test Sample")
ax2.set_ylabel("Purchased (0 or 1)")
ax2.set_title("Actual vs Predicted")
ax2.legend()
st.pyplot(fig2)

# Step 5 - Predict for new user
st.header("Step 5 - Predict Purchase")
age = st.number_input("Enter Age", min_value=18, max_value=100, value=30, step=1)
salary = st.number_input("Enter Estimated Salary", min_value=0, value=87000, step=1000)

if st.button("Predict"):
    prediction = classifier.predict(sc.transform([[age, salary]]))
    if prediction[0] == 1:
        st.success("Result: Purchased (1)")
    else:
        st.warning("Result: Not Purchased (0)")
