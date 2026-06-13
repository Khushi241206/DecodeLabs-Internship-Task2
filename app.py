import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("dataset.csv")

X = data[['Age', 'Salary']]
y = data['Purchased']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

st.title("AI Classification Model")

st.write("Dataset Preview")
st.dataframe(data)

st.write(f"Model Accuracy: {accuracy*100:.2f}%")

st.subheader("Predict Purchase")

age = st.number_input("Age", 18, 100)
salary = st.number_input("Salary", 10000, 100000)

if st.button("Predict"):
    result = model.predict([[age, salary]])

    if result[0] == 1:
        st.success("Customer likely to Purchase")
    else:
        st.error("Customer unlikely to Purchase")