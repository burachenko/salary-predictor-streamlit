from __future__ import annotations
import streamlit as st
from joblib import load
import numpy as np
from numpy.typing import ArrayLike
import matplotlib.pyplot as plt

def load_and_predict(X: ArrayLike, filename: str = "linear_regression_model.joblib") -> ArrayLike:
    """
    Deserialize and load the regression model and use it to predict on user provided data.

    This function takes a file name 'filename' that has a default value.
    It uses Joblib 'load' to load the model using the provided file name.
    When the model is loaded, call its `predict` method on provied data.

    Args:
        X (array-like): User provided data used for prediction.
        filename (str): Name of the file that is used to store the model.

    Returns:
        np.ndarray: Predicted value.
    """

    model = load(filename)
    y = model.predict(X)

    return y

def create_streamlit_app():
    """
    Creates a Streamlit web application for making predictions with a simple regression model.

    This function sets up a Streamlit app with a user interface for inputting a single feature
    value and making predictions using a pre-trained regression model. The app includes:

    - A title displayed at the top of the app.
    - A slider for the user to select an input feature value within a specified range.
    - A "Predict value" button that, when clicked, triggers the prediction process.
    - Upon clicking the "Predict value" button, the function:
        - Calls `load_and_predict`, passing the selected feature as input, to load the regression model
          and make a prediction.
        - Displays the prediction result on the app.
        - Calls `visualize_difference`, passing the input feature and the prediction result,
          to visualize the difference between the predicted value and the actual value in the original dataset.

    Note: This function does not return any value. It directly manipulates the Streamlit app's UI by
    writing content and rendering UI elements.
    """

    # Streamlit app title
    st.title("💼 Salary Predictor")
    st.write(
        "Predict the expected **annual salary** from **years of experience** "
        "using a linear regression model."
    )

    # User input for new prediction using a slider
    input_feature = st.slider(
        "Years of experience",
        min_value=0.0,
        max_value=15.0,
        value=5.0,
        step=0.5,
    )

    # Button to make a prediction
    if st.button("Predict value"):
        # 1. Call load_and_predict function.
        # Convert the input_feature to a matrix before calling load_and_predict.
        prediction = load_and_predict([[input_feature]])

        # 2. Display the prediction.
        st.success(
            f"Predicted salary for {input_feature:.1f} years of experience: "
            f"**${prediction[0]:,.0f}**"
        )

        # 4. Call visualize_difference to display a plot visualizing the
        #    difference between actual and predicted value.
        visualize_difference(input_feature, prediction)

def visualize_difference(input_feature: float, prediction: ArrayLike):
    """
    Deserialize and load the initial datasets. Calculate the difference between actual data
    in the 'y' dataset and the predicted value for a given 'input_feature'.

    Visualize the difference by plotting the entire 'X' & 'y' as a Scatter plot. Then add
    a blue dot that represents the actual target value, and a red dot that represents the predicted target value for the given 'input_feature'.
    Add a dashed line connects these points, highlighting the difference between them, which is annotated on the plot.

    Args:
        input_feature (float): User provided data used for prediction.
        prediction (array-like): Predicted value.

    """
    # Load the X and y datasets
    X_filename = "X.joblib"
    y_filename = "y.joblib"

    X = load(X_filename)

    y = load(y_filename)

    actual_target = y[_index_of_closest(X, input_feature)]

    # Calculate difference
    difference = actual_target - prediction

    # Turn array-like values into plain scalars for plotting / annotation
    predicted_value = float(np.ravel(prediction)[0])
    difference_value = float(np.ravel(difference)[0])

    # Visualization
    fig = plt.figure(figsize=(6, 4))

    # Plot the entire dataset (X, y) as grey dots to visualize the data distribution.
    plt.scatter(X, y, color="lightgray", label="Dataset")

    # Plot the actual target value for a specific input feature as a blue dot.
    plt.scatter(input_feature, actual_target, color="blue", s=80, zorder=5, label="Actual salary")

    # Plot the predicted target value for the same input feature as a red dot.
    plt.scatter(input_feature, predicted_value, color="red", s=80, zorder=5, label="Predicted salary")

    # Display a legend on the plot to label the different scatter points.
    plt.legend()

    # Set the title of the plot, describing what is being visualized.
    plt.title("Actual vs Predicted salary")

    # Set the label for the x-axis.
    plt.xlabel("Years of experience")

    # Set the label for the y-axis.
    plt.ylabel("Salary ($)")

    # Enable a grid on the plot to improve readability.
    plt.grid(True)

    # Draw a dashed line between the actual and predicted target values to represent the difference.
    plt.plot([input_feature, input_feature], [actual_target, predicted_value], "k--")

    # Annotate the plot with the difference, positioned halfway between the two points.
    plt.annotate(
        f"Difference: ${difference_value:,.0f}",
        xy=(input_feature, (actual_target + predicted_value) / 2),
        xytext=(10, 0),
        textcoords="offset points",
        va="center",
    )

    st.pyplot(fig)

# This is a helper function. No need to edit it
def _index_of_closest(X: ArrayLike, k: float) -> int:
    """
    This function takes an array-like object `X` and a float `k`, and returns the index of the
    element in `X` that is closest to `k`. The function first converts `X` into a NumPy array
    (if it isn't one already) to ensure compatibility with NumPy operations. It then calculates
    the absolute difference between each element in `X` and `k`, identifies the minimum value
    among these differences, and returns the index of this minimum difference.

    Args:
        X (ArrayLike): An array-like object containing numerical data. It can be a list, tuple,
      or any object that can be converted to a NumPy array.
        k (float): The target value to which the closest element in `X` is sought.

    Returns:
        int: The index of the element in `X` that is closest to the value `k`.
    Returns:
        int: Index for the closest value to k in X.
    Finds the index of the element in `X` that is closest to the value `k`.

    """
    X = np.asarray(X)
    idx = (np.abs(X - k)).argmin()
    return idx


if __name__ == '__main__':
    create_streamlit_app()
