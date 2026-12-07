# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 10:16:07 2026

@author: sarmi
"""

import pandas as pd

# Load the student dataset
df = pd.read_csv("student-mat.csv", sep=";")

# Display first five records
print(df.head())

# Display dataset information
print(df.info())

# Display dataset size
print("Dataset Shape:", df.shape)

# STUDENT PERFORMANCE PREDICTION
# STAGE 2 - DATA PREPROCESSING

import pandas as pd
import numpy as np

# 1. Load dataset
df = pd.read_csv("student-mat.csv", sep=";")

print("DATASET LOADED SUCCESSFULLY")
print("Dataset Shape:", df.shape)

# 2. Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# 3. Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# 4. Remove duplicate records
df = df.drop_duplicates()

# 5. Separate input and target
X = df.drop(columns=["G1", "G2", "G3"])
y = df["G3"]

print("\nINPUT FEATURES")
print(X.head())

print("\nTARGET VALUES")
print(y.head())

# 6. Convert categorical data into numbers
X = pd.get_dummies(X, drop_first=True, dtype=int)

print("\nPROCESSED DATA")
print(X.head())

print("\nFINAL DATASET SHAPE")
print(X.shape)

print("\nDATA PREPROCESSING COMPLETED!")

# ==========================================
# STAGE 3 - MODEL TRAINING AND TESTING
# ==========================================

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np
import pandas as pd

# STEP 1: Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\n========== DATA SPLITTING ==========")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# STEP 2: Create three ML models

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

# STEP 3: Train and test models

results = []

for name, model in models.items():

    print("\nTraining:", name)

    # Train the model
    model.fit(X_train, y_train)

    # Predict student grades
    predictions = model.predict(X_test)

    # Calculate evaluation metrics
    mae = mean_absolute_error(
        y_test, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    # Store results
    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 2))


# STEP 4: Compare model performance

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")

print(results_df.to_string(index=False))

# STEP 5: Save comparison results

results_df.to_csv(
    "Model_Comparison.csv",
    index=False
)

print("\nModel comparison saved successfully!")

print("\nSTAGE 3 COMPLETED!")

# ==========================================
# STAGE 4 - MODEL PERFORMANCE VISUALIZATION
# ==========================================

import matplotlib.pyplot as plt
import numpy as np

# STEP 1: Select the best performing model

best_index = results_df["R2 Score"].idxmax()

best_model_name = results_df.loc[
    best_index, "Model"
]

best_model = models[best_model_name]

print("\nBEST MODEL:", best_model_name)

# STEP 2: Predict using the best model

best_predictions = best_model.predict(X_test)

# GRAPH 1: Actual vs Predicted Grades

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.7
)

# Reference line for perfect predictions
minimum = min(y_test.min(), best_predictions.min())
maximum = max(y_test.max(), best_predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual Grades")
plt.ylabel("Predicted Grades")

plt.title("Actual vs Predicted Student Grades")

plt.grid(True)
plt.tight_layout()

plt.savefig("Actual_vs_Predicted.png")

plt.show()


# GRAPH 2: R2 Score Comparison

plt.figure(figsize=(8, 5))

plt.bar(
    results_df["Model"],
    results_df["R2 Score"]
)

plt.xlabel("Machine Learning Models")
plt.ylabel("R2 Score")

plt.title("Model Performance Comparison")

plt.xticks(rotation=15)
plt.grid(axis="y")
plt.tight_layout()

plt.savefig("Model_R2_Comparison.png")

plt.show()


# GRAPH 3: MAE Comparison

plt.figure(figsize=(8, 5))

plt.bar(
    results_df["Model"],
    results_df["MAE"]
)

plt.xlabel("Machine Learning Models")
plt.ylabel("Mean Absolute Error")

plt.title("Prediction Error Comparison")

plt.xticks(rotation=15)
plt.grid(axis="y")
plt.tight_layout()

plt.savefig("Model_MAE_Comparison.png")

plt.show()


# FINAL MESSAGE

print("\n================================")
print("STAGE 4 COMPLETED SUCCESSFULLY")
print("================================")

print("Best Model:", best_model_name)

print("\nThree graphs saved successfully!")

print("1. Actual_vs_Predicted.png")
print("2. Model_R2_Comparison.png")
print("3. Model_MAE_Comparison.png")

# ==========================================
# STAGE 5 - FINAL PREDICTION AND SUBMISSION
# ==========================================

import pandas as pd
import joblib

# STEP 1: Select the best model

best_index = results_df["R2 Score"].idxmax()

best_model_name = results_df.loc[
    best_index, "Model"
]

best_model = models[best_model_name]

print("\n========== FINAL PREDICTION SYSTEM ==========")

print("Selected Best Model:", best_model_name)


# STEP 2: Predict student grades

final_predictions = best_model.predict(X_test)

# STEP 3: Create prediction results table

prediction_results = pd.DataFrame({
    "Actual Grade": y_test.values,
    "Predicted Grade": final_predictions.round(2)
})

prediction_results["Prediction Error"] = (
    prediction_results["Actual Grade"] -
    prediction_results["Predicted Grade"]
).round(2)

print("\nSTUDENT PREDICTION RESULTS")

print(prediction_results.head(10).to_string(index=False))


# STEP 4: Save prediction results

prediction_results.to_csv(
    "Student_Prediction_Results.csv",
    index=False
)

print("\nPrediction results saved successfully!")


# STEP 5: Demonstrate one student prediction

sample_student = X_test.iloc[[0]]

sample_prediction = best_model.predict(
    sample_student
)

actual_grade = y_test.iloc[0]

print("\n========== SAMPLE STUDENT PREDICTION ==========")

print("Predicted Final Grade:",
      round(sample_prediction[0], 2))

print("Actual Final Grade:", actual_grade)


# STEP 6: Save the trained best model

joblib.dump(
    {
        "model": best_model,
        "feature_columns": list(X.columns)
    },
    "Best_Student_Performance_Model.joblib"
)

print("\nTrained model saved successfully!")


# STEP 7: Generate project report

best_metrics = results_df.loc[best_index]

report = f"""
STUDENT PERFORMANCE PREDICTION SYSTEM
INTERNSHIP TASK 2 - FINAL PROJECT REPORT

1. PROJECT OBJECTIVE

To predict student final grades using
supervised machine learning algorithms.

2. DATASET INFORMATION

Dataset: Student Mathematics Performance
Total Records: {len(df)}
Total Features Used: {X.shape[1]}
Prediction Target: G3 (Final Grade)

3. DATA PREPROCESSING

- Checked missing values
- Checked duplicate records
- Separated input and target variables
- Converted categorical data into numerical values

4. MACHINE LEARNING ALGORITHMS

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

5. MODEL TRAINING AND TESTING

Training Records: {len(X_train)}
Testing Records: {len(X_test)}

6. MODEL COMPARISON

{results_df.to_string(index=False)}

7. BEST PERFORMING MODEL

{best_model_name}

MAE: {best_metrics['MAE']:.2f}
RMSE: {best_metrics['RMSE']:.2f}
R2 Score: {best_metrics['R2 Score']:.2f}

8. SAMPLE PREDICTION

Actual Grade: {actual_grade}
Predicted Grade: {sample_prediction[0]:.2f}

9. CONCLUSION

The project demonstrates student grade
prediction using three supervised machine
learning algorithms.

The models were trained, tested and evaluated
using regression performance metrics.

The best-performing model was selected
based on the R2 score.

The project also includes data visualization,
model comparison and prediction results.

END OF REPORT
"""

with open("Task_2_Project_Report.txt", "w") as file:
    file.write(report)

print("\nProject report generated successfully!")


# STEP 8: Final message

print("\n====================================")
print("INTERNSHIP TASK 2 COMPLETED!")
print("====================================")

print("All project files have been saved.")