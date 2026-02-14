# Step 1: Import libraries
import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
data = load_breast_cancer()

X = data.data
y = data.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling (important for SVM)
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training shape:", X_train_scaled.shape)
print("Testing shape:", X_test_scaled.shape)

from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, classification_report

# Step 2: Baseline SVM model
baseline_model = SVC(random_state=42)

# Cross-validation on training set
cv_scores = cross_val_score(
    baseline_model,
    X_train_scaled,
    y_train,
    cv=5,
    scoring='accuracy'
)

print("Cross-validation accuracy scores:", cv_scores)
print("Mean CV accuracy:", cv_scores.mean())

# Train on full training data
baseline_model.fit(X_train_scaled, y_train)

# Test set performance
y_pred_baseline = baseline_model.predict(X_test_scaled)

test_accuracy_baseline = accuracy_score(y_test, y_pred_baseline)

print("Test Accuracy (Default SVM):", test_accuracy_baseline)

print("\nClassification Report (Default SVM):")
print(classification_report(y_test, y_pred_baseline))

# Step 3: Define hyperparameter grid

param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 0.01, 0.1, 1],
    'kernel': ['rbf', 'linear']
}

print("Parameter grid defined.")

from sklearn.model_selection import GridSearchCV

# Step 4: Apply GridSearchCV
grid_search = GridSearchCV(
    estimator=SVC(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,      # Use all CPU cores
    verbose=1
)

grid_search.fit(X_train_scaled, y_train)

print("GridSearch completed.")

print("Best Parameters Found:")
print(grid_search.best_params_)

print("Best Cross-Validation Accuracy:")
print(grid_search.best_score_)

# Step 5: Get the best model
best_model = grid_search.best_estimator_

# Predict on test data
y_pred_tuned = best_model.predict(X_test_scaled)

from sklearn.metrics import accuracy_score, classification_report

test_accuracy_tuned = accuracy_score(y_test, y_pred_tuned)

print("Test Accuracy (Tuned Model):", test_accuracy_tuned)

print("\nClassification Report (Tuned Model):")
print(classification_report(y_test, y_pred_tuned))

# Create comparison dataframe
comparison_df = pd.DataFrame({
    "Model": ["Default SVM", "Tuned SVM (GridSearch)"],
    "Test Accuracy": [test_accuracy_baseline, test_accuracy_tuned]
})

print("\nPerformance Comparison:")
print(comparison_df)

# Save comparison table
comparison_df.to_csv("../outputs/performance_comparison.csv", index=False)

# Save best parameters
with open("../outputs/best_parameters.txt", "w") as f:
    f.write("Best Parameters:\n")
    f.write(str(grid_search.best_params_))
    f.write("\n\nBest CV Accuracy:\n")
    f.write(str(grid_search.best_score_))

print("Outputs saved successfully.")

