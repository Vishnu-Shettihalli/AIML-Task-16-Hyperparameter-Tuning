# AIML Task 16 - Hyperparameter Tuning using GridSearchCV

## 📌 Objective
The objective of this task was to perform hyperparameter tuning using GridSearchCV and evaluate how optimization improves model performance.

## 📊 Dataset Used
Breast Cancer Wisconsin Dataset (sklearn)

- 569 samples
- 30 numerical features
- Binary classification:
  - 0 → Malignant
  - 1 → Benign

## 🧠 Approach

1. Loaded dataset and applied StandardScaler (important for SVM).
2. Split data into training and testing sets.
3. Built a baseline SVM model using default hyperparameters.
4. Evaluated baseline using 5-fold cross-validation.
5. Designed a structured hyperparameter grid.
6. Applied GridSearchCV for tuning.
7. Extracted best parameters and evaluated tuned model.
8. Compared default vs tuned performance.

## ⚙️ Hyperparameters Tuned

- C (Regularization strength)
- gamma (Kernel coefficient)
- kernel (linear, rbf)

## 📈 Results

- Baseline SVM Accuracy: XX%
- Tuned SVM Accuracy: XX%
- Best Parameters: (See outputs/best_parameters.txt)

Performance comparison saved in:
outputs/performance_comparison.csv

## 🎯 Key Learning

- Hyperparameters significantly impact model performance.
- Cross-validation ensures reliable evaluation.
- GridSearchCV automates systematic hyperparameter optimization.
- Tuning must always be done on training data only.

## 🛠 Tools Used

- Python
- Scikit-learn
- Pandas
- Jupyter Notebook

---

Internship Task 16 Completed Successfully ✅
