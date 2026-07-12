# Loan Approval Predictor (My Second ML Project)

Hey there! This is my second project where I built a machine learning pipeline to predict if a bank will **approve** or **reject** a loan application. I compared 5 different classification models to find the best one.

---

## What this project does (Objectives)
1. **Predict Loan Status:** Guess if a loan will be approved (1) or rejected (0).
2. **Feature Engineering:** Combine columns (like different asset values) to create a single `total_assets` column and calculate ratios to help the models learn better.
3. **Compare Models:** Train and evaluate 5 different algorithms: Logistic Regression, Decision Tree, Random Forest, KNN, and SVM.
4. **Evaluate Performance:** Print accuracy, precision, recall, and F1-score, and draw confusion matrices and ROC curves.

---

## How the code works (Step-by-Step)

Here is a breakdown of what happens in the `project2.py` script:

1. **Load and Clean Data:**
   - Reads the data from `loan_approval_dataset.csv`.
   - Strips empty whitespace from the column names (so we don't get errors when accessing them).
   - Drops the `loan_id` column since it's just a random ID.

2. **Feature Engineering:**
   - Merges residential, commercial, luxury, and bank assets into a single column called `total_assets`.
   - Calculates two ratios: `loan_income_ratio` and `asset_loan_ratio` to show how safe the loan is.

3. **Categorical Encoding:**
   - Uses `LabelEncoder` to convert text categories (like `education`, `self_employed`, and `loan_status`) into 0s and 1s.

4. **Data Splitting & Scaling:**
   - Splits the data into 80% training and 20% testing sets.
   - Uses `StandardScaler` to make sure features with large numbers (like assets in millions) are scaled to similar ranges as small numbers (like dependents).

5. **Model Training & Comparison:**
   - Trains 5 models and compares their accuracy.
   - Draws a bar chart comparing model accuracies.

6. **Deep Evaluation of Logistic Regression:**
   - Trains a Logistic Regression model to draw a Confusion Matrix and an ROC Curve.
   - Displays feature importances to see which columns affect the decision the most.

7. **Save the Model:**
   - Saves the final model and the scaler as `.pkl` files using `joblib` so we can use them in the future.

---

## Cool things I discovered (My Insights)

* **Random Forest is the king:** The Random Forest model got the highest accuracy of **~98.8%**! Decision Tree was a close second at **~98.3%**.
* **CIBIL Score is everything:** By plotting the Logistic Regression coefficients, I found out that the student's `cibil_score` is by far the most important feature. If you have a bad credit score, you're almost guaranteed to get rejected.
* **The Scaling Trap:** Originally, the script had a bug where the training features were overwritten by scaled test features. This length mismatch crashed the code. Scaling must be done carefully: fit and scale training data first, then only scale (but don't fit) the test data!
