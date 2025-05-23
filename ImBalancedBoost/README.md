# Balanced Binary Classification with CatBoost

This repository provides a pipeline for handling imbalanced binary classification problems using CatBoost. It includes custom objective functions, stratified train-test splits, feature scaling utilities, and K-Fold cross-validation with rich metric reporting.

---

## 📁 Project Structure

- `dataTransformations.py`: Utility functions for scaling data and splitting datasets.
- `imBalancedBinaryClassfication.py`: Custom loss function and training wrapper for CatBoost using class balancing.
- `dataPlot.py`: Evaluation and plotting functions, including ROC curves, confusion matrices, and loss visualization.
- `catFold.py`: Stratified K-Fold cross-validation procedure with detailed metrics for each fold.
- `main.py` *(or your script)*: The main runner script for training and validating the model pipeline.

---

## ⚙️ Requirements

To install the necessary dependencies, run:

```bash
pip install -r requirements.txt
````

**Main dependencies:**

* `pandas`
* `numpy`
* `scikit-learn`
* `matplotlib`
* `catboost`

---

## 🚀 How to Use

1. **Load and preprocess your dataset:**

   ```python
   path = "your_archive.csv"
   database = pd.read_csv(path).dropna().drop_duplicates()
   ```

2. **Segment data by age (example filter):**

   ```python
   segmentate_database = database[database["Idade"] <= 45].copy()
   ```

3. **Train with simple split:**

   ```python
   model = catboostBinaryClassification(X_train, y_train, X_valid, y_valid, categoricColumns, params)
   ```

4. **Evaluate:**

   ```python
   catInfo(model, X_valid, y_valid, labels)
   ```

5. **Perform K-Fold cross-validation:**

   ```python
   catFold(df=segmentate_database, target_column="Target", num_folds=8, cat_features=["Sexo"], params=params, labels=["0", "1"])
   ```

---

## 📊 Metrics Reported

For each fold and overall:

* Accuracy
* ROC AUC
* Precision-Recall AUC
* F1 Score (macro and class 1)
* Sensitivity (Recall of class 1)
* Specificity
* Confusion Matrix (normalized)

---

## 🧠 Custom Loss Function

A custom `BalancedLoglossObjective` is implemented to handle class imbalance more effectively by giving higher weight to positive (minority) samples.

---

## 📎 Notes

* Ensure categorical features are correctly passed to CatBoost using the `cat_features` argument.
* Adjust filtering logic and hyperparameters (`params`) as needed for your use case.
* The evaluation module requires predicted probabilities for metrics like AUC.

---

## 📄 License

This project is licensed under the MIT License.

---

## ✍️ Author

Developed with care and clarity by \[ming-ming]. Contributions are welcome!