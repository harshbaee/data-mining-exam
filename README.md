# 📊 Data Mining Exam — Harsh Prajapati

A data mining exam covering three core machine learning topics: Bayesian classification, Random Forests in R, and Neural Networks in Python.

---

<h2>Screenshots</h2>

<p align="center">
  <img src="Screenshots/S1.png" width="800"><br>
  <em>Random Forest model without tuning</em>
</p>

<p align="center">
  <img src="Screenshots/S2.png" width="800"><br>
  <em>Random Forest after hyperparameter tuning</em>
</p>

<p align="center">
  <img src="Screenshots/S3.png" width="800"><br>
  <em>Neural Network prediction results</em>
</p>

## Structure

```
data-mining-exam/
├── README.md
├── Answers.docx        ← Full exam answers (Bayesian + RF + NN)
├── random_forest.R            ← Random Forest model (default + tuned)
└── neural_network.py          ← Neural Network model
```

---

## Topics Covered

### 1. 🧮 Bayesian Classifier *(Theory — in .docx)*

Manual computation of a Naïve Bayes classifier on a 14-instance dataset:
- Prior probabilities: `P(Yes) = P(No) = 0.5`
- Conditional probabilities per attribute per class
- Prediction for instance: `Female, Old, Single, High` → **Buy = Yes**
- Zero-probability issue handled (Income=High never appears in Buy=No)

### 2. 🌲 Random Forest *(R)*

Two models trained and compared:
- **Default parameters** — baseline accuracy
- **Tuned parameters** — optimized hyperparameters for improved accuracy

### 3. 🧠 Neural Networks *(Python)*

Neural network classifier implementation with training and evaluation.

---

## How to Run

### Random Forest (R)
```r
# Install required packages if needed
install.packages("randomForest")

# Run the script
source("random_forest.R")
```

### Neural Network (Python)
```bash
# Install dependencies
pip install -r requirements.txt  # or: pip install numpy scikit-learn

# Run
python neural_network.py
```

---

*Data Mining Exam — Master — 2025*
