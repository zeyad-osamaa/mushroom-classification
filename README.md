# Mushroom Classification

Predicts whether a mushroom is edible or poisonous from 22 physical features, comparing five classifiers with scikit-learn.

Developed as Team 13's project for Machine Learning (CSE374), Ain Shams University, Spring 2026.

## Team

- Zeyad Osama Mohamed Anwar
- Omar Ahmed Hassan
- Omar Khaled Abdelaty
- Omar Ashraf Abdelhamid

## Dataset

[UCI Mushroom dataset](https://archive.ics.uci.edu/dataset/73/mushroom): 8,124 samples of gilled mushrooms, labeled edible or poisonous. All features are categorical (odor, gill size, spore print color and so on). The original files are included as `agaricus-lepiota.data` and `agaricus-lepiota.names`.

## Method

1. Replace `?` with missing values. Drop `stalk-root` (many missing values) and `veil-type` (only one value).
2. One-hot encode all features.
3. Split into 70% train, 15% validation and 15% test, stratified by class.
4. Train five models and compare them on the validation set:
   - Decision tree (max depth 7)
   - Shallow neural network (MLP, hidden layers 64 and 32)
   - Bernoulli Naive Bayes
   - Logistic regression
   - K-nearest neighbors (k = 5)
5. Check stability with 5-fold cross-validation on the training set, then evaluate once on the test set.

## Results (test set)

| Model | Accuracy | F1 | AUC | Poisonous recall |
|---|---|---|---|---|
| Decision tree | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Neural network | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Logistic regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| KNN | 0.9992 | 0.9991 | 1.0000 | 0.9983 |
| Naive Bayes | 0.9459 | 0.9413 | 0.9967 | 0.8997 |

Poisonous recall is the metric that matters most here: a poisonous mushroom labeled edible is the dangerous mistake. Naive Bayes misses about 10% of poisonous samples, likely because it assumes the features are independent, which they are not. The near-perfect scores of the other models are expected on this dataset, since a few features such as odor almost decide the class on their own.

![Confusion matrices for decision tree and Naive Bayes](images/confusion_matrices.png)

![ROC curves](images/roc_curve.png)

## Run it

```bash
git clone https://github.com/zeyad-osamaa/mushroom-classification.git
cd mushroom-classification
pip install pandas numpy scikit-learn matplotlib seaborn
python Machine_Learning_Project.py
```

Or open `Machine_Learning_Project.ipynb` in Jupyter to see each step with its plots.

## Files

- `Machine_Learning_Project.ipynb`: full analysis with plots and outputs
- `Machine_Learning_Project.py`: the same pipeline as a script
- `agaricus-lepiota.data`, `agaricus-lepiota.names`: UCI dataset and its description
- `images/`: confusion matrices and ROC curves
