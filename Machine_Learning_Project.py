import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, roc_auc_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# here feature names are distributed over columns
columns = [
    "class", "cap-shape", "cap-surface", "cap-color", "bruises", "odor",
    "gill-attachment", "gill-spacing", "gill-size", "gill-color",
    "stalk-shape", "stalk-root", "stalk-surface-above-ring",
    "stalk-surface-below-ring", "stalk-color-above-ring",
    "stalk-color-below-ring", "veil-type", "veil-color",
    "ring-number", "ring-type", "spore-print-color",
    "population", "habitat"
]


# reading the data using pandas library men el CSV w accessed using df
df = pd.read_csv("agaricus-lepiota.data", names=columns)

df.replace("?", np.nan, inplace=True)  # replaced ? with NaN
print(df.isnull().sum())  # count number of missing values
# Drop the "stalk-root" column due to a high number of missing values
df.drop("stalk-root", axis=1, inplace=True)
# Drop the "veil-type" column as it has only 1 unique value
df.drop("veil-type", axis=1, inplace=True)

le = LabelEncoder()
# encoding the class column (0=edible , 1=poisnous)
df['class'] = le.fit_transform(df['class'])
print(df['class'].value_counts())
print("Classes:", le.classes_)

# drop class column 3shan ne3ml one hot encoding for the rest
X = df.drop(columns=['class'])
y = df['class']

# One-hot encode all categorical feature columns
# each feature is converted to many columns, number of columns equal number of different values lel feature
X = pd.get_dummies(X)

print("Feature matrix shape:", X.shape)
print(X.head())

print(df.head())
print(df.info())
# --------------------------------------PLOTTING--------------------------------------
sns.countplot(x='class', data=df)
plt.title("Class Distribution (0 = Edible, 1 = Poisonous)")
plt.show()

plt.figure(figsize=(10, 6))
plt.title("Odor vs Class")
sns.countplot(x='odor', hue='class', data=df)
plt.show()

plt.figure(figsize=(10, 6))
plt.title("Gill Size vs Class")
sns.countplot(x='gill-size', hue='class', data=df)
plt.show()

plt.figure(figsize=(14, 10))
corr = X.corr()
sns.heatmap(corr, cmap='coolwarm', center=0, linewidths=0.1,
            xticklabels=False, yticklabels=False)
plt.title('Feature Correlation Heatmap')
# adjust the spacing bet. elements to avoid overlapping
plt.tight_layout()
plt.show()
# -------------------------------Train/Validation/Test----------------------
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
    # splitting the data, 15% for test data
)

# separate validation from remaining
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp
)

print("Train size:     ", X_train.shape)
print("Validation size:", X_val.shape)
print("Test size:      ", X_test.shape)

# -------------------------Data Scaling-------------------------
scaler = StandardScaler()

# Standard scaling so that mean=0 and standard deviation=1
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# -------------------------Decision Tree Classifier-------------------------
dt_model = DecisionTreeClassifier(random_state=42, max_depth=7)
dt_model.fit(X_train, y_train)

dt_val_preds = dt_model.predict(X_val)
print("=== Decision Tree ===")
print("Validation Accuracy:", accuracy_score(y_val, dt_val_preds))
print(classification_report(y_val, dt_val_preds,
      target_names=['Edible', 'Poisonous']))

# for plotting the decision tree
plt.figure(figsize=(20, 8))
plot_tree(dt_model, max_depth=7, filled=True,
          feature_names=X.columns, class_names=['Edible', 'Poisonous'], fontsize=8)
plt.title('Decision Tree')
plt.tight_layout()
plt.show()
# -----------------------------Shallow Neural Networks------------------------------------------
# Train
nn_model = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation='relu',
    max_iter=500,
    random_state=42
)
nn_model.fit(X_train, y_train)

# Validate
nn_val_preds = nn_model.predict(X_val)
print("=== Shallow Neural Network ===")
print("Validation Accuracy:", accuracy_score(y_val, nn_val_preds))
print(classification_report(y_val, nn_val_preds,
      target_names=['Edible', 'Poisonous']))
# --------------------------------Naive Bayes------------------------------------------------
nb_model = BernoulliNB()
nb_model.fit(X_train, y_train)  # training the data

nb_val_preds = nb_model.predict(X_val)
print("=== Naive Bayes ===")
print("Validation Accuracy:", accuracy_score(y_val, nb_val_preds))
print(classification_report(y_val, nb_val_preds,
      target_names=['Edible', 'Poisonous']))

# -----------------------------Logistic Regression------------------------------------------
# Train
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)

# Validate
lr_val_preds = lr_model.predict(X_val)
print("=== Logistic Regression ===")
print("Validation Accuracy:", accuracy_score(y_val, lr_val_preds))
print(classification_report(y_val, lr_val_preds,
      target_names=['Edible', 'Poisonous']))

# -----------------------------K-Nearest Neighbors------------------------------------------
# Train
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)

# Validate
knn_val_preds = knn_model.predict(X_val)
print("=== KNN ===")
print("Validation Accuracy:", accuracy_score(y_val, knn_val_preds))
print(classification_report(y_val, knn_val_preds,
      target_names=['Edible', 'Poisonous']))

# -----------------------------Cross Validation---------------------------------------
models = {
    'Decision Tree': dt_model,
    'Naive Bayes': nb_model,
    'Neural Network': nn_model,
    'Logistic Regression': lr_model,
    'K-Nearest Neighbors': knn_model,
}

print("=== k-Fold Cross Validation ===\n")
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"{name}:")
    print(f"  Scores: {scores.round(4)}")
    print(f"  Mean: {scores.mean():.4f} | Std: {scores.std():.4f}\n")
# ------------------------------Final Evaluation----------------------------------------
print("=== FINAL TEST SET EVALUATION ===\n")

for name, model in models.items():
    test_preds = model.predict(X_test)
    acc = accuracy_score(y_test, test_preds)
    print(f"{name}: Test Accuracy = {acc:.4f}")
# ------------------------------Confusion Matrices--------------------------------------
fig, axes = plt.subplots(1, 5, figsize=(20, 4))

for ax, (name, model) in zip(axes, models.items()):
    test_preds = model.predict(X_test)
    cm = confusion_matrix(y_test, test_preds)
    sns.heatmap(cm, annot=True, fmt='d', ax=ax,
                cmap='Blues', cbar=False,
                xticklabels=['Edible', 'Poisonous'],
                yticklabels=['Edible', 'Poisonous'])
    ax.set_title(name, fontsize=10)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')

plt.tight_layout()
plt.show()
# -------------------------ROC & AUC-------------------------------------------------
plt.figure(figsize=(8, 6))

for name, model in models.items():
    # Get probability scores instead of hard predictions
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.4f})')

# Diagonal baseline (random classifier)
plt.plot([0, 1], [0, 1], 'k--', label='Random classifier')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve — All Models')
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()
# -------------------------- Model comaprison-------------------------
comparison_data = []

for name, model in models.items():
    test_preds = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    comparison_data.append({
        'Model': name,
        'Accuracy': round(accuracy_score(y_test, test_preds), 4),
        'F1 Score': round(f1_score(y_test, test_preds), 4),
        'AUC': round(roc_auc_score(y_test, y_prob), 4),
        'Poisonous Recall': round(classification_report(
            y_test, test_preds, output_dict=True)['1']['recall'], 4)
    })

comparison_df = pd.DataFrame(comparison_data).set_index('Model')
print("=== Final Model Comparison Table ===")
print(comparison_df)
# ------------------------------------------------------
