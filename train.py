import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

keep = IsolationForest(contamination=0.05, random_state=42).fit_predict(X_train) == 1
print("Outliers removed:", (~keep).sum())
X_train, y_train = X_train[keep], y_train[keep]

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": SVC(),
    "Random Forest": RandomForestClassifier(random_state=42),
}
scores = {n: cross_val_score(m, X_train, y_train, cv=5).mean()
          for n, m in models.items()}
for n, s in scores.items():
    print(n, round(s, 3))

best = max(scores, key=scores.get)
model = models[best].fit(X_train, y_train)
print("Best:", best, "| Test accuracy:", round(model.score(X_test, y_test), 3))
joblib.dump(model, "model.pkl")