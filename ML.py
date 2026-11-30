from ucimlrepo import fetch_ucirepo
import mlflow
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from datetime import datetime
import matplotlib.pyplot as plt

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Wine_Quality_Comparison")

wine_quality = fetch_ucirepo(id=186)

x = wine_quality.data.features
y = wine_quality.data.targets.values.ravel()

train_x, test_x, train_y, test_y = train_test_split(x, y, test_size=0.2, random_state=42)

models = {
    "Logistic_Regression": LogisticRegression(max_iter=100),
    "Random_Forest": RandomForestClassifier(n_estimators=1000, random_state=42),
}

for model_name, model in models.items():
    with mlflow.start_run(run_name=model_name + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")):
        # 1. Log hyperparameters
        mlflow.log_params(model.get_params())

        # 2. Train model
        model.fit(train_x, train_y)

        # 3. Evaluate and log metrics
        preds = model.predict(test_x)
        acc = accuracy_score(test_y, preds)
        mlflow.log_metric("accuracy", acc)

        # 4. Save the trained model artifact
        # RandomForest needs Tree trusted for skops serialization
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

importances = models["Random_Forest"].feature_importances_
feature_names = x.columns

plt.figure(figsize=(10, 5))
plt.bar(feature_names, importances)
plt.xlabel("Feature")
plt.ylabel("Feature Importance")
plt.title("Feature Importances for Random Forest")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()