import joblib
import mlflow
from pathlib import Path
from tempfile import TemporaryDirectory
from sklearn.metrics import confusion_matrix, f1_score
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def prepare_data(data_path="Churn_Modelling.csv"):
    """Prépare les données d'entraînement et de test."""
    data = pd.read_csv(data_path)
    data = data.drop(columns=["Surname", "Geography"]).dropna()

    encoder = LabelEncoder()
    data["Gender"] = encoder.fit_transform(data["Gender"])

    X = data.drop(columns=["Exited", "RowNumber", "CustomerId"])
    y = data["Exited"]
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    joblib.dump(scaler, "scaler.joblib")

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train, n_estimators=100):
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=1)
    model.fit(x_train, y_train)
    return model


def train_with_mlflow(x_train, y_train, n_estimators=100):
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("mlops-churn")

    with mlflow.start_run(run_name=f"rf-{n_estimators}-arbres") as run:
        model = train_model(x_train, y_train, n_estimators=n_estimators)
        mlflow.log_params(
            {
                "n_estimators": model.n_estimators,
                "random_state": model.random_state,
                "test_size": 0.2,
                "train_rows": len(x_train),
            }
        )
        mlflow.set_tags({"model_type": "RandomForestClassifier"})
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=x_train[:5],
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        return model, run.info.run_id


def evaluate_model(model, x_test, y_test):
    """Calcule la proportion de prédictions correctes."""
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy:.2%}")
    return accuracy


def evaluate_with_mlflow(model, x_test, y_test, run_id):
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    accuracy = evaluate_model(model, x_test, y_test)
    predictions = model.predict(x_test)
    f1 = f1_score(y_test, predictions, zero_division=0)

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    table = pd.DataFrame(
        matrix,
        index=["reel_0", "reel_1"],
        columns=["predit_0", "predit_1"],
    )

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({"accuracy": accuracy, "f1": f1})
        with TemporaryDirectory() as dossier:
            fichier = Path(dossier) / "matrice_confusion.csv"
            table.to_csv(fichier)
            mlflow.log_artifact(str(fichier))

    return accuracy


def save_model(model, model_path="model.joblib"):
    """Enregistre le modèle entraîné."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Recharge le modèle enregistré."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict(features, *, model=None, scaler=None):
    if model is None:
        model = load_model()

    if scaler is not None:
        data = features.loc[:, scaler.feature_names_in_].copy()
        gender = data["Gender"].astype(str).str.strip().str.lower()
        data["Gender"] = gender.map({"female": 0, "male": 1})
        if data.isna().any().any():
            raise ValueError("Données manquantes ou valeur de Gender invalide.")
        features = scaler.transform(data)

    return model.predict(features)
