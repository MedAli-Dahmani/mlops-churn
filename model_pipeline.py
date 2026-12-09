import joblib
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


def train_model(x_train, y_train):
    """Entraîne une forêt aléatoire et renvoie le modèle."""
    model = RandomForestClassifier(n_estimators=100, random_state=1)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Calcule la proportion de prédictions correctes."""
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy:.2%}")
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


def predict(features):
    """Prédit à partir de données déjà préparées."""
    return load_model().predict(features)
