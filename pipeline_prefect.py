import shlex
import os
import argparse
import subprocess  # nosec B404
import shutil
import sys
from pathlib import Path

from prefect import flow, task

PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_FILES = (
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "app.py",
    "streamlit_app.py",
)


def run_module(module, *args):
    """Exécute un outil avec le Python de l'environnement actif."""
    # Les outils et leurs arguments sont définis dans ce fichier.
    subprocess.run(  # nosec B603
        [sys.executable, "-m", module, *args],
        cwd=PROJECT_DIR,
        check=True,
    )


@task
def install_dependencies():
    run_module("pip", "install", "-r", "requirements.txt")


@task
def format_code():
    run_module("black", *SOURCE_FILES)


@task
def check_quality():
    run_module("flake8", "--max-line-length=88", *SOURCE_FILES)


@task
def check_security():
    run_module("bandit", *SOURCE_FILES)


@task
def run_tests():
    run_module("pytest", "-q", "test_model_pipeline.py")


@task
def prepare():
    from model_pipeline import prepare_data

    return prepare_data()


@task
def train(x_train, y_train, n_estimators=100):
    from model_pipeline import train_with_mlflow

    return train_with_mlflow(x_train, y_train, n_estimators=n_estimators)


@task
def save(model):
    from model_pipeline import save_model

    save_model(model)


@task
def load():
    from model_pipeline import load_model

    return load_model()


@task
def evaluate(model, x_test, y_test, run_id=None):
    from model_pipeline import evaluate_model, evaluate_with_mlflow

    if run_id is None:
        return evaluate_model(model, x_test, y_test)

    return evaluate_with_mlflow(model, x_test, y_test, run_id)


@task
def predict_examples(model, x_test):
    predictions = model.predict(x_test[:5])
    print(f"Cinq premières prédictions : {predictions}")
    return predictions


@flow(name="code", log_prints=True)
def code_flow(sync_repository=True):
    if sync_repository:
        update_project()
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train", log_prints=True)
def train_flow(n_estimators=100):
    x_train, x_test, y_train, y_test = prepare()
    model, run_id = train(x_train, y_train, n_estimators=n_estimators)
    save(model)
    evaluate(model, x_test, y_test, run_id=run_id)


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    model = load()
    _, x_test, _, y_test = prepare()
    evaluate(model, x_test, y_test)


@task
def update_project():
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("Git est introuvable dans Ubuntu.")

    key = Path.home() / ".ssh" / "mlops_churn_prefect"
    ssh_command = (
        f"ssh -i {shlex.quote(str(key))} -o IdentitiesOnly=yes -o BatchMode=yes"
    )

    result = subprocess.run(  # nosec B603
        [git, "pull", "--ff-only", "prefect-read", "main"],
        cwd=PROJECT_DIR,
        env={**os.environ, "GIT_SSH_COMMAND": ssh_command, "GIT_TERMINAL_PROMPT": "0"},
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    print(result.stdout.strip())


@flow(name="all", log_prints=True)
def all_flow():
    update_project()
    code_flow(sync_repository=False)
    x_train, x_test, y_train, y_test = prepare()
    model, run_id = train(x_train, y_train)
    save(model)
    evaluate(model, x_test, y_test, run_id=run_id)
    predict_examples(model, x_test)


@task
def predict_batch():
    import joblib
    import pandas as pd

    from model_pipeline import predict

    source = PROJECT_DIR / "prediction_input.csv"
    if not source.is_file():
        source = PROJECT_DIR / "Churn_Modelling.csv"

    data = pd.read_csv(source)
    scaler = joblib.load(PROJECT_DIR / "scaler.joblib")
    features = data.loc[:, scaler.feature_names_in_].copy()

    gender = features["Gender"].astype(str).str.strip().str.lower()
    features["Gender"] = gender.map({"female": 0, "male": 1, "0": 0, "1": 1})
    if features.isna().any().any():
        raise ValueError(
            "Le fichier contient des données manquantes ou un Gender invalide."
        )

    predictions = predict(scaler.transform(features))
    result = pd.DataFrame({"Prediction": predictions})
    if "CustomerId" in data:
        result.insert(0, "CustomerId", data["CustomerId"])

    result.to_csv(PROJECT_DIR / "predictions.csv", index=False)
    print(f"{len(result)} prédictions écrites dans predictions.csv")


@flow(name="predict", log_prints=True)
def predict_flow():
    predict_batch()


@task
def start_api():
    run_module(
        "uvicorn",
        "app:app",
        "--reload",
        "--host",
        "127.0.0.1",
        "--port",
        "8001",
    )


@flow(name="api", log_prints=True)
def api_flow():
    start_api()


@task
def start_mlflow():
    executable = Path(sys.executable).with_name("mlflow")
    subprocess.run(  # nosec B603
        [
            str(executable),
            "server",
            "--backend-store-uri",
            "sqlite:///mlflow.db",
            "--artifacts-destination",
            "./mlartifacts",
            "--host",
            "127.0.0.1",
            "--port",
            "5000",
            "--workers",
            "1",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )


@flow(name="mlflow", log_prints=True)
def mlflow_flow():
    start_mlflow()


def main():
    flows = {
        "code": code_flow,
        "train": train_flow,
        "entrainement": train_flow,
        "evaluate": evaluate_flow,
        "install": install_flow,
        "clean": clean_flow,
        "predict": predict_flow,
        "api": api_flow,
        "mlflow": mlflow_flow,
        "all": all_flow,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", choices=flows, required=True)
    parser.add_argument("--n-estimators", type=int, default=100)
    args = parser.parse_args()
    if args.flow in ("train", "entrainement"):
        train_flow(n_estimators=args.n_estimators)
    else:
        flows[args.flow]()


@task
def clean_cache():
    for name in ("__pycache__", ".pytest_cache"):
        dossier = PROJECT_DIR / name
        if dossier.is_dir():
            shutil.rmtree(dossier)


@flow(name="install", log_prints=True)
def install_flow():
    install_dependencies()


@flow(name="clean", log_prints=True)
def clean_flow():
    clean_cache()


if __name__ == "__main__":
    main()
