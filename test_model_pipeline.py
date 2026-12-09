from unittest.mock import Mock
import pytest
from model_pipeline import evaluate_model, prepare_data, train_model, save_model, load_model, predict
import pandas as pd 
def test_evaluate_model_rejette_des_tailles_differentes():
    model = Mock()
    model.predict.return_value = [0, 1]

    x_test = [[0], [1]]
    y_test = [0]

    with pytest.raises(ValueError):
        evaluate_model(model, x_test, y_test)

def test_evaluate_model_calculates_accuracy():
    model = Mock()
    model.predict.return_value = [0, 1, 1, 0]

    x_test = [[0], [1], [2], [3]]
    y_test = [0, 1, 0, 0]

    assert evaluate_model(model, x_test, y_test) == 0.75
def test_prepare_data_decoupe_le_csv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    csv = tmp_path / "clients.csv"

    pd.DataFrame(
        {
            "RowNumber": range(1, 11),
            "CustomerId": range(1001, 1011),
            "Surname": ["Test"] * 10,
            "Geography": ["France"] * 10,
            "CreditScore": [600, 700] * 5,
            "Gender": ["Female", "Male"] * 5,
            "Age": [30, 45] * 5,
            "Tenure": [2, 5] * 5,
            "Balance": [1000, 2000] * 5,
            "NumOfProducts": [1, 2] * 5,
            "HasCrCard": [1, 0] * 5,
            "IsActiveMember": [0, 1] * 5,
            "EstimatedSalary": [25000, 35000] * 5,
            "Exited": [0, 1] * 5,
        }
    ).to_csv(csv, index=False)

    x_train, x_test, y_train, y_test = prepare_data(csv)

    assert len(x_train) == len(y_train) == 8
    assert len(x_test) == len(y_test) == 2
    assert x_train.shape[1] == x_test.shape[1] == 9


def test_prepare_data_signale_un_csv_introuvable(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_data(tmp_path / "introuvable.csv")

def test_train_model_apprend_les_deux_classes():
    x_train = [[0], [1], [2], [10], [11], [12]]
    y_train = [0, 0, 0, 1, 1, 1]

    model = train_model(x_train, y_train)

    assert list(model.classes_) == [0, 1]
    assert list(model.predict([[1], [11]])) == [0, 1]


def test_train_model_refuse_un_jeu_vide():
    with pytest.raises(ValueError):
        train_model([], [])

def test_save_model_cree_le_fichier(tmp_path):
    model = train_model([[0], [1], [10], [11]], [0, 0, 1, 1])
    destination = tmp_path / "model.joblib"

    save_model(model, destination)

    assert destination.is_file()
    assert destination.stat().st_size > 0


def test_save_model_signale_un_dossier_introuvable(tmp_path):
    model = train_model([[0], [1], [10], [11]], [0, 0, 1, 1])
    destination = tmp_path / "dossier_absent" / "model.joblib"

    with pytest.raises(FileNotFoundError):
        save_model(model, destination)

def test_load_model_conserve_les_predictions(tmp_path):
    model = train_model([[0], [1], [10], [11]], [0, 0, 1, 1])
    destination = tmp_path / "model.joblib"
    save_model(model, destination)

    modele_recharge = load_model(destination)
    x_test = [[1], [10]]

    assert list(modele_recharge.predict(x_test)) == list(model.predict(x_test))


def test_load_model_signale_un_fichier_introuvable(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "absent.joblib")

def test_predict_renvoie_les_classes_attendues(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = train_model([[0], [1], [2], [10], [11], [12]], [0, 0, 0, 1, 1, 1])
    save_model(model, "model.joblib")

    predictions = predict([[1], [11]])

    assert list(predictions) == [0, 1]


def test_predict_refuse_un_lot_vide(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = train_model([[0], [1], [10], [11]], [0, 0, 1, 1])
    save_model(model, "model.joblib")

    with pytest.raises(ValueError):
        predict([])
