import requests
import streamlit as st

API_URL = "http://127.0.0.1:8001"

st.set_page_config(page_title="Prédiction du churn")
st.title("Prédiction du départ d’un client")

try:
    verification = requests.get(f"{API_URL}/docs", timeout=2)
    if verification.status_code == 200:
        st.sidebar.success("FastAPI en ligne")
    else:
        st.sidebar.error(f"FastAPI a répondu avec HTTP {verification.status_code}")
except requests.exceptions.RequestException:
    st.sidebar.error("FastAPI hors ligne")


with st.form("client"):
    gauche, droite = st.columns(2)

    donnees = {
        "CreditScore": gauche.number_input("Score de crédit", 350, 850, 650),
        "Gender": gauche.selectbox("Genre", ["Female", "Male"]),
        "Age": gauche.number_input("Âge", 18, 100, 40),
        "Tenure": gauche.number_input("Ancienneté (années)", 0, 10, 5),
        "Balance": gauche.number_input("Solde", 0.0, 300000.0, 50000.0),
        "NumOfProducts": droite.number_input("Nombre de produits", 1, 4, 2),
        "HasCrCard": droite.selectbox(
            "Carte de crédit", [1, 0], format_func=lambda x: "Oui" if x else "Non"
        ),
        "IsActiveMember": droite.selectbox(
            "Client actif", [1, 0], format_func=lambda x: "Oui" if x else "Non"
        ),
        "EstimatedSalary": droite.number_input(
            "Salaire estimé", 0.0, 250000.0, 60000.0
        ),
    }

    envoyer = st.form_submit_button("Prédire")

if envoyer:
    try:
        with st.spinner("Prédiction en cours…"):
            response = requests.post(
                f"{API_URL}/predict",
                json=donnees,
                timeout=5,
            )

        if response.status_code == 422:
            st.error("L’API a refusé les données. Vérifie les champs du formulaire.")
        elif response.status_code >= 500:
            st.error("L’API a rencontré une erreur. Vérifie le terminal FastAPI.")
        else:
            response.raise_for_status()
            prediction = response.json()["prediction"]
            resultat = (
                "Départ probable" if prediction == 1 else "Client susceptible de rester"
            )
            st.success(f"Prédiction du modèle : {resultat} (classe {prediction}).")

    except requests.exceptions.ConnectionError:
        st.error("Impossible de joindre FastAPI sur le port 8001.")
    except requests.exceptions.Timeout:
        st.error("FastAPI a mis trop de temps à répondre.")
    except (requests.exceptions.RequestException, KeyError, ValueError):
        st.error("La réponse de l’API n’a pas pu être traitée.")
