import streamlit as st
import random
from RAG import interroger_RAG

# Titre
st.title("Questions sur le Code Civil")

# Initialisation de l'historique
if "history" not in st.session_state:
    st.session_state.history = []


def generate_response(requete):
    return interroger_RAG(requete)


# Conteneur pour l'historique
chat_container = st.container()

# Champ de saisie pour l'utilisateur
with st.form(key="requete", clear_on_submit=True):
    requete = st.text_input("Vous : ", key="entree")
    submit_button = st.form_submit_button(label="Envoyer")

if submit_button and requete:
    # Ajouter l'entrée de l'utilisateur à l'historique
    st.session_state.history.append(("Vous", requete))

    # Générer une réponse du RAG
    response = generate_response(requete)
    st.session_state.history.append(("Conseillère Code Civil", response))

# Afficher l'historique
with chat_container:
    for speaker, message in st.session_state.history:
        st.text(f"{speaker} : {message}")
