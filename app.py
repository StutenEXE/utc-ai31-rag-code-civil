import streamlit as st
from RAG import interroger_RAG

# Initialisation de l'historique
if "history" not in st.session_state:
    st.session_state.history = []

# Titre
st.title("Questions sur le Code Civil")

# Bouton pour nettoyer l'historique
if st.button("Nettoyer l'historique", key="clear_button"):
    st.session_state.history = []


def generate_response(requete):
    return interroger_RAG(requete)


# Conteneur pour l'historique
chat_container = st.container()


with st.form(key="requete", clear_on_submit=True):
    requete = st.text_input("Requête sur le Code Civil : ", key="entree")
    submit_button = st.form_submit_button(label="Envoyer")

if submit_button and requete:
    # Ajouter l'entrée de l'utilisateur à l'historique
    st.session_state.history.append(("Vous", requete))

    # Générer une réponse du RAG
    response = generate_response(requete)
    st.session_state.history.append(("Conseiller Code Civil", response))


# CSS custom pour que les messages soient alignés à droite ou à gauche selon l'auteur
st.markdown(
    """
    <style>
    .message-container {
        display: flex;
        margin-bottom: 10px;
    }
    .message-odd {
        justify-content: flex-end;
        text-align: right;
    }
    .message-even {
        justify-content: flex-start;
        text-align: left;
    }
    .message {
        text-align: left;
        max-width: 70%;
        padding: 10px;
        border-radius: 10px;
        border: 1px solid #606060;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Display the chat history with styling
with chat_container:
    for i, (speaker, message) in enumerate(st.session_state.history):
        alignment_class = "message-odd" if i % 2 == 0 else "message-even"
        st.markdown(
            f"""
            <div class="message-container {alignment_class}">
                <div class="message">
                    <h5>{speaker}</h5>
                    <p>{message}</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
