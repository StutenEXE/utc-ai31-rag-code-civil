# Projet AI31

Groupe :

- Alexandre Bidaux
- Julie Chartier
- Clément Martins
- Estelle Tourasse

## Un RAG conseiller juridique
Le projet consiste à créer un RAG. Nous choisissons de créer un RAG capable de répondre à des questions en citant ses sources sur des sujets juridiques.

### Choix de la base documentaire

 Nous souhaitions récupérer le contenu du code civil grâce à une API de LegiFrance mais nous n'arrivons pas à procéder de cette façon. Une alternative est de télécharger un pdf du code civil sur le site de [LegiFrance](https://www.legifrance.gouv.fr/liste/code?etatTexte=VIGUEUR&etatTexte=VIGUEUR_DIFF&page=1#code) et d'en extraire le texte.

#### Structure du Code Civil

Afin de pouvoir extraire les données du code civil de façon structurée, nous étudions sa structure :

```
Code Civil/
    └── Livres/
        └── Chapitres/
            └── (Sections/)
                └── Articles
```

Le PDF généré par LegiFrance contient uniquement des informations essentielles du Code Civil ainsi qu'un pied de page : "Code civil - Dernière modification le 14 mai 2025 - Document généré le 28 mai 2025".
Ainsi, nous pouvons extraire les titres (noms du Code, des livres, des chapitres, des sections et des articles) et les textes (le contenu des articles). Il serait intéressant de garder la hiérarchie dans l'identification d'un article. Par exemple, pour un article donné, être en capacité de retourner le livre, le chapitre, la section dont il dépend.

### Extraction du PDF

Pour extraire le texte du PDF, nous utilisons la librairie Python `pypdf` pour stocker le contenu du Code Civil dans un fichier texte. Ce traitement est effectué dans le fichier `extraire_texte_pdf_en_txt.py`.

### Structure XML

La transformation du contenu txt en format XML est effectuée dans le fichier `enregistrer_corpus.py`. Il suit la structure suivante.

```
<code_civil>
    <article>
        <numero></numero> // obligatoire
        <titre></titre> // optionnel
        <livre></livre> // optionnel
        <chapitre></chapitre> // optionnel
        <section></section> // optionnel
        <contenu></contenu> // obligatoire
    </article>
</code_civil>
```
## Exécuter le projet 

### Prérequis

Pour faire fonctionner le projet, vous aurez besoin d'installer des bibliothèques Python grâce aux commandes suivantes :

```
python -m pip install langchain-core langchain langchain-google-genai -U langchain-community chromadb
python -m pip install bs4 pypdf streamlit torch sacrebleu rouge_score bert_score transformers nltk
```

### Organisation des secrets

Afin de protéger les secrets de l'application, nous ne partageons pas le fichier `.env` les stockant.
Ce fichier doit être créé à la **racine du projet** et doit contenir les informations suivantes :

```env
LEGI_API_KEY=api_key
GEMINI_API_KEY=api_key
```
### Lancer l'application streamlit
Afin d'utiliser le RAG, il faut lancer l'application Streamlit.
Pour ce faire, se placer à la racine du projet, dans un terminal :
```
streamlit run app.py
```

ou 

```
python -m streamlit run app.py
```

## Ressources utiles

- [API Legifrance](https://piste.gouv.fr/index.php?option=com_apiportal&view=apitester&usage=api&apitab=tests&apiName=L%C3%A9gifrance&apiId=7e5a0e1d-ffcc-40be-a405-a1a5c1afe950&managerId=3&type=rest&apiVersion=2.4.2&Itemid=179&swaggerVersion=2.0&lang=fr)
- [Les données juridiques](https://www.dila.premier-ministre.gouv.fr/services/repertoire-des-informations-publiques/les-donnees-juridiques)
- [Librairie Python pour appelle l'API Legifrance](https://github.com/pylegifrance/pylegifrance)

## todo
- support du markdown par streamlit
- tester différentes valeurs pour le top-p et la température
- tester différents types de retreivers (Clément)
- tester différents types d'embeddings (Estelle)