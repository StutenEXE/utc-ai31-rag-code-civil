# Projet AI31

Groupe :

- Alexandre Bidaux
- Julie Chartier
- Clément Martins
- Estelle Tourasse

## Choix de la base documentaire

Nous choisissons de créer un RAG capable de répondre à des questions en citant ses sources sur des sujets juridiques. Nous récupérons le contenu du code civil grâce à une API de LegiFrance.

## Prérequis

Pour faire fonctionner le projet, vous aurez besoin d'installer des bibliothèques Python grâce aux commandes suivantes :

```
python -m pip install langchain-core langchain langchain-google-genai -U langchain-community chromadb
python -m pip install pylegifrance
python -m pip install bs4
```

## Ressources utiles

- [API Legifrance](https://piste.gouv.fr/index.php?option=com_apiportal&view=apitester&usage=api&apitab=tests&apiName=L%C3%A9gifrance&apiId=7e5a0e1d-ffcc-40be-a405-a1a5c1afe950&managerId=3&type=rest&apiVersion=2.4.2&Itemid=179&swaggerVersion=2.0&lang=fr)
- [Les données juridiques](https://www.dila.premier-ministre.gouv.fr/services/repertoire-des-informations-publiques/les-donnees-juridiques)
- [Librairie Python pour appelle l'API Legifrance](https://github.com/pylegifrance/pylegifrance)

## Organisation des secrets

Afin de protéger les secrets de l'application, nous ne partageons pas le fichier `.env` les stockant.
Ce fichier doit être créé à la **racine du projet** et doit contenir les informations suivantes :

```env
LEGI_API_KEY=api_key
GEMINI_API_KEY=api_key
```
