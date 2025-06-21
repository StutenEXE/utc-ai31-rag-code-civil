import xml.etree.ElementTree as ET


def extraire_numero(nom_article):
    """Récupère le numéro de l'article à partir de la chaîne de caractères de type "Article X..."
    Entrée : str
    Sortie : str
    """
    return nom_article.replace("Article ", "").strip()


def init_corpus_xml():
    """Initialisation du corpus en XML"""
    corpus = ET.Element("code_civil")
    return corpus


def enregistrer_corpus_xml(corpus, filename):
    """Sauvegarde du corpus XML dans un fichier XML"""
    tree = ET.ElementTree(corpus)
    tree.write(filename, encoding="utf-8")


def enregistrer_article_xml(corpus, article):
    """Enregistre un article au format XML
    Entrée : corpus initialisé et article sous forme d'un dictionnaire
    Sortie : corpus dans lequel le nouvel articla a été enregistré
    """
    article_xml = ET.SubElement(corpus, "article")

    ET.SubElement(article_xml, "numero").text = article["numero"].strip()
    if article["titre"].split:
        ET.SubElement(article_xml, "titre").text = " ".join(article["titre"].split())
    if article["livre"].split:
        ET.SubElement(article_xml, "livre").text = " ".join(article["livre"].split())
    if article["chapitre"].split:
        ET.SubElement(article_xml, "chapitre").text = " ".join(
            article["chapitre"].split()
        )
    if article["section"].split:
        ET.SubElement(article_xml, "section").text = " ".join(
            article["section"].split()
        )
    ET.SubElement(article_xml, "contenu").text = " ".join(article["contenu"].split())

    return corpus


def main():
    # Initialiser le corpus
    corpus = init_corpus_xml()

    # Initialiser structure article temp
    article = {
        "numero": "",
        "titre": "",
        "livre": "",
        "chapitre": "",
        "section": "",
        "contenu": "",
    }

    # Récupérer le contenu du Code Civil dans le fichier txt
    contenu_code_civil = []

    with open("./data/code_civil.txt", "r", encoding="utf-8") as code_civil:
        for ligne in code_civil:
            contenu_code_civil.append(ligne)

    i = 0
    len_code = len(contenu_code_civil)

    nb_articles = 0

    while i < len_code:

        if contenu_code_civil[i].startswith("Livre"):
            article["livre"] = contenu_code_civil[i] + " "

            # quand on change de livre, on sort d'un titre, chapitre et section
            article["titre"], article["chapitre"], article["section"] = "", "", ""

            while i + 1 < len_code and contenu_code_civil[i + 1][0].islower():
                article["livre"] += contenu_code_civil[i + 1] + " "
                i += 1

        elif contenu_code_civil[i].startswith("Titre"):
            article["titre"] = contenu_code_civil[i] + " "

            # quand on change de titre, on sort d'un chapitre et d'une section
            article["chapitre"], article["section"] = "", ""

            while i + 1 < len_code and contenu_code_civil[i + 1][0].islower():
                article["titre"] += contenu_code_civil[i + 1] + " "
                i += 1

        elif contenu_code_civil[i].startswith("Chapitre"):
            article["chapitre"] = contenu_code_civil[i] + " "

            # quand on change de chapitre, on sort d'une section
            article["section"] = ""

            while i + 1 < len_code and contenu_code_civil[i + 1][0].islower():
                article["chapitre"] += contenu_code_civil[i + 1] + " "
                i += 1

        elif contenu_code_civil[i].startswith("Section"):
            article["section"] = contenu_code_civil[i] + " "

            while i + 1 < len_code and contenu_code_civil[i + 1][0].islower():
                article["section"] += contenu_code_civil[i + 1] + " "
                i += 1

        elif contenu_code_civil[i].startswith("Article"):
            article["numero"] = extraire_numero(contenu_code_civil[i])

            while i + 1 < len_code and not contenu_code_civil[i + 1].startswith(
                ("Livre", "Titre", "Chapitre", "Section", "Article")
            ):
                article["contenu"] += contenu_code_civil[i + 1] + " "
                i += 1

            enregistrer_article_xml(corpus, article)
            nb_articles += 1
            article["contenu"], article["numero"] = "", ""

        i += 1

    enregistrer_corpus_xml(corpus, "./corpus/corpus_code_civil.xml")
    print(nb_articles, "articles dans le Code Civil")


main()
