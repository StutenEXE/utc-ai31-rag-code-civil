from pypdf import PdfReader

def main():
    # Initialisation du reader du fichier PDF
    reader = PdfReader("./data/code_civil.pdf")

    # Récupérer nombre de pages du PDF et l'afficher dans la console
    len_pdf = len(reader.pages)
    print("Le document contient", len_pdf, "pages.")

    with open("./data/code_civil.txt", 'w', encoding='utf-8') as file:
        # Lire chaque page du PDF pour écrire toutes les lignes dans un txt
        for i in range(len_pdf):
            page = reader.pages[i]
            for ligne in page.extract_text().split("\n"):
                # Ne récupérer que les lignes du contenu de la page
                if ligne != ' ' and not ligne.startswith("Code civil"):
                    file.write(ligne + "\n")
    
    print("Extraction terminée.")

main()