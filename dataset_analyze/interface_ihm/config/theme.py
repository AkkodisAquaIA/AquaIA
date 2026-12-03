"""
Thème graphique de l'interface Aqua-IA.

Ce module regroupe :
- les couleurs de l'interface ;
- les couleurs d'état ;
- les styles graphiques communs.
"""

# ==================================================================================================
# COULEURS IHM AQUA-IA
# ==================================================================================================
COULEUR_AQUA_LIGHT = "#66FFCC"
COULEUR_AQUA = "#00CC99"
COULEUR_AQUA_DARK = "#006666"

COULEUR_AQUA_TEXTE = "#003333"
COULEUR_AQUA_PRESSED = "#009977"
COULEUR_AQUA_DARK_PRESSED = "#004C4C"


COULEUR_INFO_FOND = "#E6FFF7"


# ==================================================================================================
# TEXTE
# ==================================================================================================
COULEUR_TEXTE = "#404040"
COULEUR_TEXTE_SECONDAIRE = "#505050"


# ==================================================================================================
# AFFICHAGE DES IMAGES
# ==================================================================================================
COULEUR_FOND_IMAGE = "#202020"
COULEUR_TEXTE_IMAGE = "#D0D0D0"
COULEUR_BORDURE_IMAGE = "#808080"


# ==================================================================================================
# ANNOTATIONS
# ==================================================================================================
COULEUR_BBOX_ROUGE = "#CC0000"
COULEUR_BBOX_VERTE = "#009600"


# ==================================================================================================
# BOUTONS NEUTRES
# ==================================================================================================
COULEUR_BOUTON_NEUTRE = "#707070"
COULEUR_BOUTON_NEUTRE_HOVER = "#909090"
COULEUR_BOUTON_NEUTRE_PRESSED = "#505050"


# ==================================================================================================
# ÉTATS DÉSACTIVÉS 
# ==================================================================================================
COULEUR_DESACTIVE = "#D0D0D0"
COULEUR_TEXTE_DESACTIVE = "#888888"
COULEUR_BORDURE_DESACTIVE = "#BBBBBB"


# ==================================================================================================
# GROUPBOX
# ==================================================================================================
COULEUR_FOND_BOX = "#F8F8F8"
COULEUR_BORDURE_BOX = "#B8B8B8"
COULEUR_TITRE_BOX = COULEUR_AQUA_DARK



# ==================================================================================================
# ÉTAT : ANNOTATION CORRECTE
# ==================================================================================================
COULEUR_SUCCES_TEXTE = "#155724"
COULEUR_SUCCES_FOND = "#D4EDDA"
COULEUR_SUCCES_BORDURE = "#C3E6CB"


# ==================================================================================================
# ÉTAT : À VÉRIFIER
# ==================================================================================================
COULEUR_VERIFICATION_TEXTE = "#856404"
COULEUR_VERIFICATION_FOND = "#FFF3CD"
COULEUR_VERIFICATION_BORDURE = "#FFCC00"


# ==================================================================================================
# ÉTAT : ANNOTATION INCORRECTE
# ==================================================================================================
COULEUR_ERREUR_TEXTE = "#721C24"
COULEUR_ERREUR_FOND = "#F8D7DA"
COULEUR_ERREUR_BORDURE = "#CC0000"


# ==================================================================================================
# STYLE DES BARRES DE PROGRESSION
# ==================================================================================================

STYLE_PROGRESSION = f"""
    QProgressBar {{
        border: 1px solid {COULEUR_AQUA_DARK};
        border-radius: 5px;
        background-color: #E8E8E8;
        color: {COULEUR_TEXTE};
        text-align: center;
        font-weight: bold;
    }}

    QProgressBar::chunk {{
        background-color: {COULEUR_AQUA};
        border-radius: 4px;
    }}
"""



