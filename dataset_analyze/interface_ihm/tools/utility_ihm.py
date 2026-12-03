
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QLabel,
    QGroupBox,
    QSizePolicy,
)

from config import theme


#==============================================================================
#==============================================================================

def style_bouton(
    couleur_fond,
    couleur_texte,
    couleur_bordure,
    couleur_hover,
    couleur_texte_hover,
    couleur_pressed,
    couleur_texte_pressed="white"
):
    """
    Génère le style CSS standard d'un bouton Aqua-IA.
    """

    return f"""
        QPushButton {{
            background-color: {couleur_fond};
            color: {couleur_texte};
            border: 1px solid {couleur_bordure};
            border-radius: 6px;
            padding: 8px 18px;
            font-weight: bold;
        }}

        QPushButton:hover {{
            background-color: {couleur_hover};
            color: {couleur_texte_hover};
        }}

        QPushButton:pressed {{
            background-color: {couleur_pressed};
            color: {couleur_texte_pressed};
        }}

        QPushButton:disabled {{
            background-color: {theme.COULEUR_DESACTIVE};
            color: {theme.COULEUR_TEXTE_DESACTIVE};
            border-color: {theme.COULEUR_BORDURE_DESACTIVE};
        }}
    """


def creer_box(titre):
    """
    Crée une QGroupBox standard Aqua-IA
    avec son cadre et son titre.
    """

    box = QGroupBox(titre)

    box.setStyleSheet(
        f"""
        QGroupBox {{
            background-color: {theme.COULEUR_FOND_BOX};
            color: {theme.COULEUR_TITRE_BOX};
            border: 1px solid {theme.COULEUR_BORDURE_BOX};
            border-radius: 6px;
            margin-top: 10px;
            padding-top: 10px;
            font-weight: bold;
        }}

        QGroupBox::title {{
            subcontrol-origin: margin;
            subcontrol-position: top left;
            left: 12px;
            padding: 0 5px;
            background-color: {theme.COULEUR_FOND_BOX};
            color: {theme.COULEUR_TITRE_BOX};
        }}
        """
    )

    return box

def creer_label_affichage(
    texte,
    largeur_min=600,
    hauteur_min=200
):
    """
    Crée une zone standard Aqua-IA
    destinée à l'affichage d'une image.
    """

    label = QLabel(texte)

    label.setAlignment(
        Qt.AlignCenter
    )

    label.setMinimumSize(
        largeur_min,
        hauteur_min
    )

    label.setSizePolicy(
        QSizePolicy.Expanding,
        QSizePolicy.Expanding
    )

    label.setStyleSheet(
        f"""
        QLabel {{
            background-color: {theme.COULEUR_FOND_IMAGE};
            color: {theme.COULEUR_TEXTE_IMAGE};
            border: 1px solid {theme.COULEUR_BORDURE_IMAGE};
        }}
        """
    )

    return label


