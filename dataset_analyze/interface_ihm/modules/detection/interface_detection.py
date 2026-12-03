
from PySide6.QtWidgets import (
    QLabel,
    QPushButton,
    QProgressBar,
)

from config import theme
from tools import utility_ihm as ihm



class InterfaceDetection:
    """
    Gestion de l'interface du module Détection.

    Cette classe regroupera progressivement :
    - la construction de l'interface de détection ;
    - la gestion des états visuels ;
    - le pilotage de la détection ;
    - les mises à jour des progressions.

    Le moteur réel de détection restera indépendant.
    """

    @staticmethod
    def reinitialiser_style_etat(label_etat):
        """
        Rétablit le style standard du message d'état
        de la détection.
        """

        label_etat.setStyleSheet(
            f"""
            QLabel {{
                color: {theme.COULEUR_TEXTE_SECONDAIRE};
                background-color: transparent;
                border: none;
                font-style: italic;
                padding: 4px;
            }}
            """
        )

    @staticmethod
    def appliquer_style_en_cours(label_etat):
        """
        Applique le style visuel correspondant
        à une détection en cours.
        """

        label_etat.setStyleSheet(
            f"""
            QLabel {{
                color: {theme.COULEUR_AQUA_TEXTE};
                background-color: {theme.COULEUR_INFO_FOND};
                border: 1px solid {theme.COULEUR_AQUA};
                border-radius: 4px;
                padding: 6px;
                font-weight: bold;
            }}
            """
        )

    @staticmethod
    def appliquer_style_termine(label_etat):
        """
        Applique le style visuel correspondant
        à une détection terminée avec succès.
        """

        label_etat.setStyleSheet(
            f"""
            QLabel {{
                color: {theme.COULEUR_SUCCES_TEXTE};
                background-color: {theme.COULEUR_SUCCES_FOND};
                border: 1px solid {theme.COULEUR_SUCCES_BORDURE};
                border-radius: 4px;
                padding: 6px;
                font-weight: bold;
            }}
            """
        )

    @staticmethod
    def creer_bouton_lancer():
        """
        Crée le bouton de lancement de la détection.
        """

        bouton = QPushButton(
            "Lancer la détection"
        )

        bouton.setEnabled(False)

        bouton.setStyleSheet(
            ihm.style_bouton(
                couleur_fond=theme.COULEUR_AQUA_DARK,
                couleur_texte="white",
                couleur_bordure=theme.COULEUR_AQUA_DARK_PRESSED,
                couleur_hover=theme.COULEUR_AQUA,
                couleur_texte_hover=theme.COULEUR_AQUA_TEXTE,
                couleur_pressed=theme.COULEUR_AQUA_DARK_PRESSED
            )
        )

        return bouton


    @staticmethod
    def creer_label_repertoire():
        """
        Crée le label affichant le répertoire
        actuellement traité.
        """

        label = QLabel(
            "Répertoire : —"
        )

        label.setStyleSheet(
            f"""
            QLabel {{
                color: {theme.COULEUR_TEXTE};
                font-weight: bold;
                padding-top: 4px;
            }}
            """
        )

        return label

    @staticmethod
    def creer_progression_repertoires():
        """
        Crée la barre de progression des répertoires.
        """

        progression = QProgressBar()

        progression.setRange(
            0,
            1
        )

        progression.setValue(0)

        progression.setFormat(
            "%v / %m répertoires"
        )

        progression.setFixedHeight(24)

        progression.setStyleSheet(
            theme.STYLE_PROGRESSION
        )

        return progression


    @staticmethod
    def creer_label_image():
        """
        Crée le label affichant l'image
        actuellement traitée.
        """

        label = QLabel(
            "Image : —"
        )

        label.setStyleSheet(
            f"""
            QLabel {{
                color: {theme.COULEUR_TEXTE};
                font-weight: bold;
                padding-top: 8px;
            }}
            """
        )

        return label

    @staticmethod
    def creer_progression_images():
        """
        Crée la barre de progression des images.
        """

        progression = QProgressBar()

        progression.setRange(
            0,
            1
        )

        progression.setValue(0)

        progression.setFormat(
            "%v / %m images"
        )

        progression.setFixedHeight(24)

        progression.setStyleSheet(
            theme.STYLE_PROGRESSION
        )

        return progression

    @staticmethod
    def creer_label_etat():
        """
        Crée le label affichant l'état général
        de la détection.
        """

        label = QLabel(
            "En attente de la sélection d’un répertoire."
        )

        InterfaceDetection.reinitialiser_style_etat(
            label
        )

        return label


