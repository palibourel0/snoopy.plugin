"""English labels of the plugin (source labels in French)."""
EN = {
    "Les voies créées sont liées à la caméra : elles suivront ses recalages.":
        "The channels created are linked to the camera: they will follow its resyncs.",
    "Mouvement dans la vidéo…": "Movement in the video…",
    "Mouvement dans la vidéo": "Movement in the video",
    "Mesure le mouvement dans des zones dessinées sur l'image d'une caméra et l'ajoute à l'enregistrement comme de nouvelles voies.":
        "Measures the movement in zones drawn on the image of a camera and adds it to the recording as new channels.",
    "Caméra": "Camera",
    "Zones": "Zones",
    "Ellipse": "Ellipse", "Polygone": "Polygon", "Rectangle": "Rectangle",
    "Supprimer la zone": "Delete the zone",
    "Aucune zone : image entière. Double-clic sur un nom pour le changer ; clic sur un côté d'un polygone pour ajouter un sommet. Éviter la date incrustée dans l'image.":
        "No zone: whole image. Double-click a name to change it; click an edge of a polygon to add a vertex. Avoid the date burnt into the image.",
    "Images comparées": "Compared images",
    "1 image sur {0}": "1 image in {0}", "toutes les images": "every image",
    "Fréquence des voies créées. Le mouvement est mesuré entre deux images comparées : un intervalle plus long rend les mouvements lents plus visibles.":
        "Sampling rate of the new channels. Movement is measured between two compared images: a longer interval makes slow movements more visible.",
    "Largeur d'analyse": "Analysis width",
    "Image réduite à cette largeur : plus rapide et moins sensible au bruit ; plus grande pour un petit animal.":
        "Image reduced to this width: faster and less sensitive to noise; larger for a small animal.",
    "Originale": "Original",
    "Seuil": "Threshold", " niveaux de gris": " grey levels",
    "Un pixel bouge si son niveau de gris (0 à 255) change de plus que ce seuil entre deux images comparées.":
        "A pixel moves if its grey level (0 to 255) changes by more than this threshold between two compared images.",
    "Compenser les changements d'éclairage": "Compensate for lighting changes",
    "Retire la variation de luminosité commune à toute l'image.":
        "Removes the brightness change common to the whole image.",
    "Cliquer ou glisser : aller à cet instant ; molette : zoom ; double-clic sur un morceau : l'analyser ou non":
        "Click or drag: go to that time; wheel: zoom; double-click a segment: analyse it or not",
    "Analyser ce morceau": "Analyse this segment", "Couper ici": "Cut here", "Supprimer la coupure": "Remove the cut",
    "Commence un nouveau morceau à cette image : déplacer ensuite les zones, les autres morceaux ne changent pas":
        "Starts a new segment at this image: then move the zones, the other segments do not change",
    "Réunit ce morceau avec le précédent, dont il prend les zones": "Joins this segment to the previous one, and takes its zones",
    "Trop près d'une coupure ou d'un bout de la vidéo.": "Too close to a cut or to an end of the video.",
    "Morceau": "Segment", "déjà analysé": "already analysed", "à analyser": "to analyse",
    "Les morceaux seront ajoutés à ce groupe.": "The segments will be added to this group.",
    "Ce groupe existe déjà, avec d'autres zones ou une autre fréquence : choisir un autre nom.":
        "This group already exists, with other zones or another rate: choose another name.",
    "Nouveau groupe.": "New group.",
    "Aucun morceau à analyser : tous sont décochés ou déjà analysés.":
        "No segment to analyse: all are unchecked or already analysed.",
    "Nom du groupe": "Group name",
    "Aperçu": "Preview", "Calculer l'aperçu": "Compute the preview", "Lecture des images…": "Reading the images…",
    "Déplacer le trait : image à cet instant, pixels en mouvement en rouge.":
        "Drag the line: image at that time, moving pixels in red.",
    "pixels en mouvement (%)": "moving pixels (%)",
    "Créer les voies": "Create the channels",
    "Synchroniser la vidéo avant : les voies créées ne suivront pas un recalage ultérieur de la caméra.":
        "Synchronise the video first: the new channels will not follow a later shift of the camera.",
    "Aucun fichier vidéo lisible pour cette caméra.": "No readable video file for this camera.",
    "Aucune image dans cette période.": "No image in this period.",
    "Nom de groupe vide ou déjà pris.": "Group name empty or already used.",
    "Deux zones portent le même nom.": "Two zones have the same name.",
    "Mesure du mouvement…": "Measuring the movement…",
    "reste environ {0}": "about {0} left",
    "Échec du calcul": "Computation failed",
    "Fichiers vidéo ignorés ou lus en partie": "Video files skipped or partly read",
    "voie(s)": "channel(s)",
}
