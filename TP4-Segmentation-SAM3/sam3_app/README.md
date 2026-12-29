# Application SAM 3 : segmentation d'images par prompt

Application web (Gradio) construite autour de **SAM 3 (Segment Anything Model 3)**.
Cycle Ingénieur : Image Processing.

## Fonctionnalités
* **Image** : chargement par glisser-déposer ; résultat affiché avec masques colorés, boîtes et scores.
* **Prompt** : texte libre (`person`, `car`, `red car`...), exemples cliquables.
* **Seuil de confiance** réglable (0.10 à 0.95).
* **Bounding box** optionnelle, positive ou négative (2 clics sur l'image pour la définir).
* **3 graphiques** : scores par objet, nombre d'objets en fonction du seuil, distribution des scores.
* **Tableau** détaillé : score, coordonnées de la boîte, aire du masque.
* L'image n'est encodée qu'une fois (cache) : changer de prompt ou de seuil est rapide.

## Prérequis
* **GPU NVIDIA avec CUDA** (SAM 3 est volumineux). Sans GPU local : utiliser Google Colab (voir plus bas).
* **Python 3.12** (évitez Python 3.14 : pas de paquets précompilés pour numpy/PyTorch, l'installation échoue), PyTorch avec CUDA.
* Windows : si vous n'avez pas de GPU NVIDIA (vérifier avec `nvidia-smi`), utilisez Google Colab.
* Accès au modèle **`facebook/sam3`** sur Hugging Face (demande d'accès à faire sur la page du modèle) et un token **Read**.

## Installation
```bash
# 0) Environnement Python 3.12 + PyTorch CUDA (voir https://pytorch.org/get-started/locally/)

# 1) SAM 3 : à lancer DANS le dossier cloné "sam3", pas dans sam3_app
git clone https://github.com/facebookresearch/sam3.git
cd sam3
pip install -e ".[notebooks]"
cd ..

# 2) Dépendances de l'application (dans le dossier sam3_app)
pip install -r requirements.txt

# 3) Connexion Hugging Face (une seule fois)
hf auth login                  # (l'ancienne commande huggingface-cli login ne fonctionne plus)
# ou : set HF_TOKEN=hf_xxx (Windows)  /  export HF_TOKEN=hf_xxx (Linux, macOS)
```

## Lancement
```bash
python app.py                  # ouvrir http://127.0.0.1:7860
python app.py --share          # ajoute un lien public temporaire (gradio.live)
python app.py --port 8080      # autre port
```
Au premier lancement, les poids (~3,5 Go) sont téléchargés.

## Lancement sur Google Colab (sans GPU local)
Le notebook `Application_SAM3_execute.ipynb` montre l'application exécutée et testée en local. Pour Colab : ouvrir `Lancer_dans_Colab.ipynb`, activer le GPU, exécuter les cellules dans l'ordre. L'application démarre avec un lien public `https://xxxx.gradio.live`.

## Utilisation
1. Charger une image.
2. Saisir un prompt (en anglais) ; régler le seuil.
3. *(Optionnel)* Dans « Prompt géométrique », cliquer deux coins sur l'image pour tracer la bounding box, choisir Positif ou Négatif.
4. Cliquer sur **Segmenter**.

## Structure du code (`app.py`)
| Partie | Rôle |
|---|---|
| `charger_modele()` | connexion Hugging Face et chargement de SAM 3 |
| `obtenir_etat()` | encodage de l'image avec cache |
| `inferer()` / `lire_sortie()` | prompt texte ou boîte, filtrage par seuil, tri par score |
| `rendre_image()` | superposition des masques, boîtes et scores |
| `fig_scores()`, `fig_seuil()`, `fig_hist()` | les 3 graphiques |
| `segmenter()` | fonction appelée par l'interface |
| `build_interface()` | construction de l'interface Gradio |

## Principe technique
Le modèle est interrogé avec un seuil bas (0.10) puis les objets sont filtrés selon le curseur : on obtient la courbe *nombre d'objets = f(seuil)* sans relancer l'inférence. Les calculs utilisent `torch.inference_mode()` et `torch.autocast` en BFloat16.

## Limites
* Modèle volumineux : GPU nécessaire.
* Le résultat dépend de la formulation du prompt.
* Une bounding box négative influence le modèle mais ne supprime pas forcément un objet reconnu avec un score élevé.
