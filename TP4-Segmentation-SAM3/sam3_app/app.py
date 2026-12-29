#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SAM 3 - Application de segmentation interactive par prompt
==========================================================
Interface web (Gradio) : image + prompt textuel + seuil de confiance + bounding box
optionnelle, avec affichage des masques, de 3 graphiques et d'un tableau de resultats.

Lancement :
    python app.py                 # http://127.0.0.1:7860
    python app.py --share         # + lien public temporaire (utile sur Google Colab)
    python app.py --port 8080

Prerequis : GPU NVIDIA (CUDA), SAM 3 installe, acces au modele facebook/sam3 sur
Hugging Face et connexion (huggingface-cli login, ou variable d'environnement HF_TOKEN).
"""
import os
import sys
import time
import argparse
import hashlib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import gradio as gr
import torch

USE_CUDA = bool(getattr(getattr(torch, "cuda", None), "is_available", lambda: False)())
processor = None   # initialise par charger_modele()


def charger_modele():
    """Charge SAM 3 (poids Hugging Face) et cree le processeur."""
    global processor
    token = os.environ.get("HF_TOKEN")
    if token:
        from huggingface_hub import login
        login(token=token)
    if not USE_CUDA:
        print("ATTENTION : aucun GPU CUDA detecte. SAM 3 necessite un GPU NVIDIA "
              "(sur Google Colab : Runtime > Change runtime type > GPU).")
    try:
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
    except ImportError:
        sys.exit("SAM 3 n'est pas installe. Voir README.md (git clone + pip install -e .)")
    print("Chargement de SAM 3 (premier lancement : telechargement des poids ~3,5 Go) ...")
    model = build_sam3_image_model()
    processor = Sam3Processor(model)
    print("SAM 3 est pret.")


# ======================================================================
#                       NOYAU : inference, rendu, graphiques
# ======================================================================
SEUIL_BASE = 0.10   # seuil bas : on filtre ensuite avec le curseur
COULEURS = [tuple(int(255 * c) for c in matplotlib.colormaps["tab10"](i)[:3]) for i in range(10)]

_cache = {"cle": None, "state": None}


# ---------------------------------------------------------------- modele
def obtenir_etat(image):
    """Encode l'image une seule fois (cache sur le contenu de l'image)."""
    cle = hashlib.md5(image.tobytes()).hexdigest()
    if _cache["cle"] != cle:
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=USE_CUDA):
            _cache["state"] = processor.set_image(image)
        _cache["cle"] = cle
    return _cache["state"]


def inferer(image, prompt, utiliser_box, box_xyxy, positif):
    """Lance SAM 3 avec un prompt textuel et/ou une bounding box."""
    W, H = image.size
    state = obtenir_etat(image)
    if hasattr(processor, "reset_all_prompts"):
        processor.reset_all_prompts(state)
    processor.set_confidence_threshold(SEUIL_BASE)

    sortie = None
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=USE_CUDA):
        if prompt:
            sortie = processor.set_text_prompt(state=state, prompt=prompt)
        if utiliser_box:
            x1, y1, x2, y2 = box_xyxy
            box_norm = [((x1 + x2) / 2) / W, ((y1 + y2) / 2) / H, (x2 - x1) / W, (y2 - y1) / H]
            sortie = processor.add_geometric_prompt(box=box_norm, label=positif, state=state)
    return sortie


def a_numpy(x):
    return x.detach().float().cpu().numpy()


def lire_sortie(sortie, seuil):
    """Retourne (scores_candidats, masks, boxes, scores) filtres par seuil et tries par score."""
    vide = (np.zeros(0), np.zeros((0, 1, 1)), np.zeros((0, 4)), np.zeros(0))
    if sortie is None or sortie.get("scores") is None:
        return vide
    scores_all = a_numpy(sortie["scores"]).reshape(-1)
    garde = np.where(scores_all >= seuil)[0]
    if len(garde) == 0:
        return (scores_all,) + vide[1:]
    masks = a_numpy(sortie["masks"][garde.tolist()])
    if masks.ndim == 4:
        masks = masks[:, 0]
    boxes = a_numpy(sortie["boxes"])[garde]
    scores = scores_all[garde]
    ordre = np.argsort(-scores)
    return scores_all, masks[ordre], boxes[ordre], scores[ordre]


# ---------------------------------------------------------------- rendu image
def _police(taille):
    try:
        return ImageFont.load_default(size=taille)
    except Exception:
        return ImageFont.load_default()


def rendre_image(image, masks, boxes, scores, box_prompt=None, positif=True):
    base = image.convert("RGBA")
    W, H = base.size
    for i, m in enumerate(masks):
        couleur = COULEURS[i % 10]
        calque = Image.new("RGBA", base.size, couleur + (255,))
        masque = Image.fromarray(((m > 0).astype(np.uint8)) * 110)   # opacite ~43 %
        if masque.size != base.size:
            masque = masque.resize(base.size)
        base.paste(calque, (0, 0), masque)

    draw = ImageDraw.Draw(base)
    lw = max(2, W // 400)
    police = _police(max(12, W // 60))
    for i, (b, s) in enumerate(zip(boxes, scores)):
        couleur = COULEURS[i % 10]
        x1, y1, x2, y2 = [float(v) for v in b]
        draw.rectangle([x1, y1, x2, y2], outline=couleur, width=lw)
        txt = f"#{i + 1}  {float(s):.2f}"
        pos = (x1, max(0, y1 - max(12, W // 60) - 4))
        tb = draw.textbbox(pos, txt, font=police)
        draw.rectangle(tb, fill=(255, 255, 255))
        draw.text(pos, txt, fill=(0, 0, 0), font=police)

    if box_prompt is not None:
        c = (0, 200, 0) if positif else (230, 0, 0)
        draw.rectangle(list(box_prompt), outline=c, width=lw + 2)
    return base.convert("RGB")


# ---------------------------------------------------------------- graphiques
def fig_scores(scores, seuil):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    if len(scores):
        n = len(scores)
        ax.bar(range(1, n + 1), scores, color=[tuple(c / 255 for c in COULEURS[i % 10]) for i in range(n)])
        ax.axhline(seuil, color="red", ls="--", label=f"seuil = {seuil:.2f}")
        ax.axhline(float(np.mean(scores)), color="gray", ls=":", label=f"moyenne = {np.mean(scores):.2f}")
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Objet (n°, par score décroissant)")
        ax.set_ylabel("Score de confiance")
        if n <= 25:
            ax.set_xticks(range(1, n + 1))
        ax.legend(loc="lower right", fontsize=8)
    else:
        ax.text(0.5, 0.5, "Aucun objet détecté", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    ax.set_title("Scores par objet")
    fig.tight_layout()
    plt.close(fig)
    return fig


def fig_seuil(scores_all, seuil):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ts = np.round(np.arange(0.10, 0.96, 0.05), 2)
    counts = [int((scores_all >= t).sum()) for t in ts]
    ax.plot(ts, counts, marker="o")
    ax.axvline(seuil, color="red", ls="--", label=f"seuil actuel = {seuil:.2f}")
    ax.set_xlabel("Seuil de confiance")
    ax.set_ylabel("Nombre d'objets")
    ax.set_title("Nombre d'objets en fonction du seuil")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.close(fig)
    return fig


def fig_hist(scores_all, seuil):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    if len(scores_all):
        ax.hist(scores_all, bins=np.arange(0.1, 1.01, 0.05), edgecolor="white")
        ax.axvline(seuil, color="red", ls="--", label=f"seuil = {seuil:.2f}")
        ax.set_xlabel("Score")
        ax.set_ylabel("Nombre de candidats")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "Aucun candidat", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    ax.set_title("Distribution des scores (tous candidats)")
    fig.tight_layout()
    plt.close(fig)
    return fig


# ---------------------------------------------------------------- fonction principale
def segmenter(image, prompt, seuil, utiliser_box, x1, y1, x2, y2, polarite):
    if image is None:
        raise gr.Error("Chargez d'abord une image.")
    prompt = (prompt or "").strip()
    if not prompt and not utiliser_box:
        raise gr.Error("Saisissez un prompt textuel ou activez la bounding box.")

    image = image.convert("RGB")
    W, H = image.size
    positif = str(polarite).startswith("Positif")

    box_xyxy = None
    if utiliser_box:
        if None in (x1, y1, x2, y2):
            raise gr.Error("Renseignez les 4 coordonnées de la bounding box.")
        xa, xb = sorted([float(x1), float(x2)])
        ya, yb = sorted([float(y1), float(y2)])
        xa, xb = max(0.0, xa), min(float(W), xb)
        ya, yb = max(0.0, ya), min(float(H), yb)
        if (xb - xa) < 2 or (yb - ya) < 2:
            raise gr.Error("Bounding box invalide : cliquez deux coins distincts sur l'image.")
        box_xyxy = (xa, ya, xb, yb)

    t0 = time.time()
    sortie = inferer(image, prompt, utiliser_box, box_xyxy, positif)
    dt = time.time() - t0

    scores_all, masks, boxes, scores = lire_sortie(sortie, float(seuil))

    img_out = rendre_image(image, masks, boxes, scores, box_xyxy, positif)

    lignes = []
    for i in range(len(scores)):
        bx = boxes[i]
        lignes.append({
            "N°": i + 1,
            "Score": round(float(scores[i]), 3),
            "x1": int(bx[0]), "y1": int(bx[1]), "x2": int(bx[2]), "y2": int(bx[3]),
            "Aire du masque (px)": int((masks[i] > 0).sum()),
        })
    tableau = pd.DataFrame(lignes, columns=["N°", "Score", "x1", "y1", "x2", "y2", "Aire du masque (px)"])

    desc = []
    if prompt:
        desc.append(f"texte « **{prompt}** »")
    if box_xyxy is not None:
        desc.append("bounding box **" + ("positive" if positif else "négative") + "**")
    if len(scores):
        stats = f"score moyen **{scores.mean():.2f}** (min {scores.min():.2f}, max {scores.max():.2f})"
    else:
        stats = "aucun objet au-dessus du seuil"
    resume = (
        f"### {len(scores)} objet(s) détecté(s)\n"
        f"Prompt : {' + '.join(desc)} · seuil **{float(seuil):.2f}** · {stats} · "
        f"{len(scores_all)} candidat(s) au seuil de base {SEUIL_BASE:.2f} · inférence {dt:.2f} s"
    )

    return (img_out, fig_scores(scores, float(seuil)), fig_seuil(scores_all, float(seuil)),
            fig_hist(scores_all, float(seuil)), tableau, resume)


def clic_sur_image(evt: gr.SelectData, n, x1, y1, x2, y2):
    """1er clic = 1er coin, 2e clic = coin oppose ; la bounding box est alors prete."""
    x, y = int(evt.index[0]), int(evt.index[1])
    if n % 2 == 0:
        return n + 1, x, y, x, y, False
    xa, xb = sorted([int(x1), x])
    ya, yb = sorted([int(y1), y])
    return n + 1, xa, ya, xb, yb, True


# ======================================================================
#                       INTERFACE GRADIO
# ======================================================================
def build_interface():
    """Construit l'interface Gradio (prompt, image, graphiques, tableau)."""
    EXEMPLES_PROMPTS = [["person"], ["car"], ["tree"], ["bicycle"], ["dog"], ["red car"], ["vehicle"]]

    with gr.Blocks(title="SAM 3 - Segmentation interactive") as demo:
        gr.Markdown(
            "# 🧩 SAM 3 : segmentation d'images par prompt\n"
            "Chargez une image, saisissez un **prompt textuel**, réglez le **seuil de confiance** "
            "puis cliquez sur **Segmenter**. Vous pouvez aussi ajouter une **bounding box** "
            "(cliquez 2 coins sur l'image)."
        )

        n_clics = gr.State(0)

        with gr.Row():
            with gr.Column(scale=1):
                img_in = gr.Image(type="pil", label="1) Image d'entrée (2 clics = bounding box)", height=430)
                prompt = gr.Textbox(label="2) Prompt textuel", value="person",
                                    placeholder="ex. person, car, red car, dog...")
                gr.Examples(examples=EXEMPLES_PROMPTS, inputs=[prompt], label="Exemples de prompts")
                seuil = gr.Slider(0.10, 0.95, value=0.50, step=0.05, label="3) Seuil de confiance")

                with gr.Accordion("4) Prompt géométrique : bounding box (optionnel)", open=False):
                    utiliser_box = gr.Checkbox(value=False, label="Utiliser la bounding box")
                    polarite = gr.Radio(["Positif (cet objet)", "Négatif (pas cet objet)"],
                                        value="Positif (cet objet)", label="Type d'exemple")
                    with gr.Row():
                        bx1 = gr.Number(value=0, label="x1", precision=0)
                        by1 = gr.Number(value=0, label="y1", precision=0)
                        bx2 = gr.Number(value=0, label="x2", precision=0)
                        by2 = gr.Number(value=0, label="y2", precision=0)

                bouton = gr.Button("🚀 Segmenter", variant="primary")

            with gr.Column(scale=1):
                img_out = gr.Image(type="pil", label="Résultat : masques, boîtes et scores", height=430)
                resume_md = gr.Markdown()

        gr.Markdown("## 📊 Graphiques")
        with gr.Row():
            plot_scores = gr.Plot(label="Scores par objet")
            plot_seuil = gr.Plot(label="Nombre d'objets selon le seuil")
            plot_hist = gr.Plot(label="Distribution des scores")

        tableau = gr.Dataframe(label="📋 Détail des objets détectés", interactive=False)

        entrees = [img_in, prompt, seuil, utiliser_box, bx1, by1, bx2, by2, polarite]
        sorties = [img_out, plot_scores, plot_seuil, plot_hist, tableau, resume_md]

        bouton.click(segmenter, inputs=entrees, outputs=sorties)
        prompt.submit(segmenter, inputs=entrees, outputs=sorties)
        img_in.select(clic_sur_image, inputs=[n_clics, bx1, by1, bx2, by2],
                      outputs=[n_clics, bx1, by1, bx2, by2, utiliser_box])
    return demo


# ======================================================================
#                                 MAIN
# ======================================================================
def main():
    parser = argparse.ArgumentParser(description="Application SAM 3 (segmentation par prompt)")
    parser.add_argument("--host", default="127.0.0.1", help="adresse d'ecoute (0.0.0.0 pour le reseau local)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="cree un lien public temporaire (gradio.live)")
    args = parser.parse_args()

    charger_modele()
    demo = build_interface()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
