# Application interactive - Atelier SAM 3 (Segment Anything Model 3)
# Version en ligne pour Hugging Face Spaces (ZeroGPU).

import re
import time

import spaces  # à importer avant torch sur ZeroGPU
import gradio as gr
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont
from transformers import Sam3Model, Sam3Processor

# Les poids sont protégés : le secret HF_TOKEN du Space est lu automatiquement.
MODELE = "facebook/sam3"
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Sam3Model.from_pretrained(MODELE).to(device).eval()
processor = Sam3Processor.from_pretrained(MODELE)

# On garde toutes les prédictions au-dessus d'un seuil très bas, puis on filtre
# avec le seuil choisi dans l'interface : une seule inférence suffit pour tracer
# la courbe "nombre d'objets = f(seuil)".
SCORE_MIN = 0.05

print("SAM 3 est pret.")


# --- 2. Fonctions : inférence, visualisation, graphiques ---

TAILLE_MAX = 1280  # les grandes images sont réduites pour accélérer l'inférence
ALPHA = 0.45
PALETTE = [
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
    (140, 86, 75), (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207),
]
MODES = ["Texte", "Bounding box (positive)", "Texte + bounding box"]

MAX_PROMPTS = 8  # limite le temps de GPU utilisé par comparaison


def couleur(i):
    return PALETTE[i % len(PALETTE)]


def couleur_mpl(i):
    return tuple(c / 255 for c in couleur(i))


def preparer_image(image):
    image = image.convert("RGB")
    if max(image.size) > TAILLE_MAX:
        image = image.copy()
        image.thumbnail((TAILLE_MAX, TAILLE_MAX))
    return image


def duree_gpu(image, prompts, box_xyxy=None, positif=True):
    """Temps de GPU maximal réservé (secondes)."""
    return 8 + len(prompts)


@spaces.GPU(duration=duree_gpu)
@torch.inference_mode()
def executer_sam3(image, prompts, box_xyxy=None, positif=True):
    """Encode l'image une seule fois, puis lance SAM 3 pour chaque prompt.

    Un prompt None signifie : bounding box seule, sans texte.
    Retourne, pour chaque prompt, les prédictions de score > SCORE_MIN et la durée.
    """
    t0 = time.time()
    W, H = image.size
    pixels = processor(images=image, return_tensors="pt").to(device)
    vision = model.get_vision_features(pixel_values=pixels["pixel_values"])

    resultats = []
    for prompt in prompts:
        options = {}
        if box_xyxy is not None:
            options = {
                "input_boxes": [[box_xyxy]],
                "input_boxes_labels": [[1 if positif else 0]],
            }
        entrees = processor(
            text=prompt, original_sizes=[[H, W]], return_tensors="pt", **options
        ).to(device)
        entrees.pop("original_sizes")
        sortie = model(vision_embeds=vision, **entrees)
        r = processor.post_process_instance_segmentation(
            sortie, threshold=SCORE_MIN, mask_threshold=0.5, target_sizes=[(H, W)]
        )[0]
        scores = r["scores"].float().cpu().numpy()
        ordre = np.argsort(-scores)
        resultats.append({
            "masks": r["masks"].cpu().numpy().astype(bool).reshape(-1, H, W)[ordre],
            "boxes": r["boxes"].float().cpu().numpy().reshape(-1, 4)[ordre],
            "scores": scores[ordre],
        })
    return resultats, time.time() - t0


def filtrer(res, seuil):
    garde = res["scores"] >= seuil
    return {k: v[garde] for k, v in res.items()}


def police(image):
    taille = max(14, round(max(image.size) / 60))
    try:
        return ImageFont.load_default(size=taille)
    except TypeError:
        return ImageFont.load_default()


def dessiner_resultats(image, res, box_prompt=None, positif=True):
    """Masques colorés + bounding boxes + scores, dessinés directement sur l'image."""
    base = np.asarray(image).astype(np.float32)
    for i, m in enumerate(res["masks"]):
        base[m] = base[m] * (1 - ALPHA) + np.array(couleur(i)) * ALPHA
    out = Image.fromarray(base.clip(0, 255).astype(np.uint8))

    d = ImageDraw.Draw(out)
    lw = max(2, round(max(out.size) / 400))
    f = police(out)
    for i, (b, s) in enumerate(zip(res["boxes"], res["scores"])):
        x1, y1, x2, y2 = [float(v) for v in b]
        d.rectangle([x1, y1, x2, y2], outline=couleur(i), width=lw)
        texte = f"#{i + 1}  {s:.2f}"
        tb = d.textbbox((x1, y1), texte, font=f)
        h = tb[3] - tb[1] + 6
        y_txt = y1 - h if y1 - h >= 0 else y1
        d.rectangle([x1, y_txt, x1 + tb[2] - tb[0] + 8, y_txt + h], fill=couleur(i))
        d.text((x1 + 4, y_txt + 2), texte, fill="white", font=f)

    if box_prompt is not None:
        dessiner_box_prompt(d, box_prompt, positif, lw)
    return out


def dessiner_box_prompt(d, box, positif, lw):
    c = (0, 220, 0) if positif else (230, 0, 0)
    x1, y1, x2, y2 = box
    # contour en pointillés pour distinguer le prompt des détections
    pas = 12
    for x in np.arange(x1, x2, pas * 2):
        d.line([x, y1, min(x + pas, x2), y1], fill=c, width=lw + 1)
        d.line([x, y2, min(x + pas, x2), y2], fill=c, width=lw + 1)
    for y in np.arange(y1, y2, pas * 2):
        d.line([x1, y, x1, min(y + pas, y2)], fill=c, width=lw + 1)
        d.line([x2, y, x2, min(y + pas, y2)], fill=c, width=lw + 1)


def tableau(res, image):
    W, H = image.size
    lignes = []
    for i, (m, b, s) in enumerate(zip(res["masks"], res["boxes"], res["scores"])):
        aire = int(m.sum())
        lignes.append({
            "Objet": f"#{i + 1}",
            "Score": round(float(s), 3),
            "x1": int(b[0]), "y1": int(b[1]), "x2": int(b[2]), "y2": int(b[3]),
            "Aire (px)": aire,
            "Aire (%)": round(100 * aire / (W * H), 2),
        })
    colonnes = ["Objet", "Score", "x1", "y1", "x2", "y2", "Aire (px)", "Aire (%)"]
    return pd.DataFrame(lignes, columns=colonnes)


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


def graphe_scores(res, seuil):
    fig = Figure(figsize=(5, 3.4), layout="constrained")
    ax = fig.subplots()
    n = len(res["scores"])
    if n:
        noms = [f"#{i + 1}" for i in range(n)]
        ax.bar(noms, res["scores"], color=[couleur_mpl(i) for i in range(n)])
        if n > 12:
            ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    else:
        ax.text(0.5, 0.5, "Aucun objet détecté", ha="center", va="center", transform=ax.transAxes)
    ax.axhline(seuil, color="crimson", ls="--", lw=1.2, label=f"seuil = {seuil:.2f}")
    ax.set_ylim(0, 1)
    ax.set_title("Score de confiance par objet")
    ax.set_ylabel("Score")
    ax.legend(loc="upper right", frameon=False)
    style_axes(ax)
    return fig


def graphe_aires(res, image):
    fig = Figure(figsize=(5, 3.4), layout="constrained")
    ax = fig.subplots()
    n = len(res["masks"])
    if n:
        W, H = image.size
        aires = [100 * m.sum() / (W * H) for m in res["masks"]]
        noms = [f"#{i + 1}" for i in range(n)]
        ax.bar(noms, aires, color=[couleur_mpl(i) for i in range(n)])
        if n > 12:
            ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    else:
        ax.text(0.5, 0.5, "Aucun masque", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Surface de chaque masque")
    ax.set_ylabel("% de l'image")
    style_axes(ax)
    return fig


def graphe_seuil(scores_tous, seuil, marques=(0.2, 0.5, 0.7, 0.9)):
    fig = Figure(figsize=(5, 3.4), layout="constrained")
    ax = fig.subplots()
    ts = np.linspace(SCORE_MIN, 1, 200)
    nb = [(scores_tous >= t).sum() for t in ts]
    ax.step(ts, nb, where="post", color="#1f77b4", lw=2)
    for t in marques:
        k = int((scores_tous >= t).sum())
        ax.plot(t, k, "o", color="#1f77b4")
        ax.annotate(str(k), (t, k), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=9)
    ax.axvline(seuil, color="crimson", ls="--", lw=1.2, label=f"seuil actuel = {seuil:.2f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.set_title("Nombre d'objets selon le seuil")
    ax.set_xlabel("Seuil de confiance")
    ax.set_ylabel("Objets conservés")
    ax.legend(loc="upper right", frameon=False)
    style_axes(ax)
    return fig


def graphe_comparaison(noms, nombres, moyennes):
    fig = Figure(figsize=(10, 3.6), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    cols = [couleur_mpl(i) for i in range(len(noms))]
    ax1.bar(noms, nombres, color=cols)
    ax1.set_title("Nombre d'objets détectés")
    ax2.bar(noms, moyennes, color=cols)
    ax2.set_ylim(0, 1)
    ax2.set_title("Score moyen")
    for ax in (ax1, ax2):
        ax.tick_params(axis="x", labelrotation=20)
        style_axes(ax)
    return fig


# --- 3. Interface Gradio ---

def lire_image(orig, img_comp):
    image = orig if orig is not None else img_comp
    if image is None:
        raise gr.Error("Chargez d'abord une image.")
    return preparer_image(image)


def lire_box(image, x1, y1, x2, y2):
    """Remet les coins dans l'ordre et limite la boîte à l'image. None si incomplète."""
    if None in (x1, y1, x2, y2):
        return None
    W, H = image.size
    xa, xb = sorted(min(max(float(x), 0), W) for x in (x1, x2))
    ya, yb = sorted(min(max(float(y), 0), H) for y in (y1, y2))
    if xb - xa < 1 or yb - ya < 1:
        return None
    return [xa, ya, xb, yb]


def lire_prompts(texte):
    return [p.strip() for p in re.split(r"[,\n;]", texte or "") if p.strip()]


def on_upload(img):
    if img is None:
        return None, [], None, None, None, None
    img = preparer_image(img)
    return img, [], None, None, None, None


def on_select(orig, clics, evt: gr.SelectData):
    if orig is None:
        return gr.update(), clics, gr.update(), gr.update(), gr.update(), gr.update()
    x, y = int(evt.index[0]), int(evt.index[1])
    apercu = orig.copy()
    d = ImageDraw.Draw(apercu)
    r = max(4, round(max(apercu.size) / 150))

    if len(clics) != 1:
        clics = [(x, y)]
        d.ellipse([x - r, y - r, x + r, y + r], fill=(0, 220, 0), outline="white")
        return apercu, clics, gr.update(), gr.update(), gr.update(), gr.update()

    (xa, ya) = clics[0]
    box = [min(xa, x), min(ya, y), max(xa, x), max(ya, y)]
    dessiner_box_prompt(d, box, True, max(2, round(max(apercu.size) / 400)))
    return apercu, [clics[0], (x, y)], *box


def on_afficher_box(orig, x1, y1, x2, y2, polarite):
    if orig is None:
        gr.Warning("Chargez d'abord une image.")
        return gr.update()
    box = lire_box(orig, x1, y1, x2, y2)
    if box is None:
        gr.Warning("Pas encore de boîte : cliquez deux coins opposés de l'objet sur l'image, "
                   "ou remplissez x1, y1, x2 et y2.")
        return orig
    apercu = orig.copy()
    d = ImageDraw.Draw(apercu)
    dessiner_box_prompt(d, box, polarite == "Positive", max(2, round(max(apercu.size) / 400)))
    return apercu


def on_effacer_box(orig):
    return orig, [], None, None, None, None


def on_grille(orig):
    if orig is None:
        raise gr.Error("Chargez d'abord une image.")
    W, H = orig.size
    fig = Figure(figsize=(10, 10 * H / W + 0.5), layout="constrained")
    ax = fig.subplots()
    ax.imshow(orig)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.grid(color="white", alpha=0.6)
    ax.set_title("Image avec grille (coordonnées en pixels)")
    return gr.update(value=fig, visible=True)


def on_segmenter(orig, img_comp, mode, prompt, seuil, polarite, x1, y1, x2, y2):
    image = lire_image(orig, img_comp)
    box = lire_box(image, x1, y1, x2, y2)
    positif = polarite == "Positive" or mode == "Bounding box (positive)"
    if mode != "Bounding box (positive)" and not (prompt or "").strip():
        raise gr.Error("Écrivez un prompt textuel (ex : person, car, dog).")
    if mode != "Texte" and box is None:
        raise gr.Error("Définissez une bounding box : 2 clics sur l'image ou saisie x1, y1, x2, y2.")

    texte = None if mode == "Bounding box (positive)" else prompt.strip()
    (tous,), duree = executer_sam3(image, [texte], box if mode != "Texte" else None, positif)
    res = filtrer(tous, seuil)

    n = len(res["scores"])
    resume = (
        f"### Résultat\n"
        f"- **Mode :** {mode}\n"
        + (f"- **Prompt :** `{prompt.strip()}`\n" if mode != "Bounding box (positive)" else "")
        + (f"- **Boîte :** {[int(v) for v in box]} ({'positive' if positif else 'négative'})\n" if mode != "Texte" else "")
        + f"- **Seuil :** {seuil:.2f}\n"
        f"- **Objets détectés :** {n}\n"
        + (f"- **Score moyen :** {res['scores'].mean():.3f} (min {res['scores'].min():.3f}, max {res['scores'].max():.3f})\n" if n else "")
        + f"- **Temps d'inférence :** {duree:.2f} s"
    )
    image_res = dessiner_resultats(image, res, box if mode != "Texte" else None, positif)
    return (
        image_res,
        resume,
        tableau(res, image),
        graphe_scores(res, seuil),
        graphe_aires(res, image),
        graphe_seuil(tous["scores"], seuil),
    )


def on_comparer_prompts(orig, img_comp, texte, seuil):
    image = lire_image(orig, img_comp)
    prompts = lire_prompts(texte)
    if not prompts:
        raise gr.Error("Écrivez au moins un prompt (séparés par des virgules).")
    if len(prompts) > MAX_PROMPTS:
        raise gr.Error(f"Maximum {MAX_PROMPTS} prompts à la fois.")

    galerie, lignes = [], []
    tous, _ = executer_sam3(image, prompts)
    for p, r in zip(prompts, tous):
        res = filtrer(r, seuil)
        n = len(res["scores"])
        moy = float(res["scores"].mean()) if n else 0.0
        galerie.append((dessiner_resultats(image, res), f"{p} — {n} objet(s), score moyen {moy:.2f}"))
        lignes.append({
            "Prompt": p,
            "Objets": n,
            "Score moyen": round(moy, 3),
            "Score max": round(float(res["scores"].max()), 3) if n else 0.0,
        })
    df = pd.DataFrame(lignes)
    return galerie, df, graphe_comparaison(df["Prompt"].tolist(), df["Objets"].tolist(), df["Score moyen"].tolist())


def on_comparer_seuils(orig, img_comp, prompt, texte_seuils):
    image = lire_image(orig, img_comp)
    if not (prompt or "").strip():
        raise gr.Error("Écrivez un prompt textuel.")
    try:
        seuils = sorted({float(s) for s in lire_prompts(texte_seuils)})
    except ValueError:
        raise gr.Error("Seuils invalides : exemple 0.2, 0.5, 0.7, 0.9")
    if not seuils or any(not 0 <= s <= 1 for s in seuils):
        raise gr.Error("Les seuils doivent être compris entre 0 et 1.")

    (tous,), _ = executer_sam3(image, [prompt.strip()])
    galerie, lignes = [], []
    for s in seuils:
        res = filtrer(tous, s)
        n = len(res["scores"])
        galerie.append((dessiner_resultats(image, res), f"seuil {s:.2f} — {n} objet(s)"))
        lignes.append({"Seuil": s, "Objets": n,
                       "Score min conservé": round(float(res["scores"].min()), 3) if n else None})
    return galerie, pd.DataFrame(lignes), graphe_seuil(tous["scores"], seuils[len(seuils) // 2], seuils)


with gr.Blocks(title="Atelier SAM 3") as demo:
    gr.Markdown(
        "# Atelier SAM 3 — Segmentation par prompt\n"
        "Chargez une image, puis segmentez-la avec un **prompt textuel**, une **bounding box** "
        "ou les deux. Écrivez les prompts **en anglais**. Pour dessiner une boîte : **cliquez deux coins opposés** sur l'image."
    )
    image_orig = gr.State(None)
    clics = gr.State([])

    with gr.Row():
        with gr.Column(scale=3):
            image_in = gr.Image(type="pil", label="Image (2 clics = bounding box)", height=460)
        with gr.Column(scale=2):
            gr.Markdown("### Bounding box `[x1, y1, x2, y2]` (pixels)")
            with gr.Row():
                bx1 = gr.Number(label="x1", precision=0)
                by1 = gr.Number(label="y1", precision=0)
            with gr.Row():
                bx2 = gr.Number(label="x2", precision=0)
                by2 = gr.Number(label="y2", precision=0)
            polarite = gr.Radio(["Positive", "Négative"], value="Positive", label="Type de boîte",
                                info="Positive : « je cherche ceci » — Négative : « pas ceci »")
            with gr.Row():
                btn_afficher = gr.Button("Afficher la boîte")
                btn_effacer = gr.Button("Effacer la boîte")
            btn_grille = gr.Button("Afficher l'image avec une grille")
    grille = gr.Plot(show_label=False, visible=False)

    with gr.Tabs():
        with gr.Tab("1. Segmentation"):
            with gr.Row():
                mode = gr.Radio(MODES, value="Texte", label="Type de prompt")
                prompt = gr.Textbox(label="Prompt textuel", value="person",
                                    placeholder="person, car, dog, red car...")
                seuil = gr.Slider(0.05, 1.0, value=0.5, step=0.05, label="Seuil de confiance")
            btn_seg = gr.Button("Segmenter", variant="primary")
            with gr.Row():
                image_out = gr.Image(label="Masques + boîtes + scores", height=520, scale=3)
                with gr.Column(scale=2):
                    resume = gr.Markdown()
                    table = gr.Dataframe(label="Objets détectés", interactive=False)
            with gr.Row():
                plot_scores = gr.Plot(show_label=False)
                plot_aires = gr.Plot(show_label=False)
                plot_seuil = gr.Plot(show_label=False)

        with gr.Tab("2. Comparer des prompts"):
            gr.Markdown("Testez plusieurs formulations du même concept (Travail 2). "
                        "L'image n'est encodée qu'une seule fois.")
            with gr.Row():
                prompts_cmp = gr.Textbox(label="Prompts (séparés par des virgules)",
                                         value="car, vehicle, red car, white car", scale=3)
                seuil_cmp = gr.Slider(0.05, 1.0, value=0.5, step=0.05, label="Seuil", scale=1)
            btn_cmp = gr.Button("Comparer", variant="primary")
            plot_cmp = gr.Plot(show_label=False)
            table_cmp = gr.Dataframe(label="Résumé", interactive=False)
            galerie_cmp = gr.Gallery(label="Résultats par prompt", columns=2, height="auto")

        with gr.Tab("3. Seuil de confiance"):
            gr.Markdown("Une seule inférence, puis filtrage à chaque seuil (Travail 5).")
            with gr.Row():
                prompt_seuil = gr.Textbox(label="Prompt textuel", value="person", scale=2)
                seuils_txt = gr.Textbox(label="Seuils à comparer", value="0.2, 0.5, 0.7, 0.9", scale=2)
            btn_seuils = gr.Button("Comparer les seuils", variant="primary")
            with gr.Row():
                plot_seuils = gr.Plot(show_label=False)
                table_seuils = gr.Dataframe(label="Résumé", interactive=False)
            galerie_seuils = gr.Gallery(label="Résultats par seuil", columns=2, height="auto")

    box_inputs = [bx1, by1, bx2, by2]
    image_in.upload(on_upload, image_in, [image_orig, clics, *box_inputs])
    image_in.clear(lambda: (None, [], None, None, None, None), None, [image_orig, clics, *box_inputs])
    image_in.select(on_select, [image_orig, clics], [image_in, clics, *box_inputs])
    btn_afficher.click(on_afficher_box, [image_orig, *box_inputs, polarite], image_in)
    btn_effacer.click(on_effacer_box, image_orig, [image_in, clics, *box_inputs])
    btn_grille.click(on_grille, image_orig, grille)

    btn_seg.click(
        on_segmenter,
        [image_orig, image_in, mode, prompt, seuil, polarite, *box_inputs],
        [image_out, resume, table, plot_scores, plot_aires, plot_seuil],
    )
    prompt.submit(
        on_segmenter,
        [image_orig, image_in, mode, prompt, seuil, polarite, *box_inputs],
        [image_out, resume, table, plot_scores, plot_aires, plot_seuil],
    )
    btn_cmp.click(on_comparer_prompts, [image_orig, image_in, prompts_cmp, seuil_cmp],
                  [galerie_cmp, table_cmp, plot_cmp])
    btn_seuils.click(on_comparer_seuils, [image_orig, image_in, prompt_seuil, seuils_txt],
                     [galerie_seuils, table_seuils, plot_seuils])


# --- 4. Lancement ---
demo.queue().launch()
