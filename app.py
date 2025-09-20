import streamlit as st
from PIL import Image
import torch
import numpy as np
from transformers import CLIPProcessor, CLIPModel
from typing import List, Dict

st.set_page_config(page_title="CLIP Photo Classifier (sans API)", page_icon="📷", layout="wide")

@st.cache_resource(show_spinner=False)
def load_model(model_name: str = "openai/clip-vit-base-patch32", device: str = "cpu"):
    device = torch.device(device)
    model = CLIPModel.from_pretrained(model_name)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.to(device)
    model.eval()
    return model, processor, device

@st.cache_data(show_spinner=False)
def build_text_features(categories: List[str], processor: CLIPProcessor, model: CLIPModel, device: torch.device):
    prompts_per_cat: Dict[str, List[str]] = {}
    for raw in categories:
        raw = raw.strip()
        if not raw:
            continue
        parts = [p.strip() for p in raw.split("|")]
        fr = parts[0]
        en = parts[1] if len(parts) > 1 else None
        texts = [fr, f"une photo de {fr}"]
        if en and en.lower() != fr.lower():
            texts += [en, f"a photo of {en}"]
        prompts_per_cat[raw] = texts

    flat_texts = [t for ts in prompts_per_cat.values() for t in ts]
    inputs = processor(text=flat_texts, padding=True, return_tensors="pt")
    for k in inputs:
        inputs[k] = inputs[k].to(model.device)
    with torch.no_grad():
        text_feats_all = model.get_text_features(**inputs)
        text_feats_all = text_feats_all / text_feats_all.norm(p=2, dim=-1, keepdim=True)

    text_features = []
    cursor = 0
    for cat, texts in prompts_per_cat.items():
        n = len(texts)
        feats = text_feats_all[cursor:cursor+n].mean(dim=0)
        feats = feats / feats.norm(p=2)
        text_features.append(feats)
        cursor += n

    text_features = torch.stack(text_features, dim=0)
    return list(prompts_per_cat.keys()), text_features

@torch.inference_mode()
def predict(image: Image.Image, processor: CLIPProcessor, model: CLIPModel, text_features: torch.Tensor, top_k: int = 3):
    inputs = processor(images=image, return_tensors="pt")
    for k in inputs:
        inputs[k] = inputs[k].to(model.device)
    image_features = model.get_image_features(**inputs)
    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)

    sims = (image_features @ text_features.T).squeeze(0)
    probs = torch.softmax(sims, dim=0)

    topk = min(top_k, probs.shape[0])
    values, indices = torch.topk(probs, k=topk)
    return indices.cpu().numpy(), values.cpu().numpy(), probs.cpu().numpy()

st.title("📷 Classifieur d’images – CLIP (sans API)")
st.caption("Upload des photos • Choix des catégories • Prédictions locales")

with st.expander("⚙️ Paramètres", expanded=True):
    default_cats = (
        "rénovation de gouttière | gutter renovation\n"
        "réparation de gouttière | gutter repair\n"
        "abattage d’arbres | tree felling\n"
        "débroussaillage | brush clearing\n"
        "taille de haies | hedge trimming\n"
        "pose de clôture | fence installation\n"
        "réparation de toiture | roof repair\n"
        "nettoyage de façade | facade cleaning\n"
        "terrassement | earthworks\n"
        "élagage | tree pruning"
    )
    cats_text = st.text_area(
        "Catégories (une par ligne, format ‘fr | en’ facultatif)",
        value=default_cats,
        height=200,
    )
    top_k = st.slider("Top‑K à afficher", 1, 5, 3)
    device_choice = st.selectbox("Appareil (device)", ["cpu", "cuda" if torch.cuda.is_available() else "cpu"], index=0)

model, processor, device = load_model(device=device_choice)

categories_raw = [l for l in cats_text.splitlines() if l.strip()]
label_keys, text_features = build_text_features(categories_raw, processor, model, device)

uploaded = st.file_uploader("Sélectionne une ou plusieurs images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

if uploaded:
    cols = st.columns(2)
    for i, file in enumerate(uploaded):
        img = Image.open(file).convert("RGB")
        idx, confs, all_probs = predict(img, processor, model, text_features, top_k=top_k)

        with cols[i % 2]:
            st.image(img, caption=file.name, use_column_width=True)
            st.markdown("### Résultats")
            for rank, (j, p) in enumerate(zip(idx, confs), start=1):
                st.write(f"{rank}. **{label_keys[int(j)]}** — confiance ≈ {float(p)*100:.1f}%")
            with st.expander("Voir toutes les probabilités"):
                import pandas as pd
                df = pd.DataFrame({
                    "catégorie": label_keys,
                    "confiance": [float(x) for x in all_probs]
                }).sort_values("confiance", ascending=False)
                st.dataframe(df, use_container_width=True)
else:
    st.info("💡 Charge une image pour lancer l’analyse.")

st.markdown("---")
st.caption("Fonctionne hors API. La première exécution télécharge les poids (~400 Mo).")
