# CLIP Photo Classifier (sans API)

Application Streamlit pour classifier des photos (ex. travaux extérieurs) en local à l’aide de CLIP. **Aucune clé d’API requise.**

## 🚀 Démarrage

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

La première exécution télécharge les poids du modèle (~400 Mo).

## 🧪 Utilisation
- Saisis tes catégories dans la zone de texte (format `fr | en` possible pour variantes).
- Uploade une ou plusieurs images.
- Lis les prédictions (Top‑K + tableau de probabilités).

## ⚠️ Limitations
- CLIP est surtout entraîné sur de l’anglais : fournir des variantes EN aide.
- Les catégories très spécifiques ou visuellement proches peuvent être confondues.
