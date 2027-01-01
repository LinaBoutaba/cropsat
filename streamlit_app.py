import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib.pyplot as plt
import rasterio
import streamlit as st

BANDS = ['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12']
NAMES = ['🌾 Orge', '🌾 Blé', '🌼 Colza', '🌽 Maïs', '🍎 Vergers',
         '🌿 Prairie permanente', '🌱 Prairie temporaire']

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 5, padding=2),
                                 nn.BatchNorm1d(o), nn.ReLU(), nn.Dropout(0.3))
        self.body = nn.Sequential(block(11, 64), block(64, 64), block(64, 128))
        self.head = nn.Linear(128, 7)
    def forward(self, x):
        return self.head(self.body(x.transpose(1, 2)).mean(-1))

@st.cache_resource
def load():
    model = CNN()
    model.load_state_dict(torch.load("final_CNN_0.pt", map_location="cpu"))
    model.eval()
    s = np.load("final_scaler.npz")
    return model, s["mean"], s["std"]

def classify(x):
    model, mean, std = load()
    ndvi = (x[:, 6] - x[:, 2]) / (x[:, 6] + x[:, 2] + 1e-6)
    z = ((np.concatenate([x, ndvi[:, None]], axis=1) - mean) / std).astype(np.float32)
    with torch.no_grad():
        p = model(torch.tensor(z[None])).softmax(1)[0].numpy()
    best = int(p.argmax())
    st.success(f"Culture prédite : **{NAMES[best]}** ({p[best]:.0%})")
    if p[best] < 0.6:
        st.warning("Le modèle hésite : à vérifier.")
    for i in p.argsort()[::-1][:4]:
        st.progress(float(p[i]), text=f"{NAMES[i]} : {p[i]:.0%}")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(ndvi, marker="o")
    ax.set_title("Végétation (NDVI)")
    ax.set_xlabel("Observation")
    st.pyplot(fig)
    plt.close(fig)

st.set_page_config(page_title="CropSat", page_icon="🛰️")
st.title("🛰️ CropSat")
st.write("Reconnaître une culture à partir de sa série temporelle Sentinel-2.  \n"
         "Boutaba Lina · Groupe 03 · ENSSEA")
tab_csv, tab_img = st.tabs(["📄 Fichier CSV", "🛰️ Images satellites"])

with tab_csv:
    f = st.file_uploader("Un champ : 45 lignes, colonnes B2 à B12", type="csv")
    if f:
        df = pd.read_csv(f)
        if not set(BANDS) <= set(df.columns) or len(df) != 45:
            st.error("Il faut 45 lignes et les colonnes : " + ", ".join(BANDS))
        elif df[BANDS].isna().any().any():
            st.error("Le fichier contient des valeurs manquantes.")
        else:
            classify(df[BANDS].values.astype(np.float32))

with tab_img:
    files = st.file_uploader("Au moins 10 images GeoTIFF du même champ",
                             type=["tif", "tiff"], accept_multiple_files=True)
    offset = st.checkbox("Images avec décalage de 1000 non corrigé")
    if files and len(files) < 10:
        st.info("Ajoutez au moins 10 images de dates différentes.")
    elif files:
        rows = []
        for f in sorted(files, key=lambda f: f.name):
            with rasterio.MemoryFile(f.getvalue()) as mem, mem.open() as src:
                img = src.read().astype(np.float32)
            if img.shape[0] != 10:
                st.error(f"{f.name} : il faut 10 bandes.")
                st.stop()
            pixels = img[:, (img > 0).all(axis=0)]
            if pixels.shape[1]:
                values = pixels.mean(axis=1) - (1000 if offset else 0)
                rows.append(values * 1e-4)
        if rows:
            idx = np.linspace(0, len(rows) - 1, 45).round().astype(int)
            classify(np.array(rows, dtype=np.float32)[idx])
        else:
            st.error("Aucun pixel valide.")

st.caption("Modèle entraîné en Bretagne (2017), 7 cultures. Vergers et prairies "
           "sont souvent confondus. Ne pas décider sans vérification humaine.")
