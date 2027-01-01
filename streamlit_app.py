import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib.pyplot as plt
import rasterio
import streamlit as st

BANDS = ['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12']
import os
NAMES = ['🌾 Barley', '🌾 Wheat', '🌼 Rapeseed', '🌽 Corn', '🍎 Orchards',
         '🌿 Permanent meadow', '🌱 Temporary meadow']
PLAIN = [n.split(' ', 1)[1] for n in NAMES]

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


def true_color(img):  # bands: 0=B2, 1=B3, 2=B4, 6=B8
    return np.clip(img[[2, 1, 0]].transpose(1, 2, 0) * 3.5, 0, 1)

def false_color(img):  # near infrared shown in red: vegetation looks red
    return np.clip(img[[6, 2, 1]].transpose(1, 2, 0) * 2.2, 0, 1)

def show(fig):
    st.pyplot(fig)
    plt.close(fig)

def barh(labels, values, title, colors="#2e7d32"):
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(labels) + 1))
    bars = ax.barh(labels[::-1], values[::-1], color=colors)
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_xlim(0, max(values) * 1.18)
    ax.set_title(title)
    plt.tight_layout()
    show(fig)

def classify(x):
    model, mean, std = load()
    ndvi = (x[:, 6] - x[:, 2]) / (x[:, 6] + x[:, 2] + 1e-6)
    ndwi = (x[:, 1] - x[:, 6]) / (x[:, 1] + x[:, 6] + 1e-6)
    z = ((np.concatenate([x, ndvi[:, None]], axis=1) - mean) / std).astype(np.float32)
    with torch.no_grad():
        p = model(torch.tensor(z[None])).softmax(1)[0].numpy()
    best = int(p.argmax())

    st.subheader("Result")
    a, b, c = st.columns(3)
    a.metric("Predicted crop", NAMES[best])
    b.metric("Probability", f"{p[best]:.0%}")
    c.metric("Highest NDVI", f"{ndvi.max():.2f}")
    if p[best] < 0.6:
        st.warning("The model is not sure. Please check this field.")
    order = p.argsort()[::-1]
    barh([PLAIN[i] for i in order], [float(p[i]) for i in order], "Probability of each crop")

    st.subheader("Vegetation and water indices")
    st.line_chart(pd.DataFrame({"NDVI (vegetation)": ndvi, "NDWI (water)": ndwi}),
                  x_label="Observation", y_label="Index")

    st.subheader("Spectral bands over time")
    chosen = st.multiselect("Bands to display", BANDS, default=["B2", "B4", "B8", "B11"])
    if chosen:
        st.line_chart(pd.DataFrame(x, columns=BANDS)[chosen],
                      x_label="Observation", y_label="Reflectance")

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        im = ax.imshow(x.T, aspect="auto", cmap="viridis")
        ax.set_yticks(range(10), BANDS)
        ax.set_xlabel("Observation")
        ax.set_title("Heatmap of the time series")
        fig.colorbar(im)
        show(fig)
    with right:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        ax.plot(BANDS, x.mean(0), marker="o", color="#2e7d32")
        ax.set_title("Average spectral signature")
        ax.set_ylabel("Reflectance")
        show(fig)

    st.subheader("Average colour of the field over time")
    st.caption("Built from the field averages: one stripe per observation.")
    st.image(true_color(np.repeat(x.T[:, None, :], 6, axis=1)), width="stretch")
    st.download_button("Download this time series (CSV)",
                       pd.DataFrame(x, columns=BANDS).to_csv(index=False), "field.csv")

st.set_page_config(page_title="CropSat", page_icon="🛰️", layout="wide")
st.title("🛰️ CropSat")
st.markdown("#### Crop classification from Sentinel-2 satellite time series\n"
            "Boutaba Lina · Group 03 · ENSSEA")
st.sidebar.header("How it works")
st.sidebar.markdown("1. Upload one field (images or CSV)\n2. The app builds a series of "
                    "45 observations\n3. A 1D CNN predicts the crop")
st.sidebar.header("The 7 crops")
st.sidebar.markdown("\n".join(f"- {n}" for n in NAMES))
st.sidebar.warning("Trained in Brittany (France), 2017. Do not use for real "
                   "decisions without human checks.")

tab_img, tab_csv, tab_about = st.tabs(["🛰️ Satellite images", "📄 CSV file", "📊 About the model"])

with tab_img:
    files = st.file_uploader("At least 10 GeoTIFF images of the same field",
                             type=["tif", "tiff"], accept_multiple_files=True)
    offset = st.checkbox("Images still have the +1000 offset")
    if files and len(files) < 10:
        st.info("Please add at least 10 images from different dates.")
    elif files:
        rows, photos = [], []
        for f in sorted(files, key=lambda f: f.name):
            with rasterio.MemoryFile(f.getvalue()) as mem, mem.open() as src:
                img = src.read().astype(np.float32)
            if img.shape[0] != 10:
                st.error(f"{f.name}: 10 bands are required.")
                st.stop()
            valid = (img > 0).all(axis=0)
            if valid.any():
                img = (img - (1000 if offset else 0)) * 1e-4 * valid
                rows.append(img[:, valid].mean(axis=1))
                photos.append((f.name.rsplit(".", 1)[0], img))
        if rows:
            st.subheader("Your field seen from space")
            view = st.radio("View", ["True colour", "False colour (vegetation in red)"],
                            horizontal=True)
            render = true_color if view == "True colour" else false_color
            cols = st.columns(4)
            for k, (date, img) in enumerate(photos):
                cols[k % 4].image(render(img), caption=date, width="stretch")
            idx = np.linspace(0, len(rows) - 1, 45).round().astype(int)
            classify(np.array(rows, dtype=np.float32)[idx])
        else:
            st.error("No valid pixel found.")
    elif os.path.exists("field_example.png"):
        st.image("field_example.png", width="stretch",
                 caption="Example: one corn field in 2017 (Copernicus Sentinel-2 data)")

with tab_csv:
    f = st.file_uploader("One field: 45 rows, columns B2 to B12", type="csv")
    if f:
        df = pd.read_csv(f)
        if not set(BANDS) <= set(df.columns) or len(df) != 45:
            st.error("45 rows are required, with columns: " + ", ".join(BANDS))
        elif df[BANDS].isna().any().any():
            st.error("The file has missing values.")
        else:
            classify(df[BANDS].values.astype(np.float32))

with tab_about:
    st.write("Test zone never used for training (2,000 fields). Mean of 5 random seeds.")
    left, right = st.columns(2)
    with left:
        barh(["Transformer", "1D CNN (used here)", "LSTM", "Random Forest"],
             [0.707, 0.701, 0.663, 0.584], "Macro F1 on the test zone")
        barh(["Full model", "Without NDVI", "Without red edge/SWIR", "Dates shuffled"],
             [0.721, 0.727, 0.672, 0.652], "CNN ablations (validation)", "#1565c0")
    with right:
        crops = ["Corn", "Rapeseed", "Wheat", "Barley", "Temp. meadows", "Perm. meadows", "Orchards"]
        barh(crops, [0.963, 0.948, 0.922, 0.823, 0.667, 0.530, 0.122], "F1 by crop (seed 0)")
        barh(["Temp. meadows", "Corn", "Perm. meadows", "Wheat", "Barley", "Rapeseed", "Orchards"],
             [4097, 3751, 3453, 2121, 1143, 374, 61], "Training fields per crop", "#8d6e63")
    if os.path.exists("confusion_matrix.png"):
        st.image("confusion_matrix.png", caption="Confusion matrix (1D CNN, seed 0)", width=650)
