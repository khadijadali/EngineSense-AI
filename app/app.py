import joblib, keras, numpy as np, pandas as pd, streamlit as st

st.title("EngineSense AI – Predictive Maintenance & Anomaly Detection")
model = keras.models.load_model("model.keras")
meta = joblib.load("meta.joblib")
cols = ["unit", "cycle"] + [f"set{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]

file = st.file_uploader("Fichier capteurs au format C-MAPSS (.txt)", type="txt")
if file:
    df = pd.read_csv(file, sep=r"\s+", header=None, names=cols)
    unit = st.selectbox("Moteur", df.unit.unique())
    g, W = df[df.unit == unit], meta["W"]
    if len(g) < W:
        st.warning(f"Il faut au moins {W} cycles pour ce moteur.")
    else:
        v = meta["scaler"].transform(g[meta["feats"]]).astype("float32")
        x = np.stack([v[i - W:i] for i in range(W, len(v) + 1)])
        score = np.mean((x - model.predict(x, verbose=0)) ** 2, axis=(1, 2))
        st.line_chart(pd.DataFrame({"erreur": score, "seuil": meta["tau"]}, index=g.cycle.values[W - 1:]))
        if score[-1] > meta["tau"]:
            st.error("Anomalie : maintenance à prévoir.")
        else:
            st.success("Fonctionnement normal.")
