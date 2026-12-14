import sys
from pathlib import Path
import numpy as np
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from data import get_transforms  # noqa: E402
from evaluate import load_model  # noqa: E402

OUT = ROOT / "outputs"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(page_title="Malaria cell classifier", page_icon="", layout="wide")


# Fonctions utilitaires
@st.cache_resource(show_spinner="Loading model...")
def get_model(run):
    model, args = load_model(OUT / "checkpoints" / f"{run}.pt", DEVICE)
    return model, args


def tuned_threshold(run):
    """Seuil regle sur la validation (sauvegarde par evaluate.py), sinon 0.5."""
    path = OUT / "predictions" / f"{run}_test.npz"
    if path.exists():
        return float(np.load(path)["thr_tuned"]), True
    return 0.5, False


def preprocess(img, image_size):
    tf = get_transforms(image_size, train=False)
    return tf(image=np.array(img))["image"].unsqueeze(0).to(DEVICE)


def predict_proba(model, x):
    with torch.no_grad():
        return float(torch.sigmoid(model(x).squeeze(1)).item())


def gradcam_overlay(model, arch, x):
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from gradcam import compute_cam, denormalize, get_target_layer

    layer = get_target_layer(model, arch)
    cam = compute_cam(model, x, layer)[0]
    return show_cam_on_image(denormalize(x[0]), cam, use_rgb=True)


# Interface
st.title("Malaria cell classifier")
st.caption("Upload a single blood-cell image and check whether it looks parasitized. "
           "Research prototype, not a medical device.")

runs = sorted(p.stem for p in (OUT / "checkpoints").glob("*.pt"))
if not runs:
    st.error("No checkpoint found in outputs/checkpoints/. Train a model first.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    default = [r for r in runs if r.startswith("custom_scratch_seed0")][:1] or runs[:1]
    selected = st.multiselect("Model(s)", runs, default=default)
    threshold_mode = st.radio(
        "Decision threshold",
        ["Tuned on validation (95% sensitivity target)", "Default 0.5", "Manual"])
    manual_thr = st.slider("Manual threshold", 0.01, 0.99, 0.50, 0.01,
                           disabled=(threshold_mode != "Manual"))
    show_cam = st.checkbox("Show Grad-CAM", value=True)
    st.caption(f"Device: {DEVICE}")

st.info("The models were trained on **single-cell crops** (NIH dataset, about 100-150 px). "
        "A full blood-smear image will not give meaningful results.")

uploaded = st.file_uploader("Cell image", type=["png", "jpg", "jpeg"])

if uploaded is None:
    st.stop()
if not selected:
    st.warning("Select at least one model in the sidebar.")
    st.stop()

img = Image.open(uploaded).convert("RGB")

# on oublie les resultats precedents si l'image change
if st.session_state.get("last_file") != uploaded.name:
    st.session_state["last_file"] = uploaded.name
    st.session_state["predicted"] = False

col_img, col_res = st.columns([1, 3])
with col_img:
    st.image(img, caption=f"{uploaded.name} ({img.width}x{img.height})", width=250)
    if st.button("Predict", type="primary"):
        st.session_state["predicted"] = True

if not st.session_state.get("predicted"):
    st.stop()

rows, cams = [], {}
for run in selected:
    model, args = get_model(run)
    x = preprocess(img, args["image_size"])
    prob = predict_proba(model, x)

    if threshold_mode == "Default 0.5":
        thr = 0.5
    elif threshold_mode == "Manual":
        thr = manual_thr
    else:
        thr, found = tuned_threshold(run)
        if not found:
            st.warning(f"{run}: no tuned threshold found (run evaluate.py first), using 0.5.")

    rows.append({"model": run, "P(infected)": f"{prob:.3f}", "threshold": f"{thr:.3f}",
                 "decision": "Parasitized" if prob >= thr else "Uninfected"})

    if show_cam:
        try:
            cams[run] = gradcam_overlay(model, args["model"], x)
        except Exception as e:  # on ne bloque pas la prediction si Grad-CAM echoue
            st.warning(f"Grad-CAM failed for {run}: {e}")

with col_res:
    for r in rows:
        if r["decision"] == "Parasitized":
            st.error(f"**{r['model']}**: Parasitized (P = {r['P(infected)']}, threshold {r['threshold']})")
        else:
            st.success(f"**{r['model']}**: Uninfected (P = {r['P(infected)']}, threshold {r['threshold']})")
    if len(rows) > 1:
        st.table(rows)

if cams:
    st.subheader("Grad-CAM (evidence for 'parasitized')")
    st.caption("Warm colors = regions that push the model toward 'parasitized'.")
    cols = st.columns(len(cams))
    for col, (run, overlay) in zip(cols, cams.items()):
        col.image(overlay, caption=run, width=250)