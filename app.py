"""Streamlit interface for the three-crop PlantVillage model."""
import json
from io import BytesIO

import streamlit as st
from PIL import Image
from leaf import ROOT, display, load, predict

st.set_page_config(page_title="Leaf check", page_icon="🌿", layout="centered")
st.markdown("""<style>
.block-container {padding-top: 3rem; max-width: 900px}
h1 {letter-spacing:-.045em; color:#174630}
[data-testid="stMetricValue"] {color:#19603f}
</style>""", unsafe_allow_html=True)
st.caption("PLANTVILLAGE   /   IMAGE CLASSIFICATION")
st.title("Leaf check")
st.write("Choose a crop and upload a clear photo of one leaf. Use natural light and a plain background.")
bundle = st.cache_resource(load)()
crop = st.radio("Crop", ["Tomato", "Potato", "Bell pepper"], horizontal=True)
uploaded = st.file_uploader("Leaf photograph", type=["jpg","jpeg","png"],
                            help="JPEG or PNG up to 8 MB and 16 megapixels.")
if uploaded is not None:
    try:
        if uploaded.size > 8 * 1024**2:
            raise ValueError("Please choose a file under 8 MB.")
        image = Image.open(BytesIO(uploaded.getvalue()))
        if image.format not in {"JPEG","PNG"}:
            raise ValueError("Only JPEG and PNG files are supported.")
        with st.spinner("Checking the leaf…"):
            label, confidence, overlay = predict(bundle, image)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        st.error(str(exc) if isinstance(exc, ValueError) else "Could not read this photo. Try another JPEG or PNG.")
    else:
        from PIL import ImageOps
        name = display(label)
        left, right = st.columns(2)
        left.image(ImageOps.exif_transpose(image).convert("RGB").resize(overlay.size), caption="Model input", width="stretch")
        right.image(overlay, caption="Grad-CAM · orange indicates influential areas", width="stretch")
        if not name.startswith(crop + " "):
            st.warning("The model suggests a different crop. Check your selection and try another leaf photo.")
        elif confidence < bundle[3]:
            st.warning("Uncertain match. Try a clearer image or ask an agricultural adviser.")
        else:
            st.subheader("Closest match · " + name[len(crop):].strip().capitalize())
            if label.endswith("healthy"):
                st.write("This image resembles the healthy examples. If symptoms persist, ask an agricultural adviser to inspect the plant.")
            else:
                st.write("Photograph other affected leaves and the whole plant. Ask a local agricultural adviser to confirm the cause before choosing treatment.")
        st.metric("Top model score", f"{confidence:.1%}")
        st.caption("This score is not a calibrated probability. The heatmap shows model attention and cannot establish lesion boundaries.")

st.divider()
st.write("**Screening only.** The model always picks from 15 classes. Unrelated images, other crops and field backgrounds can produce confident errors.")
with st.expander("Model performance and supported conditions"):
    m = json.loads((ROOT / "results/metrics.json").read_text())
    a, b, c = st.columns(3)
    a.metric("Test images", f"{m['test']:,}")
    b.metric("Accuracy", f"{m['cnn']['accuracy']:.2%}")
    c.metric("Macro F1", f"{m['cnn']['macro avg']['f1-score']:.3f}")
    st.caption("Held-out Kaggle PlantVillage images, including low scores. Field accuracy is unknown.")
    st.table([{"Condition":display(k), "Test images":int(m["cnn"][k]["support"]),
               "Recall":f"{m['cnn'][k]['recall']:.1%}"} for k in bundle[2] if display(k).startswith(crop+" ")])
    st.markdown("[Training data](https://www.kaggle.com/datasets/emmarex/plantdisease) · [Source and evaluation](https://github.com/seshasai7d7-source/Automated-Plant-Disease-Detection-Using-Deep-Learning-and-Cloud-Deployment)")
st.caption("Photos are processed on the server. This app does not save uploads to disk.")

