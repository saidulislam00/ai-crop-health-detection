import streamlit as st
import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
from PIL import Image

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="কৃষক বন্ধু AI",
    page_icon="🌱",
    layout="centered"
)

# -------------------------------------------------
# LOAD MODEL (CropNet Cassava)
# -------------------------------------------------
@st.cache_resource
def load_model():
    return hub.KerasLayer(
        "https://tfhub.dev/google/cropnet/classifier/cassava_disease_V1/2",
        trainable=False
    )

model = load_model()

# -------------------------------------------------
# LABELS & ADVICE (BENGALI)
# -------------------------------------------------
LABELS_BN = {
    0: "ব্যাকটেরিয়াল ব্লাইট (Bacterial Blight)",
    1: "ব্রাউন স্ট্রিক ডিজিজ (Brown Streak Disease)",
    2: "গ্রিন মাইট (Green Mite)",
    3: "মোজাইক ভাইরাস (Mosaic Disease)",
    4: "সুস্থ গাছ (Healthy)",
    5: "অনির্দিষ্ট / পরিষ্কার নয় (Uncertain)"
}

ADVICE_BN = {
    0: "আক্রান্ত পাতা সংগ্রহ করে পুড়িয়ে ফেলুন। কৃষি কর্মকর্তার পরামর্শে কপার যুক্ত ছত্রাকনাশক ব্যবহার করুন।",
    1: "গাছ তুলে ফেলুন এবং পরবর্তী মৌসুমে নতুন সুস্থ চারা ব্যবহার করুন।",
    2: "আক্রান্ত গাছে সাবান পানি বা নিম তেল স্প্রে করুন।",
    3: "রোগাক্রান্ত গাছ দ্রুত বাগান থেকে সরিয়ে ফেলুন যাতে অন্য গাছে না ছড়ায়।",
    4: "আপনার গাছটি সুস্থ আছে। সঠিক পানি ও সারের ব্যবহার বজায় রাখুন।",
    5: "ছবিটি পরিষ্কার নয় বা এটি ফসলের পাতা নাও হতে পারে। অনুগ্রহ করে আবার চেষ্টা করুন।"
}

# -------------------------------------------------
# UI HEADER
# -------------------------------------------------
st.markdown(
    "<h1 style='text-align:center;color:#2E7D32;'>🌱 কৃষক বন্ধু AI</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align:center;'>পাতার ছবি আপলোড করুন এবং AI-ভিত্তিক পরামর্শ নিন</p>",
    unsafe_allow_html=True
)

# -------------------------------------------------
# IMAGE UPLOAD
# -------------------------------------------------
uploaded_file = st.file_uploader(
    "একটি পাতার ছবি নির্বাচন করুন (JPG, PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # -------------------------------------------------
    # IMAGE PROCESSING (CRITICAL FIX)
    # -------------------------------------------------
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="আপলোড করা ছবি", use_container_width=True)

    # CropNet expects: uint8, 0–255, (1,224,224,3)
    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized, dtype=np.float32)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    # -------------------------------------------------
    # INFERENCE (FINAL FIX)
    # -------------------------------------------------
    with st.spinner("AI বিশ্লেষণ করছে..."):
        try:
            logits = model(img_array, training=False)
    
            # Convert logits → probabilities
            probs = tf.nn.softmax(logits, axis=-1).numpy().squeeze()
    
            result_index = int(np.argmax(probs))
            confidence = float(probs[result_index])
    
            # entropy gate
            entropy = -np.sum(probs * np.log(probs + 1e-8))
    
        except Exception as e:
            st.error(f"ভবিষ্যদ্বাণী করতে ত্রুটি হয়েছে: {e}")
            st.stop()
    
    st.divider()

    # -------------------------------------------------
    # DECISION LOGIC (FIXED)
    # -------------------------------------------------
    MAX_ENTROPY = np.log(5)  # ≈ 1.61
    CONFIDENCE_THRESHOLD = 0.25
    ENTROPY_THRESHOLD = 1.50
    
    if confidence < CONFIDENCE_THRESHOLD and entropy > ENTROPY_THRESHOLD:
        st.warning(
            "⚠️ **AI নিশ্চিত হতে পারছে না।** "
            "এটি কি পরিষ্কারভাবে ফসলের পাতার ছবি? "
            "অনুগ্রহ করে ভালো আলোতে আবার চেষ্টা করুন।"
        )
    else:
        disease_name = LABELS_BN[result_index]
        advice_text = ADVICE_BN[result_index]
    
        col1, col2 = st.columns(2)
        with col1:
            st.metric("অবস্থা", disease_name)
        with col2:
            st.metric("নিশ্চয়তা", f"{confidence * 100:.1f}%")
    
        st.subheader("💡 পরামর্শ:")
        if result_index == 4:
            st.success(advice_text)
        else:
            st.error(advice_text)
    

# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown("---")
st.caption(
    "⚠️ সতর্কতা: এটি একটি পরীক্ষামূলক AI সিস্টেম। "
    "চূড়ান্ত সিদ্ধান্তের জন্য স্থানীয় কৃষি বিশেষজ্ঞের পরামর্শ নিন।"
)
