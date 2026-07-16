import streamlit as st
import numpy as np
import cv2
import pandas as pd
import plotly.express as px

from tensorflow.keras.models import load_model
from streamlit_drawable_canvas import st_canvas

# -------------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------------

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------------
# LOAD MODEL
# -------------------------------------------------------

@st.cache_resource
def get_model():
    return load_model("digit_model-1.keras", compile=False)

model = get_model()

# -------------------------------------------------------
# CUSTOM CSS
# -------------------------------------------------------

st.markdown("""
<style>

/* Main App */

.stApp{

background: linear-gradient(
135deg,
#FFFDF8,
#F8FAFF,
#EEF6FF
);

}

/* Padding */

.block-container{

padding-top:2rem;
padding-left:3rem;
padding-right:3rem;

}

/* Remove Streamlit Header */

header{
visibility:hidden;
}

/* Card */

.custom-card{

background:white;

padding:30px;

border-radius:20px;

box-shadow:0px 6px 20px rgba(0,0,0,0.08);

margin-bottom:25px;

}

/* Hero */

.hero{

background:white;

padding:35px;

border-radius:25px;

box-shadow:0px 10px 25px rgba(0,0,0,.08);

text-align:center;

margin-bottom:25px;

}

.hero h1{

color:#1F2937;

font-size:48px;

margin-bottom:10px;

}

.hero p{

font-size:20px;

color:#6B7280;

}

/* Prediction Card */

.prediction{

background:linear-gradient(
135deg,
#89CFF0,
#C9E4FF
);

padding:35px;

border-radius:20px;

text-align:center;

box-shadow:0px 10px 25px rgba(0,0,0,.08);

}

.prediction h1{

font-size:80px;

color:#1E3A8A;

margin-bottom:0;

}

.prediction h3{

color:#374151;

}

/* Button */

.stButton>button{

width:100%;

background:#4F8EF7;

color:white;

border:none;

padding:14px;

font-size:20px;

font-weight:bold;

border-radius:12px;

transition:.3s;

}

.stButton>button:hover{

background:#2563EB;

transform:scale(1.02);

}

/* Sidebar */

section[data-testid="stSidebar"]{

background:#F9FAFB;

}

section[data-testid="stSidebar"] *{

color:#374151;

}

</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------
# HERO SECTION
# -------------------------------------------------------

st.markdown("""

<div class="hero">

<h1>✍️ Handwritten Digit Recognition</h1>

<p>

Draw any digit between <b>0 - 9</b> and let our Deep Learning model
predict it instantly.

</p>

</div>

""", unsafe_allow_html=True)

# -------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------

with st.sidebar:

    st.title("🤖 About Project")

    st.write("""

This project uses a Deep Learning model trained on the MNIST dataset.

### Features

✅ Draw Digits

✅ AI Prediction

✅ Confidence Score

✅ Probability Chart

✅ Image Processing

""")

    st.success("Framework : TensorFlow")

    st.success("Frontend : Streamlit")

    st.success("Dataset : MNIST")

    st.divider()

    st.info(
        "Draw clearly for the highest accuracy."
    )

# ==========================================================
# IMAGE PREPROCESSING FUNCTIONS
# ==========================================================

def preprocess_canvas(img_rgba):
    """
    Convert canvas image into a 28x28 grayscale image
    suitable for the trained model.
    """

    # Convert to uint8
    if img_rgba.max() <= 1.0:
        img = (img_rgba * 255).astype(np.uint8)
    else:
        img = img_rgba.astype(np.uint8)

    # Remove alpha channel
    if img.shape[2] == 4:
        alpha = img[:, :, 3] / 255.0

        for c in range(3):
            img[:, :, c] = (
                img[:, :, c] * alpha
            ).astype(np.uint8)

        rgb = img[:, :, :3]

    else:
        rgb = img[:, :, :3]

    # Convert to grayscale
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)

    # Invert if background is white
    if gray.mean() > 127:
        gray = 255 - gray

    # Threshold
    _, thresh = cv2.threshold(
        gray,
        50,
        255,
        cv2.THRESH_BINARY
    )

    # Locate digit
    coords = cv2.findNonZero(thresh)

    if coords is None:
        return np.zeros((28, 28), dtype=np.float32)

    x, y, w, h = cv2.boundingRect(coords)

    padding = int(max(w, h) * 0.15)

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)

    x2 = min(thresh.shape[1], x + w + padding)
    y2 = min(thresh.shape[0], y + h + padding)

    crop = thresh[y1:y2, x1:x2]

    h_crop, w_crop = crop.shape

    if h_crop > w_crop:

        new_h = 20
        new_w = int(w_crop / h_crop * 20)

    else:

        new_w = 20
        new_h = int(h_crop / w_crop * 20)

    new_h = max(new_h, 1)
    new_w = max(new_w, 1)

    resized = cv2.resize(
        crop,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros((28, 28), dtype=np.uint8)

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = resized

    canvas = cv2.GaussianBlur(canvas, (3, 3), 0)

    canvas = canvas.astype(np.float32) / 255.0

    return canvas


# ==========================================================
# CHECK IF USER HAS DRAWN ANYTHING
# ==========================================================

def is_canvas_empty(image):

    if image is None:
        return True

    if image.max() <= 1:
        arr = (image * 255).astype(np.uint8)
    else:
        arr = image.astype(np.uint8)

    if arr.shape[2] == 4:
        if np.all(arr[:, :, 3] == 0):
            return True

    return arr[:, :, :3].max() < 10


# ==========================================================
# PREPARE INPUT FOR MODEL
# ==========================================================

def prepare_input(img28):

    shape = model.input_shape

    if len(shape) == 2:
        x = img28.reshape(1, 784)

    elif len(shape) == 3:
        x = img28.reshape(1, 28, 28)

    else:
        x = img28.reshape(1, 28, 28, 1)

    return x.astype(np.float32)


# ==========================================================
# PREDICT DIGIT
# ==========================================================

def predict_digit(img28):

    x = prepare_input(img28)

    prediction = model.predict(
        x,
        verbose=0
    )[0]

    digit = np.argmax(prediction)

    confidence = prediction[digit]

    return digit, confidence, prediction


# ==========================================================
# CREATE PROBABILITY DATAFRAME
# ==========================================================

def create_probability_df(probabilities):

    df = pd.DataFrame({
        "Digit": list(range(10)),
        "Probability": probabilities
    })

    return df


# ==========================================================
# PLOTLY BAR CHART
# ==========================================================

def probability_chart(df):

    fig = px.bar(

        df,

        x="Digit",

        y="Probability",

        text="Probability",

        color="Probability",

        color_continuous_scale="Blues"

    )

    fig.update_layout(

        title="Prediction Confidence",

        height=420,

        plot_bgcolor="white",

        paper_bgcolor="white",

        font=dict(size=15),

        margin=dict(
            l=20,
            r=20,
            t=60,
            b=20
        )

    )

    fig.update_traces(

        texttemplate="%{text:.2f}",

        textposition="outside"

    )

    return fig

# ==========================================================
# MAIN DASHBOARD
# ==========================================================

left_col, right_col = st.columns([1.2, 1], gap="large")

# ==========================================================
# LEFT SIDE
# ==========================================================

with left_col:

    with st.container(border=True):
        st.markdown(
        "<h2 style='text-align:center;color:#2563EB;'>✍️ Draw a Digit</h2>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<p style='text-align:center;color:#6B7280;'>Draw a number from <b>0-9</b> inside the canvas.</p>",
        unsafe_allow_html=True,
    )

    canvas_result = st_canvas(

        fill_color="rgba(255,255,255,0)",

        stroke_width=18,

        stroke_color="#000000",

        background_color="#FFFFFF",

        width=420,

        height=420,

        drawing_mode="freedraw",

        key="canvas",

        update_streamlit=True
    )

    st.write("")

    recognize = st.button(
        "🔍 Recognize Digit",
        use_container_width=True
    )

# ==========================================================
# RIGHT SIDE
# ==========================================================

with right_col:

    st.markdown("""
    <div class="custom-card">

    <h2 style="text-align:center;color:#2563EB;">
        🎯 Prediction Result
    </h2>

    <p style="text-align:center;color:gray;">
        Draw a digit and click
        <b>Recognize Digit</b>.
    </p>

    </div>
    """, unsafe_allow_html=True)

    prediction_card = st.empty()

    confidence_card = st.empty()

    processed_image = st.empty()

    top_predictions = st.empty()

# ==========================================================
# PLACEHOLDERS BELOW
# ==========================================================

st.write("")

chart_placeholder = st.empty()

st.write("")

tips = st.container()

with tips:

    st.markdown("""
    <div class="custom-card">

    <h3 style="color:#2563EB;">
    💡 Tips for Better Accuracy
    </h3>

    ✔ Draw only one digit.

    <br><br>

    ✔ Keep the digit in the center.

    <br><br>

    ✔ Write clearly using thick strokes.

    <br><br>

    ✔ Avoid overlapping digits.

    </div>
    """, unsafe_allow_html=True)

# ==========================================================
# PREDICTION LOGIC
# ==========================================================

if recognize:

    image = canvas_result.image_data

    if is_canvas_empty(image):

        st.warning("⚠ Please draw a digit before clicking Recognize.")

    else:

        with st.spinner("🧠 AI is analyzing your digit..."):

            processed = preprocess_canvas(image)

            digit, confidence, probabilities = predict_digit(processed)

            # -------------------------
            # Prediction Card
            # -------------------------

            prediction_card.markdown(f"""
            <div class="prediction">

            <h3>Predicted Digit</h3>

            <h1>{digit}</h1>

            <p style="font-size:22px;">
            Confidence :
            <b>{confidence*100:.2f}%</b>
            </p>

            </div>
            """, unsafe_allow_html=True)

            # -------------------------
            # Confidence Bar
            # -------------------------

            confidence_card.metric(
                "Model Confidence",
                f"{confidence*100:.2f}%"
            )

            confidence_card.progress(float(confidence))

            # -------------------------
            # Processed Image
            # -------------------------

            processed_image.subheader("🖼 Processed Image")

            processed_image.image(
                processed,
                width=220,
                clamp=True
            )

            # -------------------------
            # Top 3 Predictions
            # -------------------------

            top_predictions.subheader("🏆 Top Predictions")

            top3 = np.argsort(probabilities)[::-1][:3]

            for rank, idx in enumerate(top3, start=1):

                top_predictions.write(
                    f"**{rank}. Digit {idx}** — "
                    f"{probabilities[idx]*100:.2f}%"
                )

            # -------------------------
            # Probability Chart
            # -------------------------

            df = create_probability_df(probabilities)

            fig = probability_chart(df)

            chart_placeholder.plotly_chart(
                fig,
                use_container_width=True
            )

# ==========================================================
# ABOUT MODEL
# ==========================================================

st.write("")
st.write("")

st.markdown("""
<div class="custom-card">

<h2 style="color:#2563EB;">
🧠 About the Model
</h2>

This application uses a <b>TensorFlow/Keras Deep Learning model</b>
trained on the <b>MNIST Handwritten Digits Dataset</b>.

<br><br>

<b>Dataset Details</b>

<ul>

<li>70,000 handwritten digit images</li>

<li>10 output classes (0–9)</li>

<li>28 × 28 grayscale images</li>

<li>Widely used benchmark for image classification</li>

</ul>

</div>
""", unsafe_allow_html=True)


# ==========================================================
# MODEL INFORMATION
# ==========================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.info("""
### 📚 Dataset

MNIST

70,000 Images
""")

with col2:
    st.success("""
### 🤖 Framework

TensorFlow

Keras
""")

with col3:
    st.warning("""
### 🖥 Frontend

Streamlit

OpenCV
""")


# ==========================================================
# FOOTER
# ==========================================================

st.write("")
st.write("")
st.divider()

st.markdown("""
<center>

<h4 style="color:#4B5563;">
✨ Handwritten Digit Recognition System ✨
</h4>

<p style="color:#6B7280;font-size:16px;">

Built with ❤️ using

<b>TensorFlow</b> •
<b>Keras</b> •
<b>Streamlit</b> •
<b>OpenCV</b> •
<b>Plotly</b>

</p>

<p style="color:#9CA3AF;">

Deep Learning Project

</p>

</center>
""", unsafe_allow_html=True)