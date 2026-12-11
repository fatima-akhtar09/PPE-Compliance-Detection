
import streamlit as st
from PIL import Image
from pathlib import Path
import time

from models.yolo_model import load_yolo_model, detect_image
from video_detection import detect_video
from models.owl_model import load_owl_model, detect_owl_image
from models.grounding_dino_model import (
    load_grounding_dino,
    detect_grounding_dino
)

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="PPE Compliance Detection",
    page_icon="🦺",
    layout="wide"
)

# ---------------- THEME TOGGLE ----------------

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

st.sidebar.title("Appearance")

dark_mode = st.sidebar.toggle(
    "Dark Mode",
    key="dark_mode"
)

if dark_mode:
    bg_color = "#0E1117"
    card_color = "#161B22"
    text_color = "#FAFAFA"
    muted_color = "#B9C1CC"
    border_color = "#30363D"
    input_color = "#202733"
    hover_color = "#252D38"
else:
    bg_color = "#F5F7FA"
    card_color = "#FFFFFF"
    text_color = "#172033"
    muted_color = "#526174"
    border_color = "#D9E1EA"
    input_color = "#FFFFFF"
    hover_color = "#EDF2F7"

# ---------------- COMPLETE THEME CSS ----------------

st.markdown(
    f"""
    <style>

    /* Main page */

    html,
    body,
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"],
    section.main {{
        background-color: {bg_color} !important;
        color: {text_color} !important;
    }}

    /* Main content area */

    .main .block-container {{
        background-color: {bg_color} !important;
        color: {text_color} !important;
    }}

    /* Sidebar */

    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div,
    [data-testid="stSidebarContent"] {{
        background-color: {card_color} !important;
        color: {text_color} !important;
    }}

    /* Top header */

    [data-testid="stHeader"],
    [data-testid="stToolbar"] {{
        background-color: {bg_color} !important;
    }}

    /* Text */

    h1, h2, h3, h4, h5, h6,
    p, label, li,
    [data-testid="stMarkdownContainer"],
    [data-testid="stWidgetLabel"],
    [data-testid="stCaptionContainer"] {{
        color: {text_color} !important;
    }}

    /* Cards and bordered containers */

    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stExpander"],
    [data-testid="stForm"] {{
        background-color: {card_color} !important;
        border-color: {border_color} !important;
    }}

    /* Input fields */

    input,
    textarea,
    [data-baseweb="input"],
    [data-baseweb="textarea"],
    [data-baseweb="select"] > div {{
        background-color: {input_color} !important;
        color: {text_color} !important;
        border-color: {border_color} !important;
    }}

    input,
    textarea {{
        -webkit-text-fill-color: {text_color} !important;
    }}

    /* Dropdown menus */

    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [role="listbox"],
    [role="option"] {{
        background-color: {card_color} !important;
        color: {text_color} !important;
    }}

    /* File uploader */

    [data-testid="stFileUploader"],
    [data-testid="stFileUploader"] section,
    [data-testid="stFileUploaderDropzone"] {{
        background-color: {card_color} !important;
        color: {text_color} !important;
        border-color: {border_color} !important;
    }}

    /* Buttons */

    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button {{
        color: {text_color} !important;
        border-color: {border_color} !important;
    }}

    [data-testid="stButton"] button:hover,
    [data-testid="stDownloadButton"] button:hover {{
        background-color: {hover_color} !important;
    }}

    /* Tables */

    [data-testid="stTable"],
    [data-testid="stTable"] table,
    [data-testid="stTable"] thead,
    [data-testid="stTable"] tbody,
    [data-testid="stTable"] tr,
    [data-testid="stTable"] th,
    [data-testid="stTable"] td {{
        background-color: {card_color} !important;
        color: {text_color} !important;
        border-color: {border_color} !important;
    }}

    /* Alerts */

    [data-testid="stAlert"] {{
        color: {text_color} !important;
    }}

    /* Radio buttons and checkboxes */

    [data-testid="stRadio"],
    [data-testid="stCheckbox"],
    [data-testid="stToggle"] {{
        color: {text_color} !important;
    }}

    /* Sliders */

    [data-testid="stSlider"] {{
        color: {text_color} !important;
    }}

    /* Dividers */

    hr {{
        border-color: {border_color} !important;
    }}

    /* Video and media containers */

    [data-testid="stVideo"] {{
        background-color: {card_color} !important;
    }}

    </style>
    """,
    unsafe_allow_html=True
)

# ---------------- APP HEADER ----------------

st.title("🦺 PPE Compliance Detection System")

st.write(
    "AI-based Personal Protective Equipment detection."
)

# ---------------- MODEL LOADING ----------------

@st.cache_resource
def get_yolo_model():
    return load_yolo_model()

@st.cache_resource
def get_owl_model():
    return load_owl_model()

@st.cache_resource
def get_grounding_dino():
    return load_grounding_dino()

# ---------------- DETECTION SETTINGS ----------------

st.sidebar.title("Detection Settings")

model_name = st.sidebar.selectbox(
    "Select Detection Model",
    ["YOLO", "OWLv2", "Grounding DINO"]
)

file_type = st.radio(
    "Select Input Type",
    ["Image", "Video"],
    horizontal=True
)

# ==================================================
#                 IMAGE DETECTION
# ==================================================

if file_type == "Image":

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="image_uploader"
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Uploaded Image")

        st.image(
            image,
            width="stretch"
        )

        current_file = uploaded_file.name

        # Identify image and selected model changes

        if (
            st.session_state.get("previous_file") != current_file
            or st.session_state.get("previous_model") != model_name
        ):
            st.session_state.pop("detection_result", None)

        # Clear comparison when image changes

        if st.session_state.get("comparison_file") != current_file:
            st.session_state.pop("comparison_results", None)

        st.session_state.previous_file = current_file
        st.session_state.previous_model = model_name
        st.session_state.comparison_file = current_file

        # ---------------- INDIVIDUAL DETECTION ----------------

        st.divider()

        st.header("Individual Model Detection")

        if st.button("Run Detection", key="run_detection"):

            try:

                with st.spinner(
                    f"Running {model_name} detection..."
                ):

                    if model_name == "YOLO":

                        model = get_yolo_model()

                        result = detect_image(
                            model,
                            image
                        )

                    elif model_name == "OWLv2":

                        model = get_owl_model()

                        result = detect_owl_image(
                            model,
                            image
                        )

                    else:

                        processor, model = get_grounding_dino()

                        result = detect_grounding_dino(
                            processor,
                            model,
                            image
                        )

                st.session_state.detection_result = result

                st.success(
                    f"{model_name} detection completed!"
                )

            except Exception as e:

                st.session_state.pop(
                    "detection_result",
                    None
                )

                st.error(
                    f"{model_name} detection failed: {e}"
                )

        # ---------------- DISPLAY INDIVIDUAL RESULTS ----------------

        if "detection_result" in st.session_state:

            st.subheader("Detection Results")

            if model_name == "YOLO":

                st.image(
                    st.session_state.detection_result,
                    channels="BGR",
                    width="stretch"
                )

            else:

                st.image(
                    st.session_state.detection_result,
                    width="stretch"
                )

        # ==================================================
        #                 MODEL COMPARISON
        # ==================================================

        st.divider()

        st.header("📊 Model Comparison")

        st.write(
            "Compare YOLO, OWLv2 and Grounding DINO "
            "using the same uploaded image."
        )

        st.info(
            "All three models process the same image sequentially. "
            "Model loading time is excluded from the detection timer."
        )

        # ---------------- COMPARE ALL MODELS ----------------

        if st.button(
            "Compare All Models",
            key="compare_all_models"
        ):

            comparison_results = {}

            models_to_test = [
                "YOLO",
                "OWLv2",
                "Grounding DINO"
            ]

            for selected_model in models_to_test:

                try:

                    with st.spinner(
                        f"Running {selected_model}..."
                    ):

                        # Load model before timing

                        if selected_model == "YOLO":

                            model = get_yolo_model()

                        elif selected_model == "OWLv2":

                            model = get_owl_model()

                        else:

                            processor, model = get_grounding_dino()

                        # Start timer

                        start_time = time.perf_counter()

                        if selected_model == "YOLO":

                            result = detect_image(
                                model,
                                image
                            )

                        elif selected_model == "OWLv2":

                            result = detect_owl_image(
                                model,
                                image
                            )

                        else:

                            result = detect_grounding_dino(
                                processor,
                                model,
                                image
                            )

                        elapsed_time = (
                            time.perf_counter() - start_time
                        )

                        comparison_results[selected_model] = {
                            "time": elapsed_time,
                            "result": result,
                            "error": None
                        }

                except Exception as e:

                    comparison_results[selected_model] = {
                        "time": None,
                        "result": None,
                        "error": str(e)
                    }

            st.session_state.comparison_results = (
                comparison_results
            )

            st.success(
                "Model comparison completed!"
            )

        # ---------------- COMPARISON TABLE ----------------

        if "comparison_results" in st.session_state:

            results = st.session_state.comparison_results

            st.subheader("Performance Comparison")

            table_data = []

            for name, data in results.items():

                table_data.append({

                    "Model": name,

                    "Detection Time (seconds)": (
                        round(data["time"], 2)
                        if data["time"] is not None
                        else "Failed"
                    ),

                    "Status": (
                        "Completed"
                        if data["error"] is None
                        else "Failed"
                    )

                })

            st.table(table_data)

            # ---------------- INDIVIDUAL MODEL OUTPUTS ----------------

            st.subheader("Individual Detection Results")

            for name, data in results.items():

                st.markdown(f"### {name}")

                if data["error"] is not None:

                    st.error(
                        f"{name} failed: {data['error']}"
                    )

                elif name == "YOLO":

                    st.image(
                        data["result"],
                        channels="BGR",
                        width="stretch"
                    )

                else:

                    st.image(
                        data["result"],
                        width="stretch"
                    )

# ==================================================
#                 VIDEO DETECTION
# ==================================================

else:

    uploaded_file = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov"],
        key="video_uploader"
    )

    if uploaded_file:

        st.video(uploaded_file)

        if model_name != "YOLO":

            st.warning(
                "Video detection is currently connected only for YOLO."
            )

        else:

            confidence = st.slider(
                "Confidence threshold",
                min_value=0.10,
                max_value=0.90,
                value=0.40,
                step=0.05
            )

            image_size = st.selectbox(
                "Image size",
                [640, 1280],
                index=0
            )

            if st.button("Run Video Detection"):

                try:

                    input_path = (
                        Path("uploads") / uploaded_file.name
                    )

                    input_path.parent.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    input_path.write_bytes(
                        uploaded_file.getbuffer()
                    )

                    with st.spinner(
                        "Processing video... This may take some time."
                    ):

                        model = get_yolo_model()

                        output_path = detect_video(
                            model,
                            input_path,
                            "outputs",
                            conf=confidence,
                            imgsz=image_size
                        )

                    st.success(
                        "Video detection completed!"
                    )

                    st.subheader("Detected Video")

                    st.video(
                        output_path.read_bytes(),
                        format="video/mp4"
                    )

                    st.download_button(
                        "Download Detected Video",
                        data=output_path.read_bytes(),
                        file_name=output_path.name,
                        mime="video/mp4"
                    )

                except Exception as e:

                    st.error(
                        f"Video detection failed: {e}"
                    )