"""
Artery Detection Studio - Production Streamlit Application
===========================================================
Research dashboard for AI-assisted ultrasound artery localization using D-FINE Nano.
Designed with medical-imaging AI best practices, clean typography, and responsive UX.
"""

import glob
import os
import sys
import time
from typing import Optional
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

# Ensure local modules are accessible
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from inference import (
    ArteryDetector,
    DetectionResult,
    get_system_telemetry,
    ArteryDetectionException,
    DEFAULT_CONFIG_PATH,
    DEFAULT_CHECKPOINT_PATH,
    FALLBACK_CHECKPOINT_PATH,
    WORKSPACE_ROOT,
)
from visualization import (
    annotate_image,
    to_dataframe,
    to_json_str,
    to_png_bytes,
    COLOR_PRESETS,
)

# Page configuration
st.set_page_config(
    page_title="Artery Detection Studio | D-FINE Nano",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Medical-AI Clean CSS Theme
CUSTOM_CSS = """
<style>
    /* Global styling */
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }
    
    /* Header typography */
    .studio-header {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        font-weight: 700;
        font-size: 2.1rem;
        color: #0F172A;
        margin-bottom: 0.2rem;
        letter-spacing: -0.02em;
    }
    .studio-subtitle {
        font-family: 'Inter', sans-serif;
        font-size: 0.98rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    
    /* Status and card panels */
    .med-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.04);
    }
    
    .med-card-title {
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.75rem;
    }

    /* Telemetry badges */
    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        font-size: 0.78rem;
        font-weight: 600;
        border-radius: 6px;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }
    .status-active {
        background-color: #DCFCE7;
        color: #166534;
        border: 1px solid #BBF7D0;
    }
    .status-idle {
        background-color: #F1F5F9;
        color: #475569;
        border: 1px solid #E2E8F0;
    }
    .status-alert {
        background-color: #FEE2E2;
        color: #991B1B;
        border: 1px solid #FECACA;
    }

    /* Metric cards */
    .metric-container {
        display: flex;
        gap: 12px;
        flex-wrap: wrap;
        margin-top: 1rem;
        margin-bottom: 1.5rem;
    }
    .metric-pill {
        flex: 1;
        min-width: 140px;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        text-align: center;
        box-shadow: 0 1px 2px rgba(0,0,0,0.03);
    }
    .metric-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0284C7;
        line-height: 1.2;
    }
    .metric-label {
        font-size: 0.74rem;
        font-weight: 500;
        color: #64748B;
        text-transform: uppercase;
        margin-top: 0.25rem;
    }

    /* Disclaimer box */
    .disclaimer-card {
        background-color: #F8FAFC;
        border-left: 4px solid #0EA5E9;
        padding: 0.85rem 1.1rem;
        border-radius: 0 6px 6px 0;
        font-size: 0.82rem;
        color: #475569;
        margin-top: 2rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# Streamlit Cached Model Loader
@st.cache_resource(show_spinner="Initializing D-FINE Nano Model Architecture...")
def load_artery_detector(config_path: str, checkpoint_path: str, device: str) -> ArteryDetector:
    """
    Initializes and caches the ArteryDetector instance across app reruns.
    """
    detector = ArteryDetector(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        device=device,
    )
    detector.load()
    return detector


def find_sample_images() -> list:
    """Scans dataset directories for sample ultrasound validation images."""
    search_dirs = [
        os.path.join(WORKSPACE_ROOT, "images", "val"),
        os.path.join(WORKSPACE_ROOT, "images", "test"),
        os.path.join(WORKSPACE_ROOT, "images", "train"),
    ]
    samples = []
    for sdir in search_dirs:
        if os.path.isdir(sdir):
            for ext in ("*.jpeg", "*.jpg", "*.png"):
                matched = glob.glob(os.path.join(sdir, ext))
                if matched:
                    samples.extend(matched[:15])
                    break
        if len(samples) >= 15:
            break
    return samples


def main():
    telemetry = get_system_telemetry()
    samples = find_sample_images()

    # ==========================================
    # SIDEBAR: SYSTEM TELEMETRY & CONFIGURATION
    # ==========================================
    with st.sidebar:
        st.markdown("### System Telemetry")
        
        # Hardware badge
        if telemetry["cuda_available"]:
            st.markdown(
                f'<span class="status-badge status-active">CUDA ONLINE</span> '
                f'<span class="status-badge status-idle">{telemetry["gpu_name"]}</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="status-badge status-idle">CPU INFERENCE MODE</span>',
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("### Model Architecture")
        st.markdown(
            """
            - **Model:** D-FINE Nano
            - **Backbone:** HGNetv2-B0
            - **Detection Class:** Artery (ID: 0)
            - **Input Size:** 640 × 640 RGB
            """
        )

        st.markdown("---")
        st.markdown("### Model Parameters")
        
        # Checkpoint selection
        checkpoint_options = []
        if telemetry["best_checkpoint_exists"]:
            checkpoint_options.append(("Best Checkpoint (Stage 1)", DEFAULT_CHECKPOINT_PATH))
        if telemetry["last_checkpoint_exists"]:
            checkpoint_options.append(("Final Checkpoint (Epoch 10)", FALLBACK_CHECKPOINT_PATH))
        
        if not checkpoint_options:
            st.error("No trained checkpoint found in Output directory.")
            selected_chk_path = DEFAULT_CHECKPOINT_PATH
        else:
            chk_choice = st.selectbox(
                "Active Checkpoint",
                options=[opt[0] for opt in checkpoint_options],
                index=0,
            )
            selected_chk_path = next(opt[1] for opt in checkpoint_options if opt[0] == chk_choice)

        # Device selection toggle
        device_options = ["cuda", "cpu"] if telemetry["cuda_available"] else ["cpu"]
        selected_device = st.radio(
            "Compute Device",
            options=device_options,
            index=0,
            horizontal=True,
            format_func=lambda d: "CUDA GPU" if d == "cuda" else "CPU (Fallback)",
        )

        st.markdown("---")
        st.markdown("### Quick Demo Presets")
        use_sample = st.checkbox("Load Sample Ultrasound Image", value=False)
        selected_sample_path = None
        if use_sample and samples:
            sample_labels = [os.path.basename(p) for p in samples]
            picked_idx = st.selectbox("Select Validation Image", range(len(samples)), format_func=lambda i: sample_labels[i])
            selected_sample_path = samples[picked_idx]

    # ==========================================
    # MAIN WORKSPACE: HEADER
    # ==========================================
    st.markdown('<div class="studio-header">🩺 Artery Detection Studio</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="studio-subtitle">AI-assisted ultrasound artery localization using D-FINE Nano & HGNetv2</div>',
        unsafe_allow_html=True,
    )

    # Attempt to load model
    detector: Optional[ArteryDetector] = None
    model_load_error: Optional[str] = None
    try:
        detector = load_artery_detector(
            config_path=DEFAULT_CONFIG_PATH,
            checkpoint_path=selected_chk_path,
            device=selected_device,
        )
    except Exception as e:
        model_load_error = str(e)

    # Status Banner
    if detector and detector.is_loaded:
        st.markdown(
            f"""
            <div style="background-color: #F0FDF4; border: 1px solid #BBF7D0; border-radius: 8px; padding: 0.65rem 1rem; margin-bottom: 1.2rem; display: flex; justify-content: space-between; align-items: center;">
                <span style="color: #166534; font-size: 0.88rem; font-weight: 500;">
                    ✓ <strong>Model Ready:</strong> D-FINE Nano deployed on <code>{selected_device.upper()}</code> &bull; Checkpoint: <code>{os.path.basename(selected_chk_path)}</code> ({telemetry['checkpoint_size_mb']:.1f} MB)
                </span>
                <span class="status-badge status-active">EVALUATION MODE</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.error(
            f"**Model Load Warning:** Failed to initialize detector.\n\n"
            f"Details: `{model_load_error}`\n\n"
            f"Please verify that `{selected_chk_path}` exists and D-FINE dependencies are installed."
        )

    # ==========================================
    # IMAGE INPUT & CONTROLS SECTION
    # ==========================================
    ctrl_col1, ctrl_col2 = st.columns([1.2, 1], gap="medium")

    with ctrl_col1:
        st.markdown("#### 1. Ultrasound Input Image")
        uploaded_file = None
        if not use_sample:
            uploaded_file = st.file_uploader(
                "Upload B-mode Ultrasound Frame (PNG, JPG, JPEG)",
                type=["png", "jpg", "jpeg"],
                help="Upload an ultrasound strip or B-mode frame. Coordinates will be preserved exactly.",
            )
        else:
            st.info(f"Using validation sample: `{os.path.basename(selected_sample_path)}`")

    with ctrl_col2:
        st.markdown("#### 2. Detection Parameters")
        param_col1, param_col2 = st.columns(2)
        with param_col1:
            conf_threshold = st.slider(
                "Confidence Threshold",
                min_value=0.05,
                max_value=1.0,
                value=0.35,
                step=0.05,
                help="Minimum confidence score required for an artery bounding box to be displayed.",
            )
        with param_col2:
            line_width = st.slider(
                "Box Line Width (px)",
                min_value=1,
                max_value=6,
                value=3,
                step=1,
                help="Thickness of predicted bounding box strokes.",
            )

        preset_col1, preset_col2 = st.columns(2)
        with preset_col1:
            color_choice = st.selectbox(
                "Highlight Palette",
                options=list(COLOR_PRESETS.keys()),
                index=0,
                help="High-contrast stroke color designed for medical imaging readability.",
            )
            selected_color = COLOR_PRESETS[color_choice]
        with preset_col2:
            show_scores = st.checkbox("Display Confidence Labels", value=True)

    # Load and validate the input PIL image
    active_image: Optional[Image.Image] = None
    image_name: str = "ultrasound_frame.png"
    image_size_kb: float = 0.0

    if use_sample and selected_sample_path:
        try:
            active_image = Image.open(selected_sample_path).convert("RGB")
            image_name = os.path.basename(selected_sample_path)
            image_size_kb = os.path.getsize(selected_sample_path) / 1024.0
        except Exception as e:
            st.error(f"Failed to load sample image: {str(e)}")
    elif uploaded_file is not None:
        try:
            active_image = Image.open(uploaded_file).convert("RGB")
            image_name = uploaded_file.name
            image_size_kb = uploaded_file.size / 1024.0
        except Exception as e:
            st.error(f"Corrupt or invalid image uploaded: {str(e)}")

    # Display image metadata bar
    if active_image:
        w, h = active_image.size
        st.markdown(
            f"""
            <div style="font-size: 0.82rem; color: #475569; margin-top: 0.4rem; margin-bottom: 1.2rem;">
                <strong>File:</strong> <code>{image_name}</code> &bull; 
                <strong>Dimensions:</strong> {w} &times; {h} px &bull; 
                <strong>Aspect Ratio:</strong> {w/h:.2f}:1 &bull; 
                <strong>File Size:</strong> {image_size_kb:.1f} KB
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ==========================================
    # INFERENCE EXECUTION
    # ==========================================
    run_detection = st.button(
        "⚡ Run Artery Detection",
        type="primary",
        disabled=(active_image is None or detector is None or not detector.is_loaded),
        use_container_width=False,
    )

    # Session state caching for detection results to prevent losing results on UI tweaks
    if "latest_result" not in st.session_state:
        st.session_state.latest_result = None
    if "latest_image" not in st.session_state:
        st.session_state.latest_image = None
    if "latest_image_name" not in st.session_state:
        st.session_state.latest_image_name = ""

    if run_detection and active_image and detector:
        with st.spinner("Analyzing ultrasound echogenicity and localizing artery boundaries..."):
            try:
                res = detector.predict(active_image, conf_threshold=conf_threshold)
                st.session_state.latest_result = res
                st.session_state.latest_image = active_image
                st.session_state.latest_image_name = image_name
            except Exception as e:
                st.error(f"Inference encountered an error: {str(e)}")

    # ==========================================
    # RESULTS VISUALIZATION & COMPARISON
    # ==========================================
    if st.session_state.latest_result and st.session_state.latest_image:
        result: DetectionResult = st.session_state.latest_result
        orig_img: Image.Image = st.session_state.latest_image
        base_name = os.path.splitext(st.session_state.latest_image_name)[0]

        st.markdown("---")
        st.markdown("### Detection Visual Analysis")

        # Two-column visual layout
        col_left, col_right = st.columns(2, gap="large")

        with col_left:
            st.markdown("##### Original Ultrasound Frame")
            st.image(orig_img, use_container_width=True)

        with col_right:
            st.markdown("##### Annotated Artery Localization")
            annotated_img = annotate_image(
                orig_img,
                result,
                line_width=line_width,
                color_hex=selected_color,
                show_labels=True,
                show_scores=show_scores,
            )
            st.image(annotated_img, use_container_width=True)

        # Telemetry metrics row
        st.markdown(
            f"""
            <div class="metric-container">
                <div class="metric-pill">
                    <div class="metric-value">{result.count}</div>
                    <div class="metric-label">Arteries Detected</div>
                </div>
                <div class="metric-pill">
                    <div class="metric-value">{result.max_confidence * 100:.1f}%</div>
                    <div class="metric-label">Max Confidence</div>
                </div>
                <div class="metric-pill">
                    <div class="metric-value">{result.mean_confidence * 100:.1f}%</div>
                    <div class="metric-label">Mean Confidence</div>
                </div>
                <div class="metric-pill">
                    <div class="metric-value">{result.latency_ms:.1f} <span style="font-size: 0.9rem; font-weight: 500;">ms</span></div>
                    <div class="metric-label">Inference Latency</div>
                </div>
                <div class="metric-pill">
                    <div class="metric-value">{result.image_size[0]} &times; {result.image_size[1]}</div>
                    <div class="metric-label">Original Resolution</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # No detections notification
        if result.count == 0:
            st.warning(
                f"ℹ️ **No artery detections above confidence threshold ({conf_threshold:.2f}).** "
                f"Try lowering the threshold slider in the control panel, or check if the frame contains visible arterial structures."
            )

        # Results table and download buttons
        st.markdown("#### Quantitative Detections Table")
        df_results = to_dataframe(result)

        if not df_results.empty:
            st.dataframe(
                df_results,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No detection records to display.")

        # Download Action Row
        st.markdown("#### Export & Archival")
        down_col1, down_col2, down_col3 = st.columns([1, 1, 1])

        with down_col1:
            png_bytes = to_png_bytes(annotated_img)
            st.download_button(
                label="📥 Download Annotated Frame (PNG)",
                data=png_bytes,
                file_name=f"{base_name}_artery_detected.png",
                mime="image/png",
                use_container_width=True,
            )

        with down_col2:
            csv_data = df_results.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📊 Download Bounding Boxes (CSV)",
                data=csv_data,
                file_name=f"{base_name}_detections.csv",
                mime="text/csv",
                use_container_width=True,
                disabled=(result.count == 0),
            )

        with down_col3:
            json_str = to_json_str(result)
            st.download_button(
                label="🧬 Download Metadata (JSON)",
                data=json_str.encode("utf-8"),
                file_name=f"{base_name}_results.json",
                mime="application/json",
                use_container_width=True,
            )

    # ==========================================
    # RESEARCH DISCLAIMER FOOTER
    # ==========================================
    st.markdown(
        """
        <div class="disclaimer-card">
            <strong>⚠️ Medical Research Prototype Disclaimer:</strong><br/>
            Research prototype only. Artery detections are model predictions and require expert verification. 
            This application is not intended for clinical diagnosis, surgical guidance, or direct patient care.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
