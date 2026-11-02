"""
Artery Detection Studio - Professional Medical AI Workstation
=============================================================
High-performance clinical research dashboard for ultrasound artery localization
using D-FINE Nano (HGNetv2-B0 backbone).
Built with modern medical-grade UX, responsive typography, multi-view inspection,
vessel lumen ROI analysis, and PACS export capabilities.
"""

import glob
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

# Prevent matplotlib cache permission warning in sandbox environments
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_cache")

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
    crop_detections,
    to_dataframe,
    to_json_str,
    to_png_bytes,
    generate_clinical_html_report,
    COLOR_PRESETS,
)

# Optional Plotly import for rich interactive charts
try:
    import plotly.express as px
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


# ==========================================
# STREAMLIT PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Artery Detection Studio | Ultrasound AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# CLINICAL HIGH-PERFORMANCE CSS THEME
# ==========================================
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    /* Global Typography and Layout */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: #0F172A;
        -webkit-font-smoothing: antialiased;
    }

    code, pre, .font-mono {
        font-family: 'JetBrains Mono', monospace !important;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 3.5rem;
        max-width: 1440px;
    }

    /* Hero Banner Header */
    .hero-container {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 50%, #0369A1 100%);
        border-radius: 16px;
        padding: 1.6rem 2rem;
        color: #FFFFFF;
        margin-bottom: 1.6rem;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.25), 0 8px 10px -6px rgba(15, 23, 42, 0.2);
        position: relative;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }

    .hero-container::after {
        content: "";
        position: absolute;
        top: -50%;
        right: -10%;
        width: 320px;
        height: 320px;
        background: radial-gradient(circle, rgba(14, 165, 233, 0.25) 0%, rgba(14, 165, 233, 0) 70%);
        pointer-events: none;
    }

    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(14, 165, 233, 0.2);
        border: 1px solid rgba(56, 189, 248, 0.4);
        color: #38BDF8;
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        padding: 4px 10px;
        border-radius: 9999px;
        margin-bottom: 0.6rem;
    }

    .hero-pulse {
        width: 7px;
        height: 7px;
        background-color: #38BDF8;
        border-radius: 50%;
        box-shadow: 0 0 8px #38BDF8;
        display: inline-block;
        animation: pulse-glow 2s infinite;
    }

    @keyframes pulse-glow {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(56, 189, 248, 0.7); }
        70% { transform: scale(1.1); box-shadow: 0 0 0 8px rgba(56, 189, 248, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(56, 189, 248, 0); }
    }

    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.2;
        margin: 0 0 0.4rem 0;
        background: linear-gradient(180deg, #FFFFFF 0%, #E2E8F0 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-subtitle {
        font-size: 0.95rem;
        color: #94A3B8;
        margin: 0;
        max-width: 800px;
        font-weight: 400;
    }

    /* Live Telemetry Pill Bar */
    .telemetry-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 1rem;
        padding-top: 0.9rem;
        border-top: 1px solid rgba(255, 255, 255, 0.12);
    }

    .telemetry-chip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(255, 255, 255, 0.12);
        padding: 4px 11px;
        border-radius: 6px;
        font-size: 0.75rem;
        color: #E2E8F0;
    }

    .telemetry-chip strong {
        color: #38BDF8;
    }

    /* Sleek Cards */
    .studio-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 2px 8px -1px rgba(15, 23, 42, 0.04), 0 1px 3px 0 rgba(15, 23, 42, 0.02);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }

    .studio-card-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 1rem;
        padding-bottom: 0.6rem;
        border-bottom: 1px solid #F1F5F9;
    }

    .studio-card-title {
        font-size: 0.92rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #334155;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Diagnostic Metric Widgets */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 14px;
        margin-top: 0.8rem;
        margin-bottom: 1.4rem;
    }

    .metric-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 6px -1px rgba(0, 0, 0, 0.03);
        border-top: 3.5px solid #0284C7;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    .metric-box:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 16px -2px rgba(14, 165, 233, 0.08);
    }

    .metric-box.accent-green { border-top-color: #10B981; }
    .metric-box.accent-amber { border-top-color: #F59E0B; }
    .metric-box.accent-purple { border-top-color: #8B5CF6; }

    .metric-box-title {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }

    .metric-box-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.1;
        letter-spacing: -0.02em;
    }

    .metric-box-sub {
        font-size: 0.76rem;
        color: #94A3B8;
        margin-top: 0.35rem;
        font-weight: 500;
        display: flex;
        align-items: center;
        gap: 4px;
    }

    /* ROI Lumen Crop Cards */
    .roi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
        gap: 16px;
        margin-top: 1rem;
    }

    .roi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        transition: all 0.2s ease;
    }

    .roi-card:hover {
        border-color: #38BDF8;
        box-shadow: 0 6px 18px rgba(14, 165, 233, 0.12);
        transform: translateY(-2px);
    }

    .roi-header {
        background: #F8FAFC;
        padding: 8px 14px;
        border-bottom: 1px solid #E2E8F0;
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.8rem;
        font-weight: 700;
    }

    .roi-body {
        padding: 12px 14px;
        display: flex;
        gap: 12px;
        align-items: center;
    }

    .roi-img-wrap {
        width: 100px;
        height: 75px;
        background: #000;
        border-radius: 8px;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
        border: 1px solid #CBD5E1;
        flex-shrink: 0;
    }

    .roi-stats {
        flex-grow: 1;
        font-size: 0.75rem;
        color: #475569;
        line-height: 1.5;
    }

    /* Status Badges */
    .badge {
        display: inline-flex;
        align-items: center;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.74rem;
        font-weight: 600;
    }

    .badge-green {
        background: #DCFCE7;
        color: #15803D;
        border: 1px solid #BBF7D0;
    }

    .badge-blue {
        background: #E0F2FE;
        color: #0369A1;
        border: 1px solid #BAE6FD;
    }

    .badge-amber {
        background: #FEF3C7;
        color: #B45309;
        border: 1px solid #FDE68A;
    }

    /* Styled Buttons & Interactivity */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #0284C7 0%, #0369A1 100%) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border-radius: 10px !important;
        padding: 0.65rem 1.6rem !important;
        border: none !important;
        box-shadow: 0 4px 12px rgba(2, 132, 199, 0.3) !important;
        transition: all 0.2s ease !important;
        letter-spacing: 0.02em !important;
        font-size: 0.95rem !important;
    }

    div.stButton > button:first-child:hover {
        background: linear-gradient(135deg, #0369A1 0%, #075985 100%) !important;
        box-shadow: 0 6px 18px rgba(2, 132, 199, 0.45) !important;
        transform: translateY(-1.5px) !important;
    }

    div.stButton > button:first-child:active {
        transform: translateY(0px) !important;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #F1F5F9;
        padding: 5px;
        border-radius: 10px;
        margin-bottom: 1.2rem;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 7px;
        font-weight: 600;
        font-size: 0.88rem;
        padding: 8px 16px;
        color: #475569;
        border: none !important;
    }

    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #0284C7 !important;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05);
    }

    /* Ultrasound Image Frame Container */
    .ultrasound-viewer-frame {
        background: #000000;
        border: 2px solid #334155;
        border-radius: 10px;
        padding: 6px;
        text-align: center;
        box-shadow: inset 0 0 20px rgba(0, 0, 0, 0.8), 0 4px 12px rgba(0, 0, 0, 0.15);
    }

    /* Disclaimer box */
    .disclaimer-card {
        background-color: #F8FAFC;
        border-left: 4px solid #0284C7;
        padding: 0.9rem 1.2rem;
        border-radius: 0 8px 8px 0;
        font-size: 0.82rem;
        color: #475569;
        margin-top: 2rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==========================================
# CACHED MODEL ARCHITECTURE LOADER
# ==========================================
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


def find_sample_images() -> List[str]:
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
                    samples.extend(matched[:20])
                    break
        if len(samples) >= 20:
            break
    return samples


def parse_sample_label(filepath: str) -> str:
    """Creates a clean, human-readable patient & scan label from raw image filename."""
    base = os.path.basename(filepath)
    # Example format: 110057_1_ 405_1820_Lid_11_Gid_12.jpeg
    parts = base.split("_")
    if len(parts) >= 6:
        patient_id = parts[0]
        frame_id = parts[2].strip()
        lid = parts[5].replace(".jpeg", "").replace(".jpg", "").replace(".png", "")
        return f"Patient #{patient_id} • Lesion {lid} (Frame {frame_id})"
    return base


# ==========================================
# MAIN APPLICATION WORKSPACE
# ==========================================
def main():
    telemetry = get_system_telemetry()
    samples = find_sample_images()

    # Session state initialization
    if "latest_result" not in st.session_state:
        st.session_state.latest_result = None
    if "latest_image" not in st.session_state:
        st.session_state.latest_image = None
    if "latest_image_name" not in st.session_state:
        st.session_state.latest_image_name = ""

    # ==========================================
    # SIDEBAR: WORKSTATION CONFIGURATION
    # ==========================================
    with st.sidebar:
        st.markdown("### ⚙️ Studio Settings")

        # Telemetry Card
        st.markdown(
            f"""
            <div class="studio-card" style="padding: 0.9rem 1rem; margin-bottom: 1rem;">
                <div style="font-size: 0.72rem; font-weight: 700; color: #64748B; text-transform: uppercase; margin-bottom: 6px;">Compute Environment</div>
                <div style="display: flex; align-items: center; justify-content: space-between;">
                    <span style="font-weight: 700; font-size: 0.9rem;">{telemetry['gpu_name'] if telemetry['cuda_available'] else 'CPU Host'}</span>
                    <span class="badge {'badge-green' if telemetry['cuda_available'] else 'badge-amber'}">{'CUDA' if telemetry['cuda_available'] else 'CPU'}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("📦 Model Architecture & Weights", expanded=False):
            st.markdown(
                """
                - **Network:** D-FINE Nano
                - **Backbone:** HGNetv2-B0
                - **Class:** Artery (Lumen)
                - **Input Res:** 640 × 640 RGB
                """
            )
            # Checkpoint selection
            checkpoint_options = []
            if telemetry["best_checkpoint_exists"]:
                checkpoint_options.append(("Best Checkpoint (Stage 1)", DEFAULT_CHECKPOINT_PATH))
            if telemetry["last_checkpoint_exists"]:
                checkpoint_options.append(("Final Checkpoint (Epoch 10)", FALLBACK_CHECKPOINT_PATH))

            if checkpoint_options:
                chk_choice = st.selectbox(
                    "Active Weights",
                    options=[opt[0] for opt in checkpoint_options],
                    index=0,
                )
                selected_chk_path = next(opt[1] for opt in checkpoint_options if opt[0] == chk_choice)
            else:
                st.warning("Standard checkpoint path not detected.")
                selected_chk_path = DEFAULT_CHECKPOINT_PATH

            # Device selection toggle
            device_options = ["cuda", "cpu"] if telemetry["cuda_available"] else ["cpu"]
            selected_device = st.radio(
                "Inference Engine",
                options=device_options,
                index=0,
                horizontal=True,
                format_func=lambda d: "CUDA GPU" if d == "cuda" else "CPU",
            )

        with st.expander("🎨 HUD & Visualization Palette", expanded=True):
            color_choice = st.selectbox(
                "Overlay Stroke Color",
                options=list(COLOR_PRESETS.keys()),
                index=0,
                help="High-contrast clinical palette optimized for ultrasound speckle readability.",
            )
            selected_color = COLOR_PRESETS[color_choice]

            box_style = st.selectbox(
                "Bounding Box Style",
                options=["Clinical HUD", "Surgical Target", "Classic Solid"],
                index=0,
                help="Choose HUD brackets, biopsy crosshair targets, or classic solid outline.",
            )

            fill_opacity = st.slider(
                "Vessel Lumen Tint Opacity",
                min_value=0.0,
                max_value=0.40,
                value=0.15,
                step=0.05,
                help="Translucent color wash inside detected artery lumen region.",
            )

            line_width = st.slider(
                "Stroke Width (px)",
                min_value=1,
                max_value=5,
                value=2,
                step=1,
            )

            show_scores = st.checkbox("Display Confidence Badges", value=True)
            show_calipers = st.checkbox("Display Dimension Calipers (W × H)", value=True)

        st.markdown("---")
        st.markdown(
            """
            <div style="font-size: 0.74rem; color: #64748B; text-align: center;">
                <strong>Artery Detection Studio</strong> &bull; v1.2.0<br/>
                HTIC Ultrasound Deep Learning Research
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ==========================================
    # MAIN WORKSPACE: HERO BANNER
    # ==========================================
    cuda_status_text = "CUDA ACCELERATED" if telemetry["cuda_available"] else "CPU PIPELINE"
    st.markdown(
        f"""
        <div class="hero-container">
            <div class="hero-badge">
                <span class="hero-pulse"></span>
                <span>Vascular AI Engine &bull; {cuda_status_text}</span>
            </div>
            <h1 class="hero-title">🩺 Artery Detection Studio</h1>
            <p class="hero-subtitle">
                Real-time AI ultrasound vascular localization, lumen morphology quantification,
                and clinical PACS-ready diagnostic reporting powered by D-FINE Nano & HGNetv2.
            </p>
            <div class="telemetry-strip">
                <div class="telemetry-chip">
                    <span>Model:</span> <strong>D-FINE Nano</strong>
                </div>
                <div class="telemetry-chip">
                    <span>Backbone:</span> <strong>HGNetv2-B0</strong>
                </div>
                <div class="telemetry-chip">
                    <span>Hardware:</span> <strong>{telemetry['gpu_name']}</strong>
                </div>
                <div class="telemetry-chip">
                    <span>Checkpoint:</span> <strong>{os.path.basename(selected_chk_path)}</strong> ({telemetry['checkpoint_size_mb']:.1f} MB)
                </div>
                <div class="telemetry-chip">
                    <span>Status:</span> <strong style="color: #4ADE80;">● Model Active</strong>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Initialize model instance
    detector: Optional[ArteryDetector] = None
    try:
        detector = load_artery_detector(
            config_path=DEFAULT_CONFIG_PATH,
            checkpoint_path=selected_chk_path,
            device=selected_device,
        )
    except Exception as e:
        st.error(
            f"**Model Load Exception:** Could not load D-FINE detector weights.\n\n"
            f"Error: `{str(e)}`"
        )

    # ==========================================
    # INPUT DATA & SCAN SELECTION
    # ==========================================
    st.markdown("### 1. Ultrasound Scan Selection")
    input_tab1, input_tab2 = st.tabs(["🖼️ Clinical Validation Cohort", "📂 Upload Ultrasound Scan"])

    active_image: Optional[Image.Image] = None
    image_name: str = "ultrasound_frame.png"
    image_size_kb: float = 0.0

    with input_tab1:
        if samples:
            sample_labels = [parse_sample_label(p) for p in samples]
            selected_idx = st.selectbox(
                "Select Patient Scan Study",
                range(len(samples)),
                format_func=lambda idx: sample_labels[idx],
                help="Curated B-mode ultrasound carotid and peripheral artery frames from patient validation set.",
            )
            sample_path = samples[selected_idx]
            try:
                active_image = Image.open(sample_path).convert("RGB")
                image_name = os.path.basename(sample_path)
                image_size_kb = os.path.getsize(sample_path) / 1024.0
            except Exception as e:
                st.error(f"Failed to read sample image: {str(e)}")
        else:
            st.info("No validation samples discovered in images directory.")

    with input_tab2:
        uploaded_file = st.file_uploader(
            "Upload Ultrasound Frame (PNG, JPG, JPEG)",
            type=["png", "jpg", "jpeg"],
            help="Upload any B-mode ultrasound frame or strip. Spatial aspect ratio and coordinates will be preserved.",
        )
        if uploaded_file is not None:
            try:
                active_image = Image.open(uploaded_file).convert("RGB")
                image_name = uploaded_file.name
                image_size_kb = uploaded_file.size / 1024.0
            except Exception as e:
                st.error(f"Corrupt or unreadable image uploaded: {str(e)}")

    # Preview metadata pill
    if active_image:
        iw, ih = active_image.size
        st.markdown(
            f"""
            <div style="font-size: 0.8rem; color: #475569; margin-top: 0.2rem; margin-bottom: 1.2rem; display: flex; gap: 14px; flex-wrap: wrap;">
                <span><strong>File:</strong> <code>{image_name}</code></span>
                <span><strong>Dimensions:</strong> {iw} &times; {ih} px</span>
                <span><strong>Aspect Ratio:</strong> {iw/ih:.2f}:1</span>
                <span><strong>File Size:</strong> {image_size_kb:.1f} KB</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ==========================================
    # SENSITIVITY CONTROLS & INFERENCE TRIGGER
    # ==========================================
    st.markdown("### 2. Detection Sensitivity & Execution")
    col_thresh, col_btn = st.columns([2.5, 1], gap="medium")

    with col_thresh:
        conf_threshold = st.slider(
            "Confidence Sensitivity Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.35,
            step=0.05,
            help="Minimum prediction confidence score required for an artery bounding box to be retained.",
        )

    with col_btn:
        st.write("")  # Spacing
        st.write("")
        run_detection = st.button(
            "⚡ Localize Arteries Now",
            type="primary",
            disabled=(active_image is None or detector is None or not detector.is_loaded),
            use_container_width=True,
        )

    # Run inference logic
    if run_detection and active_image and detector:
        with st.spinner("Analyzing ultrasound echogenicity and localizing vascular structures..."):
            try:
                res = detector.predict(active_image, conf_threshold=conf_threshold)
                st.session_state.latest_result = res
                st.session_state.latest_image = active_image
                st.session_state.latest_image_name = image_name
            except Exception as e:
                st.error(f"Inference pipeline encountered an error: {str(e)}")

    # ==========================================
    # DIAGNOSTIC RESULTS & ANALYSIS WORKSPACE
    # ==========================================
    if st.session_state.latest_result and st.session_state.latest_image:
        result: DetectionResult = st.session_state.latest_result
        orig_img: Image.Image = st.session_state.latest_image
        base_name = os.path.splitext(st.session_state.latest_image_name)[0]

        # Calculate high-contrast annotated image with current HUD settings
        annotated_img = annotate_image(
            orig_img,
            result,
            line_width=line_width,
            color_hex=selected_color,
            show_labels=True,
            show_scores=show_scores,
            box_style=box_style,
            fill_opacity=fill_opacity,
            show_calipers=show_calipers,
        )

        st.markdown("---")
        st.markdown("### 3. Executive Diagnostic Summary")

        # Dynamic metric cards
        count_accent = "accent-green" if result.count > 0 else "accent-amber"
        fps_val = (1000.0 / result.latency_ms) if result.latency_ms > 0 else 0.0

        mean_area = 0.0
        if result.count > 0:
            areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in result.boxes]
            mean_area = float(np.mean(areas))

        st.markdown(
            f"""
            <div class="metric-grid">
                <div class="metric-box {count_accent}">
                    <div class="metric-box-title">Vessels Localized</div>
                    <div class="metric-box-value">{result.count}</div>
                    <div class="metric-box-sub">
                        <span class="badge {'badge-green' if result.count > 0 else 'badge-amber'}">
                            {'Normal Artery Delineated' if result.count > 0 else 'Zero Above Cutoff'}
                        </span>
                    </div>
                </div>
                <div class="metric-box">
                    <div class="metric-box-title">Peak Confidence</div>
                    <div class="metric-box-value">{result.max_confidence * 100:.1f}<span style="font-size: 1rem;">%</span></div>
                    <div class="metric-box-sub">Mean: {result.mean_confidence * 100:.1f}%</div>
                </div>
                <div class="metric-box accent-purple">
                    <div class="metric-box-title">Inference Speed</div>
                    <div class="metric-box-value">{result.latency_ms:.1f}<span style="font-size: 0.95rem; font-weight: 500;"> ms</span></div>
                    <div class="metric-box-sub">Throughput: ~{fps_val:.0f} FPS</div>
                </div>
                <div class="metric-box">
                    <div class="metric-box-title">Mean Lumen Area</div>
                    <div class="metric-box-value">{mean_area:.0f}<span style="font-size: 0.95rem; font-weight: 500;"> px²</span></div>
                    <div class="metric-box-sub">Scan: {result.image_size[0]} &times; {result.image_size[1]} px</div>
                </div>
                <div class="metric-box">
                    <div class="metric-box-title">Engine Hardware</div>
                    <div class="metric-box-value" style="font-size: 1.25rem; font-weight: 700; color: #0284C7; padding-top: 4px;">{result.device_used.upper()}</div>
                    <div class="metric-box-sub">PyTorch FP32 Evaluator</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if result.count == 0:
            st.warning(
                f"ℹ️ **No arterial structures identified above confidence threshold ({conf_threshold:.2f}).** "
                f"Consider lowering the sensitivity threshold slider or validating ultrasound transducer alignment."
            )

        # ==========================================
        # INTERACTIVE MULTI-TAB WORKSPACE
        # ==========================================
        view_tab1, view_tab2, view_tab3, view_tab4 = st.tabs([
            "🖼️ Visual Comparison & Overlay",
            "🔬 Vessel Lumen Inspector (ROI Crops)",
            "📊 Quantitative Vascular Analytics",
            "📄 Clinical Report & PACS Archival",
        ])

        # TAB 1: VISUAL COMPARISON
        with view_tab1:
            view_mode = st.radio(
                "Display Layout",
                options=["Side-by-Side Dual View", "Annotated Full Focus", "Original Raw Frame"],
                index=0,
                horizontal=True,
            )

            if view_mode == "Side-by-Side Dual View":
                col_left, col_right = st.columns(2, gap="large")
                with col_left:
                    st.markdown("##### Original Ultrasound Frame")
                    st.image(orig_img, use_container_width=True)
                with col_right:
                    st.markdown(f"##### D-FINE Nano Localized Artery ({selected_color})")
                    st.image(annotated_img, use_container_width=True)

            elif view_mode == "Annotated Full Focus":
                st.markdown(f"##### High-Resolution Annotated Frame ({box_style} Overlay)")
                st.image(annotated_img, use_container_width=True)

            else:
                st.markdown("##### Original B-Mode Ultrasound Scan")
                st.image(orig_img, use_container_width=True)

        # TAB 2: VESSEL LUMEN INSPECTOR (ROI CROPS)
        with view_tab2:
            st.markdown("##### High-Magnification Vessel Lumen Patches")
            st.caption("Each localized artery is cropped with 14px clinical margin for morphological inspection.")

            crops = crop_detections(orig_img, result, padding=14)
            if crops:
                roi_cols = st.columns(min(3, len(crops)))
                for idx, c in enumerate(crops):
                    with roi_cols[idx % len(roi_cols)]:
                        st.markdown(
                            f"""
                            <div class="roi-card">
                                <div class="roi-header">
                                    <span>Vessel #{c['index']} &bull; {c['class_name']}</span>
                                    <span class="badge badge-blue">{c['score']*100:.1f}% Conf</span>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.image(c["image"], caption=f"Artery #{c['index']} Magnified Patch", use_container_width=True)
                        st.markdown(
                            f"""
                            <div style="font-size: 0.78rem; color: #475569; padding: 4px 6px; background: #F8FAFC; border-radius: 6px; margin-bottom: 12px;">
                                <strong>Dimensions:</strong> {c['width']} &times; {c['height']} px<br/>
                                <strong>Lumen Area:</strong> {c['area']} px²<br/>
                                <strong>Aspect Ratio:</strong> {c['aspect_ratio']}<br/>
                                <strong>Morphology:</strong> {c['morphology']}<br/>
                                <strong>Ultrasound Bounding:</strong> <code>{c['orig_bbox']}</code>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
            else:
                st.info("No vessels localized above threshold to crop.")

        # TAB 3: QUANTITATIVE ANALYTICS
        with view_tab3:
            df_results = to_dataframe(result)

            if not df_results.empty:
                chart_col1, chart_col2 = st.columns(2, gap="medium")

                if HAS_PLOTLY:
                    with chart_col1:
                        st.markdown("##### Confidence Scores per Vessel")
                        fig_conf = px.bar(
                            df_results,
                            x="Index",
                            y="Confidence",
                            color="Confidence",
                            color_continuous_scale="Teal",
                            labels={"Index": "Vessel ID", "Confidence": "Confidence Score"},
                            range_y=[0.0, 1.0],
                        )
                        fig_conf.add_hline(
                            y=conf_threshold,
                            line_dash="dot",
                            line_color="#F59E0B",
                            annotation_text=f"Threshold ({conf_threshold:.2f})",
                            annotation_position="bottom right",
                        )
                        fig_conf.update_layout(
                            height=290,
                            margin=dict(l=20, r=20, t=30, b=20),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                        )
                        st.plotly_chart(fig_conf, use_container_width=True)

                    with chart_col2:
                        st.markdown("##### Lumen Calipers (Width vs Height)")
                        fig_dim = px.scatter(
                            df_results,
                            x="Width (px)",
                            y="Height (px)",
                            size="Area (px²)",
                            color="Confidence",
                            color_continuous_scale="Viridis",
                            hover_data=["Index", "Morphology"],
                        )
                        fig_dim.update_layout(
                            height=290,
                            margin=dict(l=20, r=20, t=30, b=20),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                        )
                        st.plotly_chart(fig_dim, use_container_width=True)
                else:
                    st.bar_chart(df_results.set_index("Index")[["Confidence"]])

                st.markdown("##### Detailed Quantitative Tabular Records")
                st.dataframe(
                    df_results,
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.caption("No tabular records available for zero-detection outcome.")

        # TAB 4: CLINICAL REPORT & PACS EXPORT
        with view_tab4:
            st.markdown("##### Diagnostic Archival & PACS Interoperability")

            report_html = generate_clinical_html_report(
                image_name=st.session_state.latest_image_name,
                image_size=result.image_size,
                result=result,
                checkpoint_name=os.path.basename(selected_chk_path),
            )

            with st.expander("👁️ Preview Printable Clinical Diagnostic Case Report", expanded=True):
                st.components.v1.html(report_html, height=450, scrolling=True)

            st.markdown("##### Direct Archival Downloads")
            dcol1, dcol2, dcol3, dcol4 = st.columns(4)

            with dcol1:
                png_bytes = to_png_bytes(annotated_img)
                st.download_button(
                    label="📥 Annotated Frame (PNG)",
                    data=png_bytes,
                    file_name=f"{base_name}_vascular_ai.png",
                    mime="image/png",
                    use_container_width=True,
                )

            with dcol2:
                csv_bytes = df_results.to_csv(index=False).encode("utf-8") if not df_results.empty else b""
                st.download_button(
                    label="📊 Calipers Table (CSV)",
                    data=csv_bytes,
                    file_name=f"{base_name}_calipers.csv",
                    mime="text/csv",
                    disabled=(result.count == 0),
                    use_container_width=True,
                )

            with dcol3:
                json_bytes = to_json_str(result).encode("utf-8")
                st.download_button(
                    label="🧬 PACS Metadata (JSON)",
                    data=json_bytes,
                    file_name=f"{base_name}_pacs.json",
                    mime="application/json",
                    use_container_width=True,
                )

            with dcol4:
                st.download_button(
                    label="📄 Case Report (HTML)",
                    data=report_html.encode("utf-8"),
                    file_name=f"{base_name}_clinical_report.html",
                    mime="text/html",
                    use_container_width=True,
                )

    # ==========================================
    # CLINICAL RESEARCH NOTICE FOOTER
    # ==========================================
    st.markdown(
        """
        <div class="disclaimer-card">
            <strong>⚠️ Medical Research Prototype Notice:</strong><br/>
            Artery Detection Studio is developed for AI validation and biomedical ultrasound research purposes.
            Localization outputs represent probabilistic model predictions and require qualification by an expert sonographer or clinician.
            Not approved for diagnostic decision-making, patient triage, or direct interventional guidance.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
