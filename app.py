import os
import glob
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from utils.detector import ParkingDetector

# Page configuration
st.set_page_config(
    page_title="ParkVision AI - Parking Occupancy Monitoring",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Top Navigation Bar */
    .top-navbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.85rem 1.25rem;
        background: rgba(128, 128, 128, 0.05);
        border: 1px solid rgba(128, 128, 128, 0.15);
        border-radius: 8px;
        margin-bottom: 1.5rem;
    }
    .brand-title {
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .brand-tag {
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        background: #3B82F6;
        color: #FFFFFF;
        padding: 2px 6px;
        border-radius: 4px;
        letter-spacing: 0.05em;
    }
    .dev-badge {
        font-size: 0.82rem;
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    .dev-badge a {
        color: #3B82F6;
        text-decoration: none;
        font-weight: 500;
    }
    .dev-badge a:hover {
        text-decoration: underline;
    }

    /* Metric Cards */
    .metric-box {
        border-radius: 8px;
        padding: 1rem 1.15rem;
        background: rgba(128, 128, 128, 0.04);
        border: 1px solid rgba(128, 128, 128, 0.15);
        transition: transform 0.15s ease-in-out;
    }
    .metric-title {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 600;
        opacity: 0.75;
        margin-bottom: 0.35rem;
    }
    .metric-number {
        font-size: 1.85rem;
        font-weight: 700;
        line-height: 1.1;
    }
    .metric-note {
        font-size: 0.75rem;
        opacity: 0.6;
        margin-top: 0.35rem;
    }

    /* Color indicators */
    .color-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 6px;
        vertical-align: middle;
    }
</style>
""", unsafe_allow_html=True)

import importlib
import utils.detector

@st.cache_resource
def get_parking_detector():
    importlib.reload(utils.detector)
    return utils.detector.ParkingDetector(model_path="models/best.pt")

def render_metric(title, value, note="", border_color=None):
    border_style = f"border-left: 4px solid {border_color};" if border_color else ""
    st.markdown(f"""
    <div class="metric-box" style="{border_style}">
        <div class="metric-title">{title}</div>
        <div class="metric-number">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)

def main():
    # Top Navigation Bar with Branding & Developer Attribution
    st.markdown("""
    <div class="top-navbar">
        <div class="brand-title">
            <span>PARKVISION</span>
            <span class="brand-tag">YOLOv8 AI</span>
        </div>
        <div class="dev-badge">
            <span>Developed by <strong>Tuhid Khan</strong></span>
            <span>|</span>
            <a href="https://github.com/TuhidKhan" target="_blank">GitHub</a>
            <span>|</span>
            <a href="https://www.linkedin.com/in/tuhid-khan/" target="_blank">LinkedIn</a>
        </div>
    </div>
    """, unsafe_allow_html=True)

    detector = get_parking_detector()

    # Sidebar Controls: Engine Configuration & Generalization Controls
    st.sidebar.markdown("### Detection Controls")

    conf_thresh = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=1.00,
        value=0.25,
        step=0.05,
        help="Detection sensitivity. Values between 0.20 and 0.30 work best across real-world photos."
    )

    iou_thresh = st.sidebar.slider(
        "NMS IoU Threshold",
        min_value=0.10,
        max_value=0.80,
        value=0.35,
        step=0.05,
        help="Non-Maximum Suppression threshold to eliminate duplicate overlapping boxes."
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Generalization Enhancements")
    
    use_high_res = st.sidebar.checkbox(
        "High-Resolution Mode (1024px)",
        value=False,
        help="Improves accuracy on high-resolution internet, drone, or distant parking images."
    )

    use_tta = st.sidebar.checkbox(
        "Test-Time Augmentation (TTA)",
        value=False,
        help="Evaluates image across multiple scales and orientations for maximum detection sensitivity."
    )

    use_contrast = st.sidebar.checkbox(
        "Auto-Contrast Normalization (CLAHE)",
        value=False,
        help="Normalizes harsh sunlight glare, shadows, or overcast lighting in real-world photos."
    )

    inference_size = 1024 if use_high_res else 640

    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    **Model Status**  
    Architecture: YOLOv8 Nano  
    Validation mAP@50: 88.0%  
    Latency: Real-Time CPU  
    """)

    # Main Area Input Switcher
    input_col1, input_col2 = st.columns([1, 2])

    val_images = sorted(glob.glob("dataset/images/val/*.png") + glob.glob("dataset/images/val/*.jpg"))
    sample_names = [os.path.basename(f) for f in val_images]

    with input_col1:
        source_mode = st.radio(
            "Input Mode",
            options=["Samples image", "Upload Image"],
            horizontal=True
        )

    image_bgr = None
    with input_col2:
        if source_mode == "Samples image":
            if sample_names:
                selected_sample = st.selectbox(
                    "Select Benchmark Dataset Frame",
                    options=sample_names,
                    index=0
                )
                sample_path = os.path.join("dataset", "images", "val", selected_sample)
                if os.path.exists(sample_path):
                    image_bgr = cv2.imread(sample_path)
            else:
                st.warning("No sample files found in dataset/images/val.")
        else:
            uploaded_file = st.file_uploader(
                "Upload any parking lot image (JPG, PNG, JPEG)",
                type=["png", "jpg", "jpeg"]
            )
            if uploaded_file is not None:
                file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    # Main Analytics & Visualization Workspace
    if image_bgr is not None:
        # Run inference through detector
        annotated_bgr, counts, detections = detector.detect(
            image_bgr,
            conf_threshold=conf_thresh,
            iou_threshold=iou_thresh,
            imgsz=inference_size,
            use_tta=use_tta,
            auto_contrast=use_contrast
        )

        orig_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        # 4-Column KPI Grid
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric("Total Monitored Bays", counts["total"], "Detected Slots", "#3B82F6")
        with m2:
            render_metric("Available Bays", counts["free"], "Ready for Parking", "#22C55E")
        with m3:
            render_metric("Occupied Bays", counts["occupied"], "Vehicles Parked", "#EF4444")
        with m4:
            render_metric("Occupancy Rate", f"{counts['occupancy_rate']}%", "Lot Capacity Utilization", "#F59E0B")

        # Capacity Progress Bar
        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
        st.progress(min(1.0, counts["occupancy_rate"] / 100.0))

        # Main Workspace Tabs
        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
        tab_detection, tab_compare, tab_data = st.tabs([
            "Detection Overlay",
            "Side-by-Side Comparison",
            "Bay-by-Bay Diagnostics"
        ])

        with tab_detection:
            st.image(annotated_rgb, use_container_width=True)
            # Professional Legend
            st.markdown("""
            <div style="display: flex; gap: 2rem; margin-top: 0.6rem; font-size: 0.85rem; padding: 0.4rem 0;">
                <div><span class="color-dot" style="background:#22C55E;"></span><strong>Free Space</strong></div>
                <div><span class="color-dot" style="background:#EF4444;"></span><strong>Occupied Space</strong></div>
                <div><span class="color-dot" style="background:#F59E0B;"></span><strong>Partially Occupied</strong></div>
            </div>
            """, unsafe_allow_html=True)

        with tab_compare:
            col_orig, col_annot = st.columns(2)
            with col_orig:
                st.markdown("**Original Frame**")
                st.image(orig_rgb, use_container_width=True)
            with col_annot:
                st.markdown("**AI Detection Overlay**")
                st.image(annotated_rgb, use_container_width=True)

        with tab_data:
            if detections:
                df_rows = []
                for d in detections:
                    df_rows.append({
                        "Bay ID": d["slot_id"],
                        "Occupancy Status": d["class_name"],
                        "Confidence Score": f"{d['confidence']:.3f}",
                        "Bounding Box Coordinates [x1, y1, x2, y2]": str(d["box"])
                    })
                df = pd.DataFrame(df_rows)
                st.dataframe(df, use_container_width=True, hide_index=True)
            else:
                st.info("No parking spots detected above the current confidence threshold. Try lowering the Confidence slider in the sidebar.")
    else:
        st.info("Please select a sample image or upload a photo to display parking detections.")

if __name__ == "__main__":
    main()
