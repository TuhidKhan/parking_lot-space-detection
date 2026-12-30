"""Public review interface. Model files are bundled with the project, never uploaded by visitors."""
from pathlib import Path
from threading import Lock
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parent
REPO="parking_lot-space-detection"
PARK=REPO.startswith("parking")
NOTE=REPO.startswith("currency")
TITLE="Smart Parking" if PARK else "Currency Recognition" if NOTE else "SafeSite AI"

@st.cache_resource(show_spinner="Loading trained model…")
def engine():
    if NOTE:
        from utils.predict import load_model, predict_image
        args=(str(ROOT/"models/model.pth"),str(ROOT/"models/class_names.json"))
        load_model(*args)
        return lambda img:predict_image(img,*args), Lock()
    weights=ROOT/"models/best.pt"
    if not weights.is_file():
        raise FileNotFoundError
    if PARK:
        from utils.detector import ParkingDetector
        return ParkingDetector(model_path=str(weights)),Lock()
    from ultralytics import YOLO
    return YOLO(str(weights)),Lock()

def inspect_image(img,threshold):
    model,lock=engine()
    with lock:
        if NOTE:
            return model(img)
        frame=np.asarray(img)[:,:,::-1].copy()
        if PARK:
            return model.detect(frame,conf_threshold=threshold)
        from utils.compliance import evaluate_compliance
        from utils.visualizer import draw_bounding_boxes
        result=model.predict(source=frame,conf=threshold,verbose=False)[0]
        objects=[dict(class_id=int(b.cls.item()),class_name=result.names[int(b.cls.item())].lower(),
                      confidence=round(float(b.conf.item()),3),box=[round(float(c),2) for c in b.xyxy[0].tolist()]) for b in result.boxes]
        return draw_bounding_boxes(frame,objects),evaluate_compliance(objects),objects

def main():
    st.set_page_config(page_title=TITLE,layout="wide")
    st.markdown("""<style>.stMainBlockContainer{max-width:1150px;padding-top:4rem}
    h1,h2,h3{letter-spacing:-.035em;color:#101828}
    [data-testid=stMetric]{border:1px solid #e4e7ec;background:white;border-radius:14px;padding:1rem;box-shadow:0 3px 12px #13296008}
    [data-testid=stMetricValue]{font-size:1.5rem}.stButton button{border-radius:10px}</style>""",unsafe_allow_html=True)
    st.caption("COMPUTER VISION   /   IMAGE REVIEW")
    st.title(TITLE)
    st.write("Review empty, occupied and partly occupied bays in a parking photo." if PARK else
             "Compare a Pakistani or Afghan banknote with the training classes. This cannot establish authenticity." if NOTE else
             "Inspect visible protective equipment in a workplace photo. The model cannot certify safety.")
    control,scene=st.columns([1,2],gap="large")
    with control:
        src=st.radio("Image source",["Upload","Camera"],horizontal=True)
        f=st.file_uploader("Select a JPG, PNG or WebP",type=["jpg","jpeg","png","webp"]) if src=="Upload" else st.camera_input("Take a photo")
        t=None if NOTE else st.slider("Minimum detection confidence",0.05,0.95,0.25,0.05)
        run=st.button("Analyze image",disabled=f is None,type="primary",width="stretch")
        st.caption("Maximum 8 MB. Use a non-sensitive image. Results apply only to this frame.")
    with scene:
        if not f:
            st.info("Use a clear, well-lit photo to begin. Results will appear here.")
        else:
            try:
                if f.size>8000000: raise ValueError
                image=Image.open(f)
                if image.width*image.height>16000000: raise ValueError
                image=ImageOps.exif_transpose(image).convert("RGB")
                if not run: st.image(image,width="stretch")
                else:
                    with st.spinner("Analyzing the image…"):
                        result=inspect_image(image,t)
                    if NOTE:
                        st.image(image,width="stretch")
                        st.metric("Closest accepted class",result["class_name"] if result["is_valid"] else "Unrecognized")
                        st.caption("Model scores are relative to the training classes.")
                        st.dataframe(result["top_predictions"],hide_index=True)
                    else:
                        marked,counts,objects=result
                        st.image(marked,channels="BGR",width="stretch")
                        if not objects:
                            st.warning("No detections at this threshold. Check the framing or try a lower threshold.")
                        elif PARK:
                            for col,k in zip(st.columns(3),["free","occupied","partially_occupied"]):
                                col.metric(k.replace("_"," ").title(),counts[k])
                        else:
                            st.metric("Detector flag",counts["status"].replace("_"," ").title())
                            st.caption("Inspect the original before drawing conclusions.")
                        if objects:
                            st.dataframe(objects,hide_index=True)
            except (OSError,ValueError,Image.DecompressionBombError):
                st.error("Check the image format and limits (8 MB, 16 megapixels), and confirm model files are available.")
            except Exception as exc:
                import logging
                logging.getLogger(__name__).error("Inference error: %s",type(exc).__name__)
                st.error("The model could not complete this request. Try another image or check deployment logs.")
    st.divider()
    st.caption(f"Developed by Tuhid Khan   ·   [Back to portfolio](https://tuhidkhan.github.io/portfolio/)   ·   [GitHub repository](https://github.com/TuhidKhan/{REPO})   ·   [LinkedIn](https://www.linkedin.com/in/tuhid-khan/)")

if __name__=="__main__":
    main()


