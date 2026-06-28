from ultralytics import YOLO
import streamlit as st
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image


@st.cache_resource
def load_model():
    return YOLO()


model = load_model()

st.title("Object Detection Application")

upload = st.file_uploader("Please upload an image", type=["png", "jpg"])

if upload is not None:
    img = Image.open(upload)
    img_np = np.array(img)

    results = model(img_np)[0]
    boxes = results.boxes
    class_ids = boxes.cls.numpy().astype("int")
    confidences = boxes.conf.numpy()
    xyxy = boxes.xyxy.numpy().astype("int")

    class_names = [model.names[c] for c in class_ids]
    unique_classes = sorted(set(class_names))

    selected_classes = st.multiselect("Select Classes to be showen", unique_classes, default=unique_classes)

    for box, cls_name, conf in zip(xyxy, class_names, confidences):
        if cls_name in selected_classes:
            x1, y1, x2, y2 = box
            label = f"{cls_name} {conf}"
            cv2.rectangle(img_np, (x1, y1), (x2, y2), (0, 255, 0), 3)
    st.image(img_np)
