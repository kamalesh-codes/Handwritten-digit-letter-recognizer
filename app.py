import torch
from torchvision import transforms
import streamlit as st
from streamlit_drawable_canvas import st_canvas
from model import CNN
from class_map import *
import numpy as np
import matplotlib.pyplot as plt
plt.style.use("dark_background")

st.title("Handwritten character Predictor")
image_path = "input_image.npy"


model = CNN()
model.load_state_dict(torch.load("emnist-weights.pth", map_location="cpu"))
c1,c2 = st.columns(2) 

with c1:
    canvas_result = st_canvas(
        fill_color="#000000",
        stroke_width=20,
        stroke_color="#FFFFFF",
        background_color="#000000",
        width=280,
        height=280,
        drawing_mode="freedraw",
        key="canvas_sidebar",
    )
    
fig,ax = plt.subplots(1,1,figsize=(3,2))
transform = transforms.Normalize(0.5,0.5)
if canvas_result.image_data is not None and canvas_result.image_data[:,:,0].any():
    img = canvas_result.image_data[:, :, 0]
    img = torch.tensor(img, dtype=torch.float32)
    img = transforms.functional.resize(img.unsqueeze(0).unsqueeze(0), (28, 28))
    np.save(image_path,img)
    img = img / 255.0
    img = transform(img)

    model.eval()
    with torch.no_grad():
        output = model(img)
        probabilities = torch.softmax(output, dim=1).squeeze()
    topk = torch.topk(probabilities,sorted=True,largest=True,k=3)
    top_probability = sorted(topk.values*100)
    top_predicted_class = map(topk.indices)[::-1]
    bars = ax.barh(y = [1,1.3,1.6],width=top_probability,height=0.2,edgecolor = "black",color = ["#F18204","#BAF810","#51FF0C"],label = top_predicted_class)
    ax.set_title("Confidnce Score",loc="center",fontweight = "bold")
    ax.axis("off")
    ax.grid(visible=False)
    for bar,c in zip(bars,top_predicted_class):
        ax.text(bar.get_width()+1,bar.get_y()+0.08,f"{round(bar.get_width(),1)}% {c}",fontsize=17,fontweight="bold")
    with c2:
        st.pyplot(fig)
    with c1:
        st.title(f"Predicted: {map(topk.indices)[0]}",width="content")

else:
    ax.clear()
    ax.text(0.5, 0.5, "Draw something!", ha="center", va="center", fontsize=16)
    ax.axis("off")
    with c2:
        st.pyplot(fig)



