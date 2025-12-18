import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import math

# --------------------------------------------------------
# Custom Professional UI Styling
# --------------------------------------------------------
st.set_page_config(page_title="Brain Tumor Detection", layout="wide")

st.markdown("""
<style>
/* Main background */
body {
    background-color: #F4F7FA;
}

/* Header styling */
.header {
    text-align: center;
    padding: 10px 0;
    color: #003366;
    font-size: 36px;
    font-weight: 700;
}

/* Upload card */
.upload-card {
    background: white;
    padding: 30px;
    border-radius: 15px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
    border-left: 6px solid #2F80ED;
}

/* Result card */
.result-card {
    background: white;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    margin-top: 20px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.08);
}

/* Success */
.success-box {
    border-left: 6px solid #27AE60;
}

/* Danger */
.danger-box {
    border-left: 6px solid #EB5757;
}

/* Image container */
.image-container {
    background: white;
    padding: 20px;
    border-radius: 12px;
    margin-top: 10px;
    box-shadow: 0 3px 18px rgba(0,0,0,0.07);
}

/* Footer */
.footer {
    margin-top: 40px;
    text-align: center;
    color: gray;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------
# Backend Model + Utility Functions (same as your original)
# --------------------------------------------------------

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.target_layer.register_forward_hook(self.save_activations)
        self.target_layer.register_backward_hook(self.save_gradients)

    def save_activations(self, module, input, output):
        self.activations = output

    def save_gradients(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def generate_heatmap(self, input_image, class_idx):
        self.model.eval()
        output = self.model(input_image)
        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward()
        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        heatmap = torch.sum(weights * self.activations, dim=1).squeeze().cpu().detach().numpy()
        heatmap = np.maximum(heatmap, 0)
        heatmap = heatmap / (np.max(heatmap) + 1e-10)
        heatmap = cv2.GaussianBlur(heatmap, (3, 3), 0)
        heatmap = np.maximum(heatmap, 0)
        heatmap = heatmap / (np.max(heatmap) + 1e-10)
        return heatmap


def draw_bounding_box(image, heatmap):
    heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    threshold = 0.9 * np.max(heatmap)
    binary_heatmap = (heatmap > threshold).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    binary_heatmap = cv2.erode(binary_heatmap, kernel, iterations=2)
    contours, _ = cv2.findContours(binary_heatmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image
    best_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(best_contour)
    side_length = max(w, h)
    x = x - (side_length - w) // 2
    y = y - (side_length - h) // 2
    x = max(0, x)
    y = max(0, y)
    side_length = min(side_length, image.shape[1] - x, image.shape[0] - y)
    output_image = image.copy()
    cv2.rectangle(output_image, (x, y), (x + side_length, y + side_length), (0, 0, 255), 2)
    return output_image


class CNN_TL_HBBOA(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        for param in self.model.features[:6]:
            for p in param.parameters():
                p.requires_grad = False
        num_ftrs = self.model.classifier.in_features
        self.model.classifier = nn.Linear(num_ftrs, num_classes)
        for param in self.model.parameters():
            if param.requires_grad:
                param.requires_grad = True

    def forward(self, x):
        return self.model(x)


device = "cuda" if torch.cuda.is_available() else "cpu"

@st.cache_resource
def load_model():
    model = CNN_TL_HBBOA().to(device)
    state = torch.load("best_brain_tumor_model.pth", map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def is_mri_image(pil_img):
    img = pil_img.convert("RGB")
    img_np = np.array(img)
    r, g, b = img_np[..., 0], img_np[..., 1], img_np[..., 2]
    if not (np.allclose(r, g, atol=10) and np.allclose(g, b, atol=10)):
        return False
    img_gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    img_eq = cv2.equalizeHist(img_gray)
    img_blur = cv2.GaussianBlur(img_eq, (5, 5), 0)
    _, img_bin = cv2.threshold(img_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(img_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    perimeter = cv2.arcLength(largest, True)
    if perimeter == 0 or area == 0:
        return False
    circularity = 4 * math.pi * area / (perimeter**2)
    img_area = img_gray.shape[0] * img_gray.shape[1]
    area_ratio = area / img_area
    if circularity < 0.4 or area_ratio < 0.15:
        return False
    hist = cv2.calcHist([img_gray], [0], None, [256], [0,256])
    hist_norm = hist / hist.sum()
    if hist_norm[:50].sum() > 0.8 or hist_norm[200:].sum() > 0.8:
        return False
    return True


transform_infer = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def predict_and_highlight(pil_img, model):
    pil_rgb = pil_img.convert("RGB")
    tensor = transform_infer(pil_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
    confidence = float(probabilities[0][predicted_class].item())
    grad_cam = GradCAM(model, model.model.features.norm5)
    heatmap = None
    if predicted_class == 1:
        heatmap = grad_cam.generate_heatmap(tensor, predicted_class)
        img_cv2 = cv2.cvtColor(np.array(pil_rgb), cv2.COLOR_RGB2BGR)
        highlighted = draw_bounding_box(img_cv2, heatmap)
        highlighted_rgb = cv2.cvtColor(highlighted, cv2.COLOR_BGR2RGB)
        return predicted_class, confidence, highlighted_rgb
    return predicted_class, confidence, np.array(pil_rgb)


# --------------------------------------------------------
# Frontend (Professional Interface)
# --------------------------------------------------------

st.markdown('<div class="header">Brain Tumor Detection System</div>', unsafe_allow_html=True)

st.markdown('<div class="upload-card">', unsafe_allow_html=True)
uploaded_file = st.file_uploader("Upload a brain MRI scan", type=["jpg", "jpeg", "png"])
st.markdown('</div>', unsafe_allow_html=True)

if uploaded_file:
    pil_img = Image.open(uploaded_file)

    st.markdown('<div class="image-container">', unsafe_allow_html=True)
    st.subheader("📌 Uploaded Image")
    st.image(pil_img, use_column_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    run = st.button("🔍 Run Tumor Detection")

    if run:
        with st.spinner("Analyzing MRI scan... Please wait..."):
            model = load_model()

            if not is_mri_image(pil_img):
                st.markdown('<div class="result-card danger-box">', unsafe_allow_html=True)
                st.error("❌ The uploaded image is NOT a valid MRI scan.")
                st.markdown('</div>',unsafe_allow_html=True)
            else:
                pred_class, conf, out_img = predict_and_highlight(pil_img, model)

                labels = {0: "NO TUMOR DETECTED", 1: "TUMOR DETECTED"}

                if pred_class == 1:
                    st.markdown('<div class="result-card danger-box">', unsafe_allow_html=True)
                    st.subheader("🔴 Tumor Detected")
                    st.write(f"Confidence: **{conf:.2f}**")
                else:
                    st.markdown('<div class="result-card success-box">', unsafe_allow_html=True)
                    st.subheader("🟢 No Tumor Detected")
                    st.write(f"Confidence: **{conf:.2f}**")

                st.markdown('</div>', unsafe_allow_html=True)

                st.markdown('<div class="image-container">', unsafe_allow_html=True)
                st.subheader("🖼️ Analysis Output")
                st.image(out_img, use_column_width=True)
                st.markdown('</div>', unsafe_allow_html=True)


# Footer
st.markdown('<div class="footer">© 2025 Brain Tumor Detection System</div>', unsafe_allow_html=True)
