import onnxruntime as ort
from PIL import Image
import numpy as np
from io import BytesIO
from urllib import request

def download_image(url):
    with request.urlopen(url, timeout=30) as response:
        return Image.open(BytesIO(response.read())).convert("RGB")

def prepare_image(image):
    image = image.resize((200, 200), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return np.transpose(array, (2, 0, 1))[None, ...]

# 1. Load model
session = ort.InferenceSession("hair_classifier_v1.onnx", providers=["CPUExecutionProvider"])

# 2. Prepare image
SAMPLE_URL = "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
tensor = prepare_image(download_image(SAMPLE_URL))

print(f"Q3 Answer (First Value): {tensor[0, 0, 0, 0]:.3f}")

# 3. Run Inference
output = session.run(["output"], {"input": tensor})[0]
print(f"Q4 Answer (Probability): {output[0][0]:.3f}")