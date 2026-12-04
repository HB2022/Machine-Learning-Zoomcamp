# Homework 9: Serverless Deep Learning

**Cohort:** ML Zoomcamp 2026

This file contains my submission for Homework 9. I used the provided ONNX model and assets, performed local inference, and tested the AWS Lambda-compatible handler inside a Docker container.

## Asset Download and Verification

I downloaded the frozen ONNX model, its external data file, and the sample image.

```powershell
$PREFIX = "[https://github.com/alexeygrigorev/large-datasets/releases/download/hairstyle](https://github.com/alexeygrigorev/large-datasets/releases/download/hairstyle)"
Invoke-WebRequest -Uri "$PREFIX/hair_classifier_v1.onnx.data" -OutFile "hair_classifier_v1.onnx.data"
Invoke-WebRequest -Uri "$PREFIX/hair_classifier_v1.onnx" -OutFile "hair_classifier_v1.onnx"
Invoke-WebRequest -Uri "[https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg](https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg)" -OutFile "sample.jpeg"
```

I verified the checksums with `Get-FileHash -Algorithm SHA256`:

- **ONNX Model:** `2B1ADCB51745B73609AC7EFEBF3B6199483A931ED6DFE35AB925978F4357C2D8`
- **ONNX Data:** `6BA88582D6098A535F918D9A56AD23800F919AD7BD5AAD67E5B2BB3E289E5A7E`
- **Sample Image:** `6B3AE4003B5B6D54B51EE4D5FC5F183126BB1BE0BF7066E5A846785FDCBFD2F5`

## Questions 1 & 2

### Question 1 — Look at the ONNX graph
Using `onnxruntime.InferenceSession`, I inspected the graph nodes. The output node name is:
- **Answer:** `output`

### Question 2 — Target size
Looking at the provided `prepare_image` function, the image is resized using `image.resize((200, 200), ...)`.
- **Answer:** `200x200`

## Local Inference (Questions 3 & 4)

I wrote a Python script (`test_model.py`) to replicate the preprocessing and run inference locally on the CPU.

```python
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

session = ort.InferenceSession("hair_classifier_v1.onnx", providers=["CPUExecutionProvider"])
SAMPLE_URL = "[https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg](https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg)"
tensor = prepare_image(download_image(SAMPLE_URL))

print(f"Q3 Answer (First Value): {tensor[0, 0, 0, 0]:.3f}")
output = session.run(["output"], {"input": tensor})[0]
print(f"Q4 Answer (Probability): {output[0][0]:.3f}")
```

**Output:**

```text
Q3 Answer (First Value): -1.056
Q4 Answer (Probability): 0.728
```

### Question 3 — Normalized input
- **Answer:** `-1.056`

### Question 4 — Local ONNX inference
- **Answer:** `0.728`

## Lambda Container (Questions 5 & 6)

### Question 5 — Lambda configuration
Looking at the first line of the provided `Dockerfile`, the base image is:
`FROM public.ecr.aws/lambda/python:3.13@sha256:0fc65...`
- **Answer:** `public.ecr.aws/lambda/python:3.13`

### Question 6 — Invoke the container
I built the Docker image and ran it locally, invoking it via a POST request to port 9000.

```powershell
# Build
docker build -t mlzoomcamp-2026-serverless .

# Run
docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless

# Invoke (from a second terminal)
curl.exe -s -XPOST 'http://localhost:9000/2015-03-31/functions/function/invocations' -H 'Content-Type: application/json' -d '{\"image_url\":\"[https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg](https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg)\"}'
```

The response body returned a JSON string containing the `straight_probability`. It matches the local CPU inference exactly.
- **Answer:** `0.728`

## Summary of Answers

| Question | Answer |
| :--- | :--- |
| **Q1. ONNX Output Node** | `output` |
| **Q2. Target Size** | `200x200` |
| **Q3. Normalized Input** | `-1.056` |
| **Q4. Local ONNX Inference** | `0.728` |
| **Q5. Lambda Base Image** | `public.ecr.aws/lambda/python:3.13` |
| **Q6. Container Probability** | `0.728` |