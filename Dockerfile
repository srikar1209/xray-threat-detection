# The screening API, without PyTorch:   docker build -t xray . && docker run -p 8000:8000 xray
FROM python:3.12-slim
WORKDIR /srv
RUN pip install --no-cache-dir numpy opencv-python-headless onnxruntime fastapi uvicorn python-multipart
COPY xray_threat xray_threat
COPY ui/api.py ui/api.py
COPY models/inspector.json models/drift.json models/segmenter.onnx models/detector_v3.onnx models/
RUN useradd -m app && mkdir logs && chown -R app /srv
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "ui.api:app", "--host", "0.0.0.0", "--port", "8000"]
