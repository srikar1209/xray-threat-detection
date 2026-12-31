FROM python:3.12-slim
WORKDIR /srv
RUN pip install --no-cache-dir numpy opencv-python-headless onnxruntime fastapi uvicorn python-multipart
COPY xray_threat/__init__.py xray_threat/inspector.py xray_threat/bagcrop.py xray_threat/drift.py xray_threat/fusion.py xray_threat/metrics.py xray_threat/detector.py xray_threat/taxonomy.py xray_threat/
COPY api api
COPY models/inspector.json models/drift.json models/segmenter.onnx models/detector_v3.onnx models/
RUN useradd -m app && mkdir logs && chown -R app /srv
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
