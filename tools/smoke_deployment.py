"""Exercise the cloud runtime without the training stack or external services."""
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import onnxruntime as ort
import supervision as sv
from poultryguard import config
from poultryguard.config import Settings
from poultryguard.database import DB
from poultryguard.detector_onnx import OnnxDetector
from poultryguard.pipeline import Pipeline

print(f"Python {sys.version}")
print(f"OpenCV {cv2.__version__}, NumPy {np.__version__}, ONNX Runtime {ort.__version__}")
print(f"Supervision {sv.__version__}")
started = time.perf_counter()
print("Starting cloud pipeline initialization...", flush=True)
frame = np.zeros((640, 640, 3), dtype=np.uint8)
assert cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).shape == frame.shape
pipeline = Pipeline(settings=Settings(), db=DB(":memory:"))
print(f"Pipeline ready in {time.perf_counter() - started:.1f}s; running blank frame...", flush=True)
assert pipeline.detector.__class__.__name__ == "OnnxDetector"
result = pipeline.process_frame(frame, now=0.0)
assert result.annotated.shape == frame.shape
assert result.count >= 0
pipeline.reset_tracks()
activity_detector = OnnxDetector(Settings(), config.ACTIVITY_ONNX)
activity_classes = {str(name).lower() for name in activity_detector.names.values()}
assert activity_classes == set(config.ACTIVITY_CLASSES), (
    f"Activity model classes mismatch: {sorted(activity_classes)}"
)
activity_result = activity_detector.detect(frame)
assert isinstance(activity_result, list)
print(f"Both source-specific ONNX models passed inference in {time.perf_counter() - started:.1f}s; starting Streamlit...", flush=True)
app_path = Path(__file__).resolve().parents[1] / "app.py"
with socket.socket() as probe:
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
server = subprocess.Popen(
    [sys.executable, "-m", "streamlit", "run", str(app_path),
     "--server.headless=true", f"--server.port={port}", "--browser.gatherUsageStats=false"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
try:
    deadline = time.monotonic() + 45
    response = None
    while time.monotonic() < deadline and server.poll() is None:
        try:
            response = urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2)
            if response.status == 200:
                break
        except Exception:
            time.sleep(0.25)
    assert server.poll() is None, "Streamlit process exited before becoming healthy"
    assert response is not None and response.status == 200, "Streamlit health check did not return HTTP 200"
finally:
    server.terminate()
    try:
        server.wait(timeout=10)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait(timeout=5)
assert "torch" not in sys.modules and "ultralytics" not in sys.modules
print("Cloud imports, ByteTrack, CPU ONNX inference and Streamlit HTTP startup passed.")
