import os
import uuid
import subprocess
from flask import Flask, request, send_from_directory, jsonify
import cv2
import numpy as np

app = Flask(__name__)

UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def cartoonize_frame(frame: np.ndarray) -> np.ndarray:
    # Resize for free-tier speed & RAM safety
    h, w = frame.shape[:2]
    target_w = 640
    if w > target_w:
        scale = target_w / float(w)
        frame = cv2.resize(frame, (target_w, int(h * scale)), interpolation=cv2.INTER_AREA)

    # Color smoothing + edge cartoon lines
    color = cv2.bilateralFilter(frame, d=7, sigmaColor=75, sigmaSpace=75)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, blockSize=9, C=2
    )
    edges_color = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return cv2.bitwise_and(color, edges_color)


@app.route("/")
def home():
    return send_from_directory(".", "index.html")


@app.route("/api/cartoonize", methods=["POST"])
def cartoonize_video():
    if "video" not in request.files:
        return jsonify({"error": "Video file dao"}), 400

    file = request.files["video"]
    if not file.filename:
        return jsonify({"error": "Filename valid na"}), 400

    job_id = str(uuid.uuid4())[:8]
    raw_path = os.path.join(UPLOAD_DIR, f"{job_id}_in.mp4")
    temp_avi = os.path.join(OUTPUT_DIR, f"{job_id}_raw.avi")
    final_mp4 = os.path.join(OUTPUT_DIR, f"{job_id}_cartoon.mp4")

    file.save(raw_path)

    cap = cv2.VideoCapture(raw_path)
    if not cap.isOpened():
        return jsonify({"error": "Video open kora jayni"}), 400

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    fps = min(max(fps, 8.0), 20.0)

    ret, first_frame = cap.read()
    if not ret:
        cap.release()
        return jsonify({"error": "Video frame pora jayni"}), 400

    first_out = cartoonize_frame(first_frame)
    out_h, out_w = first_out.shape[:2]

    writer = cv2.VideoWriter(
        temp_avi, cv2.VideoWriter_fourcc(*"XVID"), fps, (out_w, out_h)
    )
    writer.write(first_out)

    frame_count = 1
    max_frames = 200  # ~10-15s safety cap for Render free
    while frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(cartoonize_frame(frame))
        frame_count += 1

    cap.release()
    writer.release()

    # Re-encode to browser-friendly H.264 MP4
    cmd = [
        "ffmpeg", "-y", "-i", temp_avi,
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
        "-pix_fmt", "yuv420p", final_mp4
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return jsonify({"download_url": f"/outputs/{job_id}_cartoon.mp4", "frames": frame_count})


@app.route("/outputs/<path:filename>")
def get_output(filename):
    return send_from_directory(OUTPUT_DIR, filename, as_attachment=True)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
