import os
import uuid
from collections import Counter

import cv2
from flask import Flask, render_template, request, url_for, flash, redirect
from werkzeug.utils import secure_filename
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "smart-traffic-local-key")
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

ALLOWED_IMAGES = {"jpg", "jpeg", "png", "webp"}
ALLOWED_VIDEOS = {"mp4", "avi", "mov", "mkv"}

model = None


def load_model():
    global model

    if model is None:
        if os.path.exists(MODEL_PATH):
            model = YOLO(MODEL_PATH)
        else:
            model = YOLO("yolov8n.pt")

    return model


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        detector = load_model()
        if detector is None:
            flash(
                "Model belum ditemukan. Letakkan best.pt di folder yang sama dengan app.py."
            )
            return redirect(url_for("index"))

        uploaded = request.files.get("file")
        if not uploaded or not uploaded.filename:
            flash("Pilih gambar atau video terlebih dahulu.")
            return redirect(url_for("index"))

        original_name = secure_filename(uploaded.filename)
        ext = original_name.rsplit(".", 1)[-1].lower() if "." in original_name else ""
        is_image = ext in ALLOWED_IMAGES
        is_video = ext in ALLOWED_VIDEOS
        if not (is_image or is_video):
            flash(
                "Format tidak didukung. Gunakan JPG, PNG, WEBP, MP4, AVI, MOV, atau MKV."
            )
            return redirect(url_for("index"))

        unique = uuid.uuid4().hex[:10]
        saved_name = f"{unique}_{original_name}"
        input_path = os.path.join(UPLOAD_DIR, saved_name)
        uploaded.save(input_path)

        try:
            if is_image:
                predictions = detector.predict(input_path, conf=0.35, verbose=False)
                prediction = predictions[0]
                output_name = f"hasil_{unique}.jpg"
                output_path = os.path.join(OUTPUT_DIR, output_name)
                cv2.imwrite(output_path, prediction.plot())

                counts = Counter()
                for box in prediction.boxes:
                    class_id = int(box.cls[0])
                    counts[detector.names[class_id]] += 1

                result = {
                    "kind": "image",
                    "media_url": url_for("static_output", filename=output_name),
                    "counts": dict(counts),
                    "total": sum(counts.values()),
                    "source": original_name,
                }
            else:
                cap = cv2.VideoCapture(input_path)
                if not cap.isOpened():
                    raise ValueError("Video tidak dapat dibuka.")

                fps = cap.get(cv2.CAP_PROP_FPS)
                if not fps or fps <= 0:
                    fps = 25
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                output_name = f"hasil_{unique}.mp4"
                output_path = os.path.join(OUTPUT_DIR, output_name)
                writer = cv2.VideoWriter(
                    output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                )
                counts = Counter()
                frames = 0

                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    pred = detector.predict(frame, conf=0.35, verbose=False)[0]
                    for box in pred.boxes:
                        counts[detector.names[int(box.cls[0])]] += 1
                    writer.write(pred.plot())
                    frames += 1

                cap.release()
                writer.release()
                if frames == 0:
                    raise ValueError("Tidak ada frame yang dapat dibaca dari video.")

                result = {
                    "kind": "video",
                    "media_url": url_for("static_output", filename=output_name),
                    "counts": dict(counts),
                    "total": sum(counts.values()),
                    "source": original_name,
                    "frames": frames,
                }
        except Exception as exc:
            flash(f"Gagal memproses file: {exc}")
            return redirect(url_for("index"))

    return render_template(
        "index.html", result=result, model_ready=load_model() is not None
    )


@app.route("/outputs/<path:filename>")
def static_output(filename):
    from flask import send_from_directory

    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
