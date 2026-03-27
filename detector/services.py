import os
import time
import threading

import cv2  # type: ignore
from django.conf import settings

try:
    from inference import get_model  # type: ignore
except ImportError:
    get_model = None

BASE_DIR = settings.BASE_DIR
DETECTIONS_DIR = os.path.join(BASE_DIR, 'detections')
os.makedirs(DETECTIONS_DIR, exist_ok=True)

CAMERA_SOURCE = 0
API_KEY = "mbuLIWa23pv6ZR9S6aI0"
MODEL_ID = "animal_detection-pztke/1"
API_CALL_EVERY_N_FRAMES = 5
MIN_CONFIDENCE = 0.20
CLASS_MIN_CONFIDENCE = {
    "lion": 0.10,
    "Lion": 0.10,
}
SKIP_CLASSES = {"0"}

TWILIO_ENABLED = False
TWILIO_ACCOUNT_SID = "ACxxxxxxxx"
TWILIO_AUTH_TOKEN = "token"
TWILIO_FROM_NUMBER = "+123456789"
TWILIO_TO_NUMBER = "+91xxxxxxxxxx"

camera = None
camera_lock = threading.Lock()


def send_alert(animal_label, confidence, image_filename):
    if not TWILIO_ENABLED:
        return

    try:
        from twilio.rest import Client as TwilioClient  # type: ignore
        client = TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        client.messages.create(
            body=f"🚨 Animal Detected: {animal_label} ({confidence:.0%})",
            from_=TWILIO_FROM_NUMBER,
            to=TWILIO_TO_NUMBER
        )
    except Exception as e:
        print("Twilio error:", e)


def get_model_instance():
    if get_model is None:
        return None
    try:
        model = get_model(model_id=MODEL_ID, api_key=API_KEY)
        print("Model loaded successfully - running LOCAL inference (no credits used)")
        return model
    except Exception as e:
        print(f"Model load failed: {e}")
        return None


rf_model = get_model_instance()


def get_camera():

    global camera
    with camera_lock:
        if camera is None or not camera.isOpened():
            camera = cv2.VideoCapture(CAMERA_SOURCE)
    return camera


def resize_keep_ratio(frame):
    h, w = frame.shape[:2]
    scale = 640 / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(frame, (new_w, new_h))


def _normalize_predictions(raw_preds):
    preds = []
    for p in raw_preds:
        if p.class_name in SKIP_CLASSES:
            continue
        threshold = float(CLASS_MIN_CONFIDENCE.get(p.class_name, MIN_CONFIDENCE))
        if float(p.confidence) < threshold:
            continue
        c_name = p.class_name.title()
        if c_name == 'Leopard':
            c_name = 'Cheetah'
        preds.append({
            "class": c_name,
            "confidence": float(p.confidence),
            "x": p.x,
            "y": p.y,
            "width": p.width,
            "height": p.height,
        })
    return preds


def gen_frames():
    frame_count = 0
    last_preds = []
    last_save_ts = 0.0
    recent_classes = []
    last_detected_class = None
    consecutive_count = 0

    while True:
        cam = get_camera()
        with camera_lock:
            success, frame = cam.read()

        if not success or frame is None:
            time.sleep(1)
            continue

        frame = resize_keep_ratio(frame)
        frame_count += 1

        if frame_count % API_CALL_EVERY_N_FRAMES == 0 and rf_model is not None:
            try:
                results = rf_model.infer(frame)
                raw_preds = results[0].predictions if results else []
                if raw_preds:
                    raw_summary = [(p.class_name, f"{p.confidence:.0%}") for p in raw_preds]
                    print(f"[RAW] {raw_summary}")
                else:
                    print("[LOCAL] No animals detected this frame")

                last_preds = _normalize_predictions(raw_preds)
                if last_preds:
                    labels = [f"{p['class']} {p['confidence']:.0%}" for p in last_preds]
                    print(f"[DETECTED] {labels}")
                    
                    # Update recent classes
                    current_classes = [p['class'] for p in last_preds]
                    recent_classes.extend(current_classes)
                    recent_classes = recent_classes[-10:]  # Keep last 10 detections
                    
                    # Get best class
                    best_pred = max(last_preds, key=lambda p: p['confidence'])
                    best_class = best_pred['class']
                    
                    if best_class == last_detected_class:
                        consecutive_count += 1
                    else:
                        last_detected_class = best_class
                        consecutive_count = 1
            except Exception as e:
                print(f"[INFERENCE ERROR] {e}")

        animal_found = consecutive_count >= 2  # Only save snapshots if detected consecutively

        # Draw bounding boxes if there are predictions
        for pred in last_preds:
            if float(pred["confidence"]) < MIN_CONFIDENCE:
                continue
            x = int(pred["x"])
            y = int(pred["y"])
            w = int(pred["width"])
            h = int(pred["height"])
            x1 = int(x - w / 2)
            y1 = int(y - h / 2)
            x2 = int(x + w / 2)
            y2 = int(y + h / 2)

            label = pred["class"].title()
            conf = pred["confidence"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)

            tag = f"{label}  {conf*100:.1f}%"
            font = cv2.FONT_HERSHEY_SIMPLEX
            fscale, fthick = 0.65, 2
            (tw, th), _ = cv2.getTextSize(tag, font, fscale, fthick)
            pad = 4
            lx1, ly1 = x1, max(y1 - th - pad * 2, 0)
            lx2, ly2 = min(x1 + tw + pad * 2, frame.shape[1]), ly1 + th + pad * 2
            cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (0, 180, 0), -1)
            cv2.putText(frame, tag, (lx1 + pad, ly2 - pad), font, fscale, (0, 0, 0), fthick)

        if animal_found and (time.time() - last_save_ts) > 5:
            ts = int(time.time())
            fname = f"animal_{ts}.jpg"
            path = os.path.join(DETECTIONS_DIR, fname)
            best = max(last_preds, key=lambda p: p['confidence'], default=None)
            if best:
                # Crop to the best detected animal
                x = int(best["x"])
                y = int(best["y"])
                w = int(best["width"])
                h = int(best["height"])
                x1 = max(0, int(x - w / 2))
                y1 = max(0, int(y - h / 2))
                x2 = min(frame.shape[1], int(x + w / 2))
                y2 = min(frame.shape[0], int(y + h / 2))
                cropped_frame = frame[y1:y2, x1:x2]
                cv2.imwrite(path, cropped_frame)
                print("Snapshot saved:", path)
                last_save_ts = time.time()
                send_alert(best['class'], best['confidence'], fname)

        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


def inspect_frame(image):
    animals = []
    remarks = "No animals detected."
    best_conf = 0
    best_class = None

    results = []
    if rf_model is not None:
        try:
            results = rf_model.infer(image)
        except Exception as e:
            print("Inference error:", e)
            return animals, remarks, None

    raw_preds = results[0].predictions if results else []
    raw_preds = [] if raw_preds is None else raw_preds

    stats = {}
    for p in raw_preds:
        c_name = p.class_name.title()
        if c_name == 'Leopard':
            c_name = 'Cheetah'
        if p.class_name in SKIP_CLASSES:
            continue
        threshold = float(CLASS_MIN_CONFIDENCE.get(p.class_name, MIN_CONFIDENCE))
        if float(p.confidence) < threshold:
            continue

        stats.setdefault(c_name, {'count': 0, 'confs': []})
        stats[c_name]['count'] += 1
        stats[c_name]['confs'].append(float(p.confidence))

        x, y, w, h = int(p.x), int(p.y), int(p.width), int(p.height)
        x1 = int(x - w / 2)
        y1 = int(y - h / 2)
        x2 = int(x + w / 2)
        y2 = int(y + h / 2)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 0), 2)

        tag = f"{c_name}  {p.confidence * 100:.1f}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        fscale, fthick = 0.65, 2
        (tw, th), _ = cv2.getTextSize(tag, font, fscale, fthick)
        pad = 4
        lx1, ly1 = x1, max(y1 - th - pad * 2, 0)
        lx2, ly2 = min(x1 + tw + pad * 2, image.shape[1]), ly1 + th + pad * 2
        cv2.rectangle(image, (lx1, ly1), (lx2, ly2), (0, 180, 0), -1)
        cv2.putText(image, tag, (lx1 + pad, ly2 - pad), font, fscale, (0, 0, 0), fthick)

        if float(p.confidence) > best_conf:
            best_conf = float(p.confidence)
            best_class = c_name

    for species, info in stats.items():
        avg_conf = sum(info['confs']) / len(info['confs'])
        emoji = '🐾'
        kl = species.lower()
        if 'lion' in kl:
            emoji = '🦁'
        elif 'tiger' in kl:
            emoji = '🐯'
        elif 'elephant' in kl:
            emoji = '🐘'
        elif 'cheetah' in kl or 'leopard' in kl:
            emoji = '🐆'
        elif 'deer' in kl:
            emoji = '🦌'
        elif 'bear' in kl:
            emoji = '🐻'
        elif 'monkey' in kl:
            emoji = '🐒'
        elif 'rhino' in kl:
            emoji = '🦏'

        animals.append({
            'name': species,
            'emoji': emoji,
            'confidence': avg_conf,
            'count': info['count'],
        })

    if best_class:
        remarks = f"A {best_class.lower()} was detected with {best_conf * 100:.1f}% confidence."
        if len(animals) > 1:
            remarks += f" Along with {len(animals)-1} other species."

    return animals, remarks, image
