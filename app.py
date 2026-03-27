import os
import sys
import time
import threading
import requests  # type: ignore
from twilio.rest import Client as TwilioClient  # type: ignore

from django.conf import settings  # type: ignore
from django.core.wsgi import get_wsgi_application  # type: ignore
from django.urls import path  # type: ignore
from django.core.management import execute_from_command_line  # type: ignore

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(BASE_DIR, 'detections'), exist_ok=True)

if not settings.configured:
    settings.configure(
        DEBUG=True,
        SECRET_KEY='your-secret-key',
        ROOT_URLCONF=__name__,
        MIDDLEWARE=['django.middleware.common.CommonMiddleware'],
        TEMPLATES=[
            {
                'BACKEND': 'django.template.backends.django.DjangoTemplates',
                'DIRS': [os.path.join(BASE_DIR, 'templates')],
            },
        ],
        STATIC_URL='/static/',
        STATICFILES_DIRS=[os.path.join(BASE_DIR, 'static')],
    )

import cv2  # type: ignore
from django.shortcuts import render  # type: ignore
from django.http import StreamingHttpResponse, JsonResponse, FileResponse, Http404  # type: ignore
from django.conf.urls.static import static  # type: ignore
from django.views.decorators.csrf import csrf_exempt  # type: ignore

# ---------------- CAMERA ----------------
CAMERA_SOURCE = 0

# ---------------- ROBOFLOW (LOCAL INFERENCE) ----------------
API_KEY = "mbuLIWa23pv6ZR9S6aI0"
MODEL_ID = "animal_detection-pztke/1"

API_CALL_EVERY_N_FRAMES = 5
MIN_CONFIDENCE = 0.20

# Per-class confidence overrides (lower = easier to detect)
# Use lowercase keys for case-insensitive matching
CLASS_MIN_CONFIDENCE = {
    "lion": 0.05,        # Very low threshold for lion
    "elephant": 0.15,
    "leopard": 0.12,     # Leopard stays as leopard (removed cheetah remap)
    "tiger": 0.15,
    "cheetah": 0.15,
    "bear": 0.15,
}

# Classes to skip (model artefact — '0' is an unnamed/unknown training label)
SKIP_CLASSES = {"0"}

print("Loading animal detection model (first run will download weights)...")
try:
    from inference import get_model  # type: ignore
    rf_model = get_model(model_id=MODEL_ID, api_key=API_KEY)
    print("Model loaded successfully - running LOCAL inference (no credits used)")
except Exception as e:
    rf_model = None
    print(f"Model load failed: {e}")

# ---------------- TWILIO ----------------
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
        client = TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

        client.messages.create(
            body=f"🚨 Animal Detected: {animal_label} ({confidence:.0%})",
            from_=TWILIO_FROM_NUMBER,
            to=TWILIO_TO_NUMBER
        )

    except Exception as e:
        print("Twilio error:", e)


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


def gen_frames():

    frame_count = 0
    last_preds = []
    last_save_ts = 0.0

    while True:

        cam = get_camera()

        with camera_lock:
            success, frame = cam.read()

        if not success:
            time.sleep(1)
            continue

        frame = resize_keep_ratio(frame)

        frame_count += 1

        # -------- CALL MODEL (LOCAL) --------
        if frame_count % API_CALL_EVERY_N_FRAMES == 0 and rf_model is not None:

            try:
                results = rf_model.infer(frame)
                raw_preds = results[0].predictions if results else []
                
                # Print ALL raw predictions (before filtering)
                if raw_preds:
                    raw_summary = [(p.class_name, f"{p.confidence:.2f}") for p in raw_preds]
                    print(f"[FRAME {frame_count}] Raw: {raw_summary}")
                else:
                    print(f"[FRAME {frame_count}] No detections")

                last_preds = []
                for p in raw_preds:
                    if p.class_name in SKIP_CLASSES:
                        print(f"  ✗ SKIP: {p.class_name} (in SKIP_CLASSES)")
                        continue
                    
                    # Use case-insensitive lookup for thresholds
                    class_lower = p.class_name.lower()
                    threshold = float(CLASS_MIN_CONFIDENCE.get(class_lower, MIN_CONFIDENCE))
                    conf = float(p.confidence)
                    
                    if conf < threshold:
                        print(f"  ✗ FILTER: {p.class_name} ({conf:.2f}) < {threshold:.2f}")
                        continue

                    # Normalise to Title Case
                    c_name = p.class_name.title()
                    
                    print(f"  ✓ ACCEPT: {c_name} ({conf:.2f})")

                    last_preds.append({
                        "class": c_name,
                        "confidence": p.confidence,
                        "x": p.x,
                        "y": p.y,
                        "width": p.width,
                        "height": p.height,
                    })
                    
            except Exception as e:
                print(f"[INFERENCE ERROR] {e}")
                import traceback
                traceback.print_exc()
                
        elif frame_count % API_CALL_EVERY_N_FRAMES == 0 and rf_model is None:
            print(f"[FRAME {frame_count}] Model not loaded")

        animal_found = False

        # -------- DRAW BOUNDING BOXES --------
        for pred in last_preds:

            if float(pred["confidence"]) < MIN_CONFIDENCE:
                continue

            animal_found = True

            x = int(pred["x"])
            y = int(pred["y"])
            w = int(pred["width"])
            h = int(pred["height"])

            x1 = int(x - w / 2)
            y1 = int(y - h / 2)
            x2 = int(x + w / 2)
            y2 = int(y + h / 2)

            label = pred["class"].title()   # Normalise to Title Case (Lion, Tiger...)
            conf = pred["confidence"]

            # --- Bounding box ---
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)

            # --- Label with solid background for readability ---
            tag = f"{label}  {conf*100:.1f}%"
            font = cv2.FONT_HERSHEY_SIMPLEX
            fscale, fthick = 0.65, 2
            (tw, th), _ = cv2.getTextSize(tag, font, fscale, fthick)
            pad = 4
            lx1, ly1 = x1, max(y1 - th - pad * 2, 0)
            lx2, ly2 = min(x1 + tw + pad * 2, frame.shape[1]), ly1 + th + pad * 2
            cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (0, 180, 0), -1)
            cv2.putText(frame, tag, (lx1 + pad, ly2 - pad),
                        font, fscale, (0, 0, 0), fthick)

        # -------- SNAPSHOT --------
        if animal_found and (time.time() - last_save_ts) > 5:

            ts = int(time.time())

            fname = f"animal_{ts}.jpg"

            path = os.path.join(BASE_DIR, "detections", fname)

            cv2.imwrite(path, frame)

            print("Snapshot saved:", path)

            last_save_ts = time.time()

            best = max(last_preds, key=lambda p: p["confidence"], default=None)

            if best:
                send_alert(best["class"], best["confidence"], fname)

        # -------- STREAM FRAME --------
        _, buffer = cv2.imencode(".jpg", frame)

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


# ---------------- DJANGO VIEWS ----------------

def index(request):

    return render(request, "index.html")


def video_feed(request):

    return StreamingHttpResponse(
        gen_frames(),
        content_type='multipart/x-mixed-replace; boundary=frame'
    )


def detections_list(request):

    det_dir = os.path.join(BASE_DIR, 'detections')

    all_files = [f for f in os.listdir(det_dir) if f.endswith('.jpg')]
    sorted_files = sorted(all_files, reverse=True)
    files = []
    # Using loop to get first 20 to avoid linter slicing issues
    for i in range(min(len(sorted_files), 20)):
        files.append(sorted_files[i])

    return JsonResponse({"images": files})


def detection_image(request, filename):

    path = os.path.join(BASE_DIR, "detections", filename)

    if not os.path.exists(path):
        raise Http404

    return FileResponse(open(path, "rb"), content_type="image/jpeg")


@csrf_exempt
def detect_api(request):
    if request.method != 'POST' or 'file' not in request.FILES:
        return JsonResponse({'error': 'No file uploaded'}, status=400)

    upload = request.FILES['file']
    filename = upload.name

    # Save temporarily to read with cv2
    temp_path = os.path.join(BASE_DIR, '.tmp_' + filename)
    with open(temp_path, 'wb+') as f:
        for chunk in upload.chunks():
            f.write(chunk)
            
    is_video = filename.lower().endswith(('.mp4', '.mov', '.webm'))
    
    frame = None
    if is_video:
        cap = cv2.VideoCapture(temp_path)
        success, frame = cap.read()
        cap.release()
        if not success:
            os.remove(temp_path)
            return JsonResponse({'error': 'Could not read video'}, status=400)
    else:
        frame = cv2.imread(temp_path)
        if frame is None:
            os.remove(temp_path)
            return JsonResponse({'error': 'Could not read image'}, status=400)
             
    os.remove(temp_path)

    frame = resize_keep_ratio(frame)

    animals = []
    remarks = "No animals detected."
    best_conf = 0
    best_class = None

    if rf_model is not None:
        try:
            results = rf_model.infer(frame)
            raw_preds = results[0].predictions if results else []
            
            counts = {}
            confs = {}
            
            for p in raw_preds:
                c_name = p.class_name.title()
                if c_name == 'Leopard':
                    c_name = 'Cheetah'
                if c_name in SKIP_CLASSES:
                    continue
                threshold = float(CLASS_MIN_CONFIDENCE.get(p.class_name, MIN_CONFIDENCE))
                if float(p.confidence) < threshold:
                    continue
                    
                if c_name not in counts:
                    counts[c_name] = 0
                    confs[c_name] = []
                counts[c_name] += 1
                confs[c_name].append(float(p.confidence))
                
                # Draw box
                x, y = int(p.x), int(p.y)
                w, h = int(p.width), int(p.height)
                x1 = int(x - w / 2)
                y1 = int(y - h / 2)
                x2 = int(x + w / 2)
                y2 = int(y + h / 2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
                
                tag = f"{c_name}  {p.confidence*100:.1f}%"
                font = cv2.FONT_HERSHEY_SIMPLEX
                fscale, fthick = 0.65, 2
                (tw, th), _ = cv2.getTextSize(tag, font, fscale, fthick)
                pad = 4
                lx1, ly1 = x1, max(y1 - th - pad * 2, 0)
                lx2, ly2 = min(x1 + tw + pad * 2, frame.shape[1]), ly1 + th + pad * 2
                cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (0, 180, 0), -1)
                cv2.putText(frame, tag, (lx1 + pad, ly2 - pad), font, fscale, (0, 0, 0), fthick)

                if float(p.confidence) > best_conf:
                    best_conf = float(p.confidence)
                    best_class = c_name
                
            for k, v in counts.items():
                avg_conf = sum(confs[k]) / len(confs[k])
                
                emoji = "🐾"
                kl = k.lower()
                if "lion" in kl: emoji = "🦁"
                elif "tiger" in kl: emoji = "🐯"
                elif "elephant" in kl: emoji = "🐘"
                elif "cheetah" in kl or "leopard" in kl: emoji = "🐆"
                elif "deer" in kl: emoji = "🦌"
                elif "bear" in kl: emoji = "🐻"
                elif "monkey" in kl: emoji = "🐒"
                elif "rhino" in kl: emoji = "🦏"
                
                animals.append({
                    "name": k,
                    "emoji": emoji,
                    "confidence": avg_conf,
                    "count": v
                })
                
            if best_class:
                remarks = f"A {best_class.lower()} was detected with {best_conf*100:.1f}% confidence."
                if len(animals) > 1:
                    remarks += f" Along with {len(animals)-1} other species."
                
        except Exception as e:
            print("Inference error:", e)
            return JsonResponse({'error': 'Inference failed'}, status=500)

    # Save to detections folder
    ts = int(time.time())
    fname = f"detect_api_{ts}.jpg"
    out_path = os.path.join(BASE_DIR, "detections", fname)
    cv2.imwrite(out_path, frame)

    return JsonResponse({
        'animals': animals,
        'remarks': remarks,
        'image_url': f'/detection_image/{fname}'
    })


urlpatterns = [
    path('', index),
    path('video_feed', video_feed),
    path('detections_list', detections_list),
    path('detection_image/<str:filename>', detection_image),
    path('detect', detect_api),
] + static(settings.STATIC_URL, document_root=settings.STATICFILES_DIRS[0])

application = get_wsgi_application()

if __name__ == "__main__":
    execute_from_command_line(sys.argv)