import os
import time

from django.conf import settings
from django.http import StreamingHttpResponse, JsonResponse, FileResponse, Http404
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt

from . import services


def index(request):
    return render(request, "index.html", {
        "camera_status": "connected" if services.get_camera() is not None else "offline"
    })


def video_feed(request):
    return StreamingHttpResponse(
        services.gen_frames(),
        content_type='multipart/x-mixed-replace; boundary=frame'
    )


def detections_list(request):
    det_dir = services.DETECTIONS_DIR
    all_files = [f for f in os.listdir(det_dir) if f.lower().endswith('.jpg')]

    def _timestamp_key(name):
        try:
            base = os.path.splitext(name)[0]
            ts = base.split('_')[-1]
            return int(ts)
        except Exception:
            return 0

    # newest first (user view: most recent detection on top)
    sorted_files = sorted(all_files, key=_timestamp_key, reverse=True)
    return JsonResponse({"images": sorted_files})


def detection_image(request, filename):
    path = os.path.join(services.DETECTIONS_DIR, filename)
    if not os.path.exists(path):
        raise Http404
    return FileResponse(open(path, 'rb'), content_type='image/jpeg')


@csrf_exempt
def detect_api(request):
    if request.method != 'POST' or 'file' not in request.FILES:
        return JsonResponse({'error': 'No file uploaded'}, status=400)

    upload = request.FILES['file']
    filename = upload.name

    temp_path = os.path.join(settings.BASE_DIR, '.tmp_' + filename)
    with open(temp_path, 'wb+') as f:
        for chunk in upload.chunks():
            f.write(chunk)

    is_video = filename.lower().endswith(('.mp4', '.mov', '.webm'))
    frame = None

    if is_video:
        cap = services.cv2.VideoCapture(temp_path)
        success, frame = cap.read()
        cap.release()
        if not success or frame is None:
            os.remove(temp_path)
            return JsonResponse({'error': 'Could not read video'}, status=400)
    else:
        frame = services.cv2.imread(temp_path)
        if frame is None:
            os.remove(temp_path)
            return JsonResponse({'error': 'Could not read image'}, status=400)

    os.remove(temp_path)
    frame = services.resize_keep_ratio(frame)

    animals, remarks, annotated = services.inspect_frame(frame)
    if annotated is None and services.rf_model is None:
        return JsonResponse({'error': 'Model not available'}, status=503)

    ts = int(time.time())
    fname = f"detect_api_{ts}.jpg"
    out_path = os.path.join(services.DETECTIONS_DIR, fname)
    services.cv2.imwrite(out_path, annotated if annotated is not None else frame)

    return JsonResponse({
        'animals': animals,
        'remarks': remarks,
        'image_url': f'/detection_image/{fname}'
    })
