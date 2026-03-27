"""
Extract actual class names from the loaded model object.
"""
import sys, os
os.environ["CORE_MODEL_SAM_ENABLED"] = "False"
os.environ["CORE_MODEL_SAM3_ENABLED"] = "False"
os.environ["CORE_MODEL_GAZE_ENABLED"] = "False"
os.environ["CORE_MODEL_YOLO_WORLD_ENABLED"] = "False"

import warnings
warnings.filterwarnings("ignore")

# Redirect stderr to suppress all warnings during import
import io
sys.stderr = io.StringIO()

from inference import get_model
sys.stderr = sys.__stderr__  # restore

API_KEY = "mbuLIWa23pv6ZR9S6aI0"

for model_id in ["animal_detection-pztke/1", "wild-animals-bjj7l-qv7ps/1"]:
    print(f"\n=== {model_id} ===")
    try:
        sys.stderr = io.StringIO()
        m = get_model(model_id=model_id, api_key=API_KEY)
        sys.stderr = sys.__stderr__

        # Try to get class names from various attributes
        for attr in ["class_names", "classes", "_class_names", "config"]:
            val = getattr(m, attr, None)
            if val is not None:
                print(f"  {attr}: {val}")
                break

        # Also inspect the model object
        attrs = [a for a in dir(m) if "class" in a.lower() and not a.startswith("__")]
        print(f"  class-related attrs: {attrs}")

        # Try a dummy inference
        import numpy as np
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        print(f"  Testing inference...")
        res = m.infer(img)
        print(f"  Inference result: {res}")

    except Exception as e:
        sys.stderr = sys.__stderr__
        import traceback
        print(f"  ERROR: {e}")
        traceback.print_exc()
