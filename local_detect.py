import json
import numpy as np
import keras
import j1939_common as C

with open("calibration.json") as f:
    CALIB = json.load(f)

Q = {"med": np.array(CALIB["med"], dtype="float32"), "iqr": np.array(CALIB["iqr"], dtype="float32")}
THRESH = CALIB["thresholds"]["hybrid"]

AE_MODEL = keras.models.load_model("ae_dual.keras", custom_objects={"PositionalEncoding": C.PositionalEncoding})
CLF_MODEL = keras.models.load_model("clf.keras", custom_objects={"PositionalEncoding": C.PositionalEncoding})


def detect_window(cat, num_p, num_t, viol):
    """
    Single window inference:
      cat: (32, 6) int32, num_p: (32, 8) float32, num_t: (32, 7) float32, viol: (32,) int32
    """
    batch = {
        "cat": cat[None, ...].astype("int32"),
        "num_p": num_p[None, ...].astype("float32"),
        "num_t": num_t[None, ...].astype("float32"),
        "viol": viol[None, ...].astype("int32"),
    }
    E = C.per_frame_errors(AE_MODEL, batch, batch_size=1)
    score = float(C.window_scores(E, Q)["hybrid"][0])
    is_attack = score > THRESH

    family_id = 0
    if is_attack:
        logits = CLF_MODEL.predict(C.xs(batch), batch_size=1, verbose=0)[0]
        family_id = int(np.argmax(logits)) + 1

    return {
        "is_attack": is_attack,
        "hybrid_score": round(score, 4),
        "threshold": round(THRESH, 4),
        "tp_violation": bool(np.max(viol) > 0),
        "predicted_family_id": family_id,
    }
