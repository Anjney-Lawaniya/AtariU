import os
import sys
import numpy as np
import onnxruntime as ort


def getPath(f):
    if getattr(sys, "frozen", False):
        b = sys._MEIPASS
    else:
        b = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(b, "models", f)


s9 = ort.InferenceSession(getPath("AtariU_9x9.onnx"), providers=["CPUExecutionProvider"])
s13 = ort.InferenceSession(getPath("AtariU_13x13.onnx"), providers=["CPUExecutionProvider"])
s19 = ort.InferenceSession(getPath("AtariU_19x19.onnx"), providers=["CPUExecutionProvider"])

in9 = s9.get_inputs()[0].name
in13 = s13.get_inputs()[0].name
in19 = s19.get_inputs()[0].name


def network_predictor(xIn, bSz=9):
    x = np.array(xIn, dtype=np.float32).reshape(1, 17, bSz, bSz)
    if bSz == 9:
        o = s9.run(None, {in9: x})
    elif bSz == 13:
        o = s13.run(None, {in13: x})
    else:
        o = s19.run(None, {in19: x})

    logits = o[0][0].astype(np.float64)
    exp_logits = np.exp(logits - np.max(logits))
    p = (exp_logits / np.sum(exp_logits)).tolist()

    v = float(o[1][0][0])

    if bSz == 19:
        v = max(-1.0, min(1.0, 2.0 * v - 1.0))

    return p, v
