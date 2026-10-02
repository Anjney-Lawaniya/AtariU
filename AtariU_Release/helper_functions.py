import sys
import os
import numpy as np
import onnxruntime as ort

def getPath(f):
    if getattr(sys, 'frozen', False):
        b = sys._MEIPASS
    else:
        b = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(b, "models", f)

s9 = ort.InferenceSession(getPath("AtariU_9x9.onnx"), providers=["CPUExecutionProvider"])
s13 = ort.InferenceSession(getPath("AtariU_13x13.onnx"), providers=["CPUExecutionProvider"])
s19 = ort.InferenceSession(getPath("AtariU_19x19.onnx"), providers=["CPUExecutionProvider"])

def network_predictor(xIn, bSz=9):
    x = np.array(xIn, dtype=np.float32).reshape(1, 17, bSz, bSz)
    if bSz == 9:
        o = s9.run(None, {"input_9x9": x})
    elif bSz == 13:
        o = s13.run(None, {"input_13x13": x})
    else:
        o = s19.run(None, {"input_19x19": x})
    p = o[0][0].tolist()
    v = float(o[1][0][0])
    return p, v