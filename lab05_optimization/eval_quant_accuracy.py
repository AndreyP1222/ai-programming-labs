from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def imread(path):
    buf = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def preprocess(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    arr = (resized.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype=np.float32)


def load_test():
    data = json.loads((ROOT / "data" / "splits_manifest.json").read_text(encoding="utf-8"))
    items = data.get("splits", data)["test"]
    out = []
    for it in items:
        p = Path(it["path"])
        found = next((c for c in [p, ROOT / "data" / "raw" / p, ROOT / p] if c.exists()), None)
        if found is not None:
            out.append((found, it["label"]))
    return out


def predict_all(model_path, images):
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return [int(np.argmax(sess.run(None, {name: x})[0][0])) for x in images]


def main():
    items = load_test()
    classes = sorted({lbl for _, lbl in items})
    y_true = [classes.index(lbl) for _, lbl in items]
    images = [preprocess(imread(p)) for p, _ in items]
    results = {}

    print(f"=== LAB 5 QUANTIZATION ACCURACY (test, {len(items)} images) ===")
    for arch in ["weather_cnn", "mobilenet_v3_small"]:
        fp32 = ROOT / "models" / "onnx" / f"{arch}.onnx"
        int8 = ROOT / "models" / "onnx_quant" / f"{arch}_int8_dyn.onnx"
        if not (fp32.exists() and int8.exists()):
            print(f"[SKIP] {arch}: немає файлів моделей")
            continue
        p32 = predict_all(fp32, images)
        p8 = predict_all(int8, images)
        entry = {
            "fp32_accuracy": accuracy_score(y_true, p32),
            "fp32_macro_f1": f1_score(y_true, p32, average="macro"),
            "int8_accuracy": accuracy_score(y_true, p8),
            "int8_macro_f1": f1_score(y_true, p8, average="macro"),
            "changed_predictions": int(sum(a != b for a, b in zip(p32, p8))),
        }
        results[arch] = entry
        print(f"{arch:18s} | FP32: acc={entry['fp32_accuracy']:.4f} "
              f"F1={entry['fp32_macro_f1']:.4f} | INT8: acc={entry['int8_accuracy']:.4f} "
              f"F1={entry['int8_macro_f1']:.4f} | змінених прогнозів: {entry['changed_predictions']}")

    out = ROOT / "reports" / "lab05_quant_accuracy.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()