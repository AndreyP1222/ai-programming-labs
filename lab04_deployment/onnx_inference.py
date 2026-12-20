from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def describe(values, skip=()):
    rows = []
    for v in values:
        if v.name in skip:
            continue
        t = v.type.tensor_type
        dims = [d.dim_param if d.dim_param else d.dim_value for d in t.shape.dim]
        rows.append((v.name, onnx.TensorProto.DataType.Name(t.elem_type), dims))
    return rows


def preprocess(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    arr = (resized.astype(np.float32) / 255.0 - MEAN) / STD
    return np.expand_dims(arr.transpose(2, 0, 1), 0).astype(np.float32)


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def load_test_items():
    data = json.loads((ROOT / "data" / "splits_manifest.json").read_text(encoding="utf-8"))
    items = data.get("splits", data)["test"]
    out = []
    for it in items:
        p = Path(it["path"])
        found = next((c for c in [p, ROOT / "data" / "raw" / p, ROOT / p] if c.exists()), None)
        if found is not None:
            out.append((found, it["label"]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="mobilenet_v3_small",
                        choices=["weather_cnn", "mobilenet_v3_small"])
    args = parser.parse_args()
    path = ROOT / "models" / "onnx" / f"{args.arch}.onnx"

    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    init = {i.name for i in model.graph.initializer}
    print("=== ONNX CHECK ===")
    print(f"Файл: {path.name} | check_model: OK")
    print(f"IR version: {model.ir_version} | opset: {model.opset_import[0].version} "
          f"| вузлів у графі: {len(model.graph.node)}")
    for name, dtype, dims in describe(model.graph.input, skip=init):
        print(f"Вхід : {name} | {dtype} | {dims}")
    for name, dtype, dims in describe(model.graph.output):
        print(f"Вихід: {name} | {dtype} | {dims}")

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    items = load_test_items()
    classes = sorted({lbl for _, lbl in items})
    correct, shown = 0, 0
    print("\n=== STANDALONE ONNX RUNTIME INFERENCE (без PyTorch) ===")
    for p, label in items:
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        logits = sess.run([out_name], {in_name: preprocess(frame)})[0][0]
        probs = softmax(logits)
        pred = classes[int(np.argmax(probs))]
        correct += int(pred == label)
        if shown < 5:
            print(f"{p.name:20s} | true={label:8s} | pred={pred:8s} | conf={probs.max():.3f}")
            shown += 1
    print(f"Test accuracy (ONNX Runtime): {correct / len(items):.4f} "
          f"({correct}/{len(items)})")

    try:
        batch = np.concatenate(
            [preprocess(cv2.imread(str(items[i][0]))) for i in range(4)], axis=0)
        out = sess.run([out_name], {in_name: batch})[0]
        print(f"Перевірка batch=4: вихід {out.shape} -> динамічна вісь batch працює")
    except Exception as e:
        print(f"Перевірка batch=4: помилка (імовірно, статичний batch): {type(e).__name__}")


if __name__ == "__main__":
    main()