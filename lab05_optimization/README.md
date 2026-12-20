# Лабораторна робота №5 — Квантування, профілювання та інтеграція AI-системи

## Короткий опис
Виконано оптимізацію моделей класифікації погодних умов (`weather_cnn`, `mobilenet_v3_small`) з ЛР №4 за допомогою динамічного квантування INT8 (`onnxruntime.quantization`), побудовано наскрізний OpenCV-конвеєр (`джерело даних → preprocess → inference → postprocessing → результат`) та проведено покомпонентне профілювання для пошуку вузького місця на CPU.

## Структура модуля
- `lab05_optimization/optimize_and_eval.py` — динамічне INT8-квантування ONNX-моделей, спроба PTQ через OpenVINO/NNCF, порівняння розміру, FPS, збігу прогнозів (`top1_agreement`) і споживання RAM (`reports/lab05_optimization.json`).
- `lab05_optimization/pipeline_profile.py` — наскрізний конвеєр із читанням зображень через `cv2.imdecode` (підтримка шляхів із кирилицею) та заміром `preprocess / inference / postprocess` (`reports/lab05_pipeline_profile.json`).
- `lab05_optimization/plot_lab05.py` — побудова графіків порівняння FP32 vs INT8 і розбивки end-to-end latency.

## Апаратне середовище
- Тестування виконано на **CPU** (Windows, Python 3.14, `.venv`).
- Окремі прискорювачі **GPU / NPU** у поточному середовищі не задіяні.

## Результати профілювання конвеєра (`mobilenet_v3_small`, 100 кадрів, CPU)

| Варіант моделі | Preprocess | Inference | Postprocess | End-to-End | P95 | FPS | Вузьке місце |
|---|---:|---:|---:|---:|---:|---:|---|
| `mobilenet_v3_small_int8_dyn.onnx` | 1.122 ms | 19.837 ms | 0.066 ms | 21.024 ms | 26.154 ms | 47.56 | `inference` |
| `mobilenet_v3_small.onnx` (FP32) | 1.302 ms | 1.249 ms | 0.057 ms | 2.609 ms | 3.376 ms | 383.25 | `preprocess` |

## Висновки
- Динамічне INT8-квантування (`quantize_dynamic`) зменшує розмір файлів приблизно в ~3.5–4 рази (`mobilenet_v3_small`: ~5.8 MB → ~1.6 MB; `weather_cnn`: ~1.6 MB → ~0.4 MB), але на CPU спричиняє суттєве сповільнення (`47.56 FPS` проти `383.25 FPS` у FP32) через накладні витрати вузлів квантування/деквантування активацій.
- У FP32-конвеєрі час `inference` (`1.249 ms`) менший за `preprocess` (`1.302 ms`), тому вузьким місцем є підготовка кадру.
- **Інженерний вибір:** для поточного CPU-середовища оптимальним є **FP32 ONNX (`mobilenet_v3_small.onnx`)**.

## Артефакти
- `reports/lab05_optimization.json`
- `reports/lab05_pipeline_profile.json`
- `reports/lab05_optimization_comparison.png`
- `reports/lab05_pipeline_profile.png`

## Запуск
```powershell
.\.venv\Scripts\Activate.ps1
python lab05_optimization/optimize_and_eval.py
python lab05_optimization/pipeline_profile.py
python lab05_optimization/plot_lab05.py
