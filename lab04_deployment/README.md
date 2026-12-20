# Лабораторна робота №4 — Експорт та розгортання моделі у ONNX Runtime і OpenVINO

## Короткий опис
Реалізовано експорт навчених моделей класифікації погодних умов (`weather_cnn` з ЛР №2 та `mobilenet_v3_small` з ЛР №3) у формат **ONNX** (`opset 17`, статичний вхід `1x3x224x224`), перевірку чисельної еквівалентності виходів із PyTorch та порівняння продуктивності на CPU між **PyTorch**, **ONNX Runtime** і **OpenVINO**.

## Структура модуля
- `lab04_deployment/export_onnx.py` — завантаження чекпойнтів `.pt`, експорт у `models/onnx/*.onnx` та перевірка `max abs diff` проти PyTorch.
- `lab04_deployment/bench_runtimes.py` — бенчмарк латентності (`mean`, `p50`, `p95`) та `FPS` після warm-up для доступних рантаймів зі збереженням `reports/lab04_benchmark.json`.

## Середовище та залежності
- Python 3.14 (`.venv`), Windows PowerShell 5.1
- PyTorch `2.16.0+cpu`, `onnx 1.24.0`, `onnxruntime 1.32.0`, `openvino 2026.5.1-23908-ab249a03430-releases/2026/5.1`, NumPy[cite: 8, 9, 10]

## Експорт та перевірка еквівалентності

| Модель | Чекпойнт / ONNX | Розмір ONNX | Класів | Max abs diff (PyTorch vs ONNXRuntime) |
|---|---|---:|---:|---:|
| `weather_cnn` | `models/onnx/weather_cnn.onnx` | 1.61 MB | 4 | `1.907349e-06` |
| `mobilenet_v3_small` | `models/onnx/mobilenet_v3_small.onnx` | 5.81 MB | 4 | `1.192093e-06`[cite: 10]

## Benchmark рантаймів (CPU, warm-up: 20, runs: 200)

| Модель | Рантайм | Mean | P95 | FPS | Прискорення vs PyTorch |
|---|---|---:|---:|---:|---:|
| `weather_cnn` | `pytorch_cpu` | 14.131 ms | 16.897 ms | 70.77 | 1.00× |
| `weather_cnn` | `onnxruntime_cpu` | 3.595 ms | 5.834 ms | 278.13 | 3.93× |
| `weather_cnn` | `openvino_cpu` | 3.351 ms | 3.587 ms | 298.44 | 4.22× |
| `mobilenet_v3_small` | `pytorch_cpu` | 6.410 ms | 7.430 ms | 156.01 | 1.00× |
| `mobilenet_v3_small` | `onnxruntime_cpu` | 1.141 ms | 1.266 ms | 876.18 | 5.62× |
| `mobilenet_v3_small` | `openvino_cpu` | 1.085 ms | 1.276 ms | 922.04 | 5.91×[cite: 10]

## Висновки
- Найвищу продуктивність на CPU демонструє **OpenVINO** (`298.44 FPS` на `weather_cnn` та `922.04 FPS` на `mobilenet_v3_small`), а **ONNX Runtime** забезпечує близькі показники (`278.13` та `876.18 FPS`)[cite: 10].
- Максимальна абсолютна різниця виходів після експорту не перевищує `2e-6`, що підтверджує коректність конвертації[cite: 10].
- Попередження `DeprecationWarning` щодо legacy TorchScript-експортера пов’язане з використанням `dynamo=False` у PyTorch 2.16.0+cpu і не впливає на коректність артефактів[cite: 8, 10].

## Артефакти
- `models/onnx/weather_cnn.onnx`
- `models/onnx/mobilenet_v3_small.onnx`
- `reports/lab04_benchmark.json`[cite: 10]

## Запуск
```powershell
.\.venv\Scripts\Activate.ps1
python lab04_deployment/export_onnx.py
python lab04_deployment/bench_runtimes.py
