# Лабораторна робота №3 — Попередньо навчені моделі та прикладний комп’ютерний зір

## Короткий опис
Реалізовано transfer learning на попередньо навченій мережі `MobileNetV3-Small` (ваги ImageNet, режим *feature extraction* із замороженим backbone) для класифікації 4 класів погодних умов (`cloudy`, `rain`, `shine`, `sunrise`) на стратифікованому спліті з ЛР №1 (`data/splits_manifest.json`, 172 зображення у `test`). Також побудовано OpenCV-конвеєр інференсу з профілюванням етапів після warm-up та порівнянням із базовою `WeatherCNN` з ЛР №2.

## Структура модуля
- `lab03_computer_vision/train_transfer.py` — навчання голови `MobileNetV3-Small`, оцінювання на `test`, збереження чекпойнта й метрик.
- `lab03_computer_vision/cv_pipeline.py` — OpenCV-конвеєр (`BGR -> RGB`, resize `224x224`, нормалізація, `softmax`, візуалізація, режим `benchmark` та `stream` для відео/камери).

## Середовище та залежності
- Python 3.14 (`.venv`), Windows PowerShell 5.1
- PyTorch `2.16.0+cpu`, Torchvision `0.29.2+cpu`, OpenCV (`cv2`), `scikit-learn`, `matplotlib`, `NumPy`

## Параметри та результати навчання (`MobileNetV3-Small`)
- Режим: `feature_extraction`, епохи: `8`, `batch_size = 32`, `AdamW` (`lr = 0.001`, `weight_decay = 1e-4`), `seed = 42`, пристрій: `CPU`
- Час навчання: `75.8 с`
- Найкраща валідаційна точність: `0.9521` (епоха 4)
- **Test Accuracy:** `0.9302`
- **Macro Precision / Recall / F1:** `0.9379` / `0.9232` / `0.9287`

| Клас | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `cloudy` | 0.88 | 0.96 | 0.91 | 45 |
| `rain` | 1.00 | 0.91 | 0.95 | 33 |
| `shine` | 0.94 | 0.85 | 0.89 | 39 |
| `sunrise` | 0.93 | 0.98 | 0.96 | 55 |

## Benchmark та порівняння конфігурацій (CPU, warm-up: 10 прогонів, 172 кадри)

| Модель | Чекпойнт | Preprocess | Inference | Postprocess | Total | End-to-End FPS |
|---|---:|---:|---:|---:|---:|---:|
| `weather_cnn` | 1.62 MB | 1.08 ms | 13.45 ms | 0.06 ms | 14.58 ms | 68.58 |
| `mobilenet_v3_small` | 5.93 MB | 1.00 ms | 6.93 ms | 0.05 ms | 7.99 ms | 125.15 |

## Згенеровані артефакти
- `reports/lab03_training_curves.png`
- `reports/lab03_confusion_matrix.png`
- `reports/lab03_cv_preview.png`
- `reports/lab03_metrics.json`
- `reports/lab03_benchmark.json`

## Запуск
```powershell
python lab03_computer_vision/train_transfer.py --epochs 8 --batch-size 32 --lr 0.001
python lab03_computer_vision/cv_pipeline.py --mode benchmark
python lab03_computer_vision/cv_pipeline.py --mode stream --source 0 --arch mobilenet_v3_small
