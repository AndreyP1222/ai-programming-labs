@'
# Лабораторна робота №2 — Розробка та навчання згорткової нейронної мережі

## Короткий опис
Реалізовано базову згорткову нейронну мережу `WeatherCNN` (4 згорткові блоки `ConvBlock` + `AdaptiveAvgPool2d`) для класифікації 4 класів погодних умов (`cloudy`, `rain`, `shine`, `sunrise`) на стратифікованому спліті з ЛР №1 (`data/splits_manifest.json`, 172 зображення у `test`).

## Середовище та залежності
- Python 3.14 (`.venv`), Windows PowerShell 5.1
- PyTorch `2.16.0+cpu`, Torchvision `0.29.2+cpu`, `scikit-learn`, `matplotlib`, `Pillow`

## Гіперпараметри та навчання
- Епохи: `15`, `batch_size = 32`, оптимізатор `AdamW` (`lr = 0.001`, `weight_decay = 1e-4`), `CrossEntropyLoss`, `seed = 42`
- Найкращий чекпойнт збережено за валідаційною точністю: **епоха 14**, `best_val_acc = 0.9401`

## Результати на тестовій вибірці (172 зображення)
- **Test Accuracy:** `0.9186` (158 правильних, 14 помилкових)
- **Macro Precision / Recall / F1:** `0.9261` / `0.9104` / `0.9145`

| Клас | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `cloudy` | 0.95 | 0.84 | 0.89 | 45 |
| `rain` | 1.00 | 0.85 | 0.92 | 33 |
| `shine` | 0.82 | 0.95 | 0.88 | 39 |
| `sunrise` | 0.93 | 1.00 | 0.96 | 55 |

### Confusion Matrix (рядки — справжні, стовпці — передбачені)
`[[38, 0, 5, 2], [1, 28, 3, 1], [1, 0, 37, 1], [0, 0, 0, 55]]`

## Артефакти та аналіз помилок
- `reports/lab02_training_curves.png`
- `reports/lab02_confusion_matrix.png`
- `reports/lab02_correct_predictions.png`
- `reports/lab02_wrong_predictions.png`
- `reports/lab02_metrics.json`

Основні помилки припадають на плутанину `cloudy` → `shine` (5 випадків, зокрема `cloudy225.jpg` із впевненістю `0.9943`) та `cloudy` → `sunrise` (2 випадки), тоді як `sunrise` розпізнається без помилок (`55/55`).
'@ | Set-Content -Path .\lab02_cnn\README.md -Encoding UTF8
