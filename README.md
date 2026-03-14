# Optimization of YOLOv8 for Real-Time Edge Inference

## Про проєкт

Це навчальний CV-проєкт, мета якого показати повний цикл оптимізації детектора YOLOv8 для edge-inference:
- базовий PyTorch inference;
- експорт в ONNX та запуск через ONNX Runtime;
- оптимізація через TensorRT (FP16 / INT8);
- порівняння швидкості, затримки, точності та впливу трекінгу.

Ключова ідея: порівняти, як різні етапи оптимізації впливають на загальну якість системи, зокрема на співвідношення:
- вага моделі (розмір файлу);
- latency / FPS;
- accuracy (mAP50, mAP50-95, precision, recall).

## Вхідні дані

- стартова модель: `models/best_model.pt` (клас `soldier`);
- тестовий датасет для оцінки якості;
- одне або кілька відео для benchmark FPS/latency.

## Технологічний стек

- Python
- PyTorch + Ultralytics YOLOv8
- ONNX + ONNX Runtime
- TensorRT
- OpenCV
- ByteTrack

## Структура проєкту

```text
configs/
models/
data/
outputs/
src/
notebooks/
```

## Що робить пайплайн

1. `best_model.pt -> PyTorch baseline -> accuracy + video benchmark`
2. `best_model.pt -> export ONNX -> ONNX Runtime inference`
3. `best_model.onnx -> TensorRT engine (FP16/INT8) -> benchmark`
4. `video -> detection + ByteTrack -> tracked video + tracker overhead`
5. `resolution sweep (640/512/416/320) -> speed/quality tradeoff`

## Встановлення

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Підготовка даних

1. Переконайтесь, що модель є в `models/best_model.pt`.
2. Налаштуйте `data/test/data.yaml` під ваш тестовий датасет.
3. Покладіть відео у `data/videos/` (або передайте шлях через `--video`).

## Основні команди

Базовий benchmark відео:

```bash
python -m src.benchmark_video --config configs/pytorch.yaml
```

Оцінка accuracy:

```bash
python -m src.evaluate_accuracy --config configs/pytorch.yaml
```

Експорт ONNX:

```bash
python -m src.export_onnx
```

Побудова TensorRT engine:

```bash
python -m src.build_tensorrt --config configs/tensorrt_fp16.yaml
python -m src.build_tensorrt --config configs/tensorrt_int8.yaml
```

Detection + tracking demo:

```bash
python -m src.track_video --config configs/tensorrt_int8.yaml
```

Повний запуск серії експериментів:

```bash
python -m src.run_experiments
```

## Які метрики порівнюємо

Якість:
- `mAP50`
- `mAP50-95`
- `precision`
- `recall`

Продуктивність:
- `avg_fps`
- `avg_latency_ms`
- `p95_latency_ms`
- `total_detections`

Трекінг:
- `fps_without_tracker`
- `fps_with_tracker`
- `tracker_overhead_percent`

## Де лежать результати

- `outputs/benchmarks/*.json`
- `outputs/benchmarks/*.csv`
- `outputs/videos/*.mp4` (візуалізація трекінгу / benchmark)

## Примітка щодо Jetson

Якщо немає фізичного Jetson-пристрою, цей проєкт все одно коректний як наближення до edge deployment pipeline через ONNX + TensorRT.

## Підсумкова таблиця порівняння (для заповнення)

Нижче шаблон фінального результату цього навчального проєкту. Поки поля метрик залишені порожніми.

| # | Конфігурація | Backend | Precision | ImgSz | Розмір моделі (MB) | mAP50 | mAP50-95 | Precision | Recall | Avg FPS | Avg Latency (ms) | P95 Latency (ms) | FPS без трекера | FPS з трекером | Overhead трекера (%) | Висновок по tradeoff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | PyTorch 640 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 2 | ONNX 640 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 3 | TensorRT FP16 640 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 4 | TensorRT INT8 640 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 5 | TensorRT FP16 512 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 6 | TensorRT INT8 512 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 7 | TensorRT FP16 640 + ByteTrack |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 8 | TensorRT INT8 640 + ByteTrack |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

