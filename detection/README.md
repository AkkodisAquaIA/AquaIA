# AquaIA Detection

## Overview

This package provides object detection training, inference, evaluation, checkpointing, and prediction visualization. It supports DINO backbones with a DETR detection head and Ultralytics YOLO models through a shared command-line entry point.

In this repository, the detection module covers the top-level `main.py` file, as well as all files under `data_processing/`, `dataloading/`, and `detection/`. For a file-by-file description, see **Repository structure** at the end of this document.

## Current support

| Backend | Training | Inference | Resume training | Data loading |
|---|---:|---:|---:|---|
| DINOv2 / DINOv3 + DETR | Yes | Yes | Yes | PIL + PyTorch DataLoader |
| Ultralytics YOLO | Yes | Yes | No | Ultralytics for training / PIL for inference |

The DINO pipeline supports `small`, `base`, and `large` DINOv2 backbones, and `small`, `plus`, `base`, and `large` DINOv3 backbones.

## Dataset format

Datasets use YOLO detection labels and the following layout:

```text
datasets/<dataset_name>/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
├── <dataset_name>.yaml
└── stats_<image_size>.npy
```

Each label line must follow the normalized YOLO format:

```text
class_id x_center y_center width height
```

The dataset YAML defines the dataset paths and class names. `stats_<image_size>.npy` contains the channel mean and standard deviation used by the custom data loaders and can be generated with `data_processing/stats.py`.

## Quick start

Run commands from the repository root. By default, `python main.py train` and `python main.py infer` use the DINO configuration files: `detection/train_config_dino.yaml` and `detection/infer_config_dino.yaml`, respectively.

Train a DINO model:

```bash
python main.py train
```

Resume a DINO training run:

```bash
python main.py train --resume <run_directory>
```

Run DINO inference on the dataset and split selected in the inference configuration:

```bash
python main.py infer
```

For YOLO training and inference, explicitly select the corresponding YOLO configuration file:

```bash
python main.py train --config detection/train_config_yolo.yaml
python main.py infer --config detection/infer_config_yolo.yaml
```

Use a custom configuration file:

```bash
python main.py train --config <train_config_path>
python main.py infer --config <infer_config_path>
```

## Configuration files

The active configuration files are:

- `detection/train_config_dino.yaml` for DINO training (default).
- `detection/infer_config_dino.yaml` for DINO inference and evaluation (default).
- `detection/train_config_yolo.yaml` for YOLO training.
- `detection/infer_config_yolo.yaml` for YOLO inference and evaluation.
- `num_queries` in [dino/dino_detector.py](dino/dino_detector.py) sets the maximum number of objects the DINO / DETR model can predict per image; remember to adjust it for your dataset before training.

Set `data.norm` in the DINO training config to choose the normalization for training and validation.

- `"dataset"` (default) reads `stats_<image_size>.npy` from the dataset directory.
- `"imagenet"` uses the RGB mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)` recommended for DINOv3 LVD-1689M weights.

DINO inference reads `data.norm` from the selected run's `resolved_config.yaml`. YOLO inference still requires the dataset statistics file for its shared data loader.

For DINO, `model.init: random` uses a random DETR head; `model.init: pretrained` loads `model.init_checkpoint` (the source run's `weights/last.pt`). The DINO backbone remains pretrained and is not updated. A class-count change resets the classification layer. One uses this mechanisme for example to pre-train on the COCO dataset, then fine-tune on target data:

1. **COCO pretraining:** use `model.init: random` on COCO.
2. **Custom-dataset training:** use `model.init: pretrained` with the COCO run's `last.pt`; reset the classification layer when the class count changes and start fresh training state using the new YAML.
3. **Additional COCO training:** return to the COCO run's `last.pt` with `model.init: pretrained`. Set `warmup_ratio: 0` and `lr0` to that run's final learning rate; use the current YAML's `weight_decay`, reuse its optimizer/scaler from `last_training_state.pt`. Then repeat custom-dataset training from the new COCO result.

Each new task has its own run directory; `training.epochs` applies only to that task. `--resume` restores the interrupted task's state and skips checkpoint initialization.

DINO early stopping is configured with `early_stopping.enabled`, `patience`, and `min_delta`. Patience counts consecutive validation mAP50-95 evaluations without an increase greater than `min_delta` over the early-stopping reference; epochs without evaluation do not count. `best.pt` still tracks every strict mAP50-95 improvement.

## Output directories

Training runs are stored under:

```text
results/<task>/<model_family>_<model_size>_<initialization>/<run_id>/
```

A DINO run can contain model weights, the training state, the resolved configuration, metrics, logs, and prediction visualizations:

```text
<run_directory>/
├── weights/
│   ├── best.pt
│   └── last.pt
├── last_training_state.pt
├── resolved_config.yaml
├── train.log
├── run_meta.json
├── metrics.npy
├── best_metric.npy
├── tensorboard/
│   └── events.out.tfevents...
├── eval_predictions/
└── train_predictions/
```

A YOLO run contains the Ultralytics training artifacts and the project-level TensorBoard events:

```text
<run_directory>/
├── weights/
│   ├── best.pt
│   └── last.pt
├── resolved_config.yaml
├── results.csv
├── tensorboard/
│   └── events.out.tfevents...
└── ...
```

By default, inference results are stored inside the selected training run:

```text
<run_directory>/inference/<dataset_name>_<timestamp>/
```

## Logging

For the DINO text log, run metadata, checkpoints, resume behavior, CLI
commands, and tmux usage, see [logging/LOGGING.md](logging/LOGGING.md).

## TensorBoard

TensorBoard training logging is enabled by default for both DINO / DETR and YOLO. No YAML option or global Ultralytics setting is required. Each training run writes its own event file under `<run_directory>/tensorboard/`, while all existing text logs, metrics, plots, and checkpoints are preserved.

DINO / DETR records the existing training and validation losses and errors at the end of every epoch, together with the learning rate. Validation mAP50 and mAP50-95 are recorded on the first and last epochs and, when `training.val_map_period` is positive, at that interval. The post-training train-subset and validation mAP values are recorded under the `evaluation/` group. Training-set mAP50 and mAP50-95 are computed only on the training subset after training.

YOLO uses project-level Ultralytics callbacks to record its training losses, learning rates, and validation metrics at the end of every epoch. It does not depend on the global Ultralytics `tensorboard` setting.

To compare DINO / DETR runs within the same model branch, start TensorBoard from the repository root with the parent directory containing the timestamped runs:

```powershell
& "C:\Users\zhijian.zhou\Aquaia_dino\Scripts\tensorboard.exe" `
  --logdir "results\detect\dinov3_small_random"
```

To compare YOLO runs within its own branch:

```powershell
& "C:\Users\zhijian.zhou\Aquaia_dino\Scripts\tensorboard.exe" `
  --logdir "results\detect\yolo11_n_pretrained"
```

TensorBoard recursively discovers the event files below the selected directory and displays each timestamped training directory as a separate run. Open `http://localhost:6006/` after starting the server.

## Repository structure

The Detection part contains the following folders and files.

```text
├── data_processing/
│   ├── coco_custom_split.py      # Splits the 2017 Train into train and test sets.
│   ├── sample_augmentation.py    # Visualizes sample images and bounding boxes before and after applying detection augmentations.
│   ├── sample_coco_one_percent.py # Creates a reproducible 1% subset of each COCO split while preserving image-label pairs and ensuring coverage of all 80 classes.
│   └── stats.py                  # Computes image channel mean and standard deviation --> stats_<image_size>.npy.
│
├── dataloading/
│   ├── datasets.py               # Detection dataset, batch collation, and batch parsing helpers.
│   └── det_augmentation.py       # Builds Ultralytics-based detection augmentations and converts dataset samples to the label format required by those transforms.
│
├── detection/
│   ├── dino/
│   │   ├── DETR/
│   │   │   ├── __init__.py       # Exposes the DETR class.
│   │   │   ├── detr.py           # DETR, prediction heads, aux_loss controls multioutput.
│   │   │   └── transformer.py    # Encoder, decoder, transformer for DETR. return_intermediate_dec controls multioutput.
│   │   │
│   │   ├── inference/
│   │   │   └── run.py            # Main inference process.
│   │   │
│   │   ├── training/
│   │   │   └── run.py            # Main training process.
│   │   │
│   │   ├── utils/
│   │   │   ├── matcher.py        # Hungarian matcher with class cost (modified to FocalLoss), bbox cost, GIoU cost.
│   │   │   └── misc.py           # Only accuracy, is_dist_avail_and_initialized, get_world_size used.
│   │   │
│   │   ├── backbone_id_map.py    # DINO model registration, where to find model weights.
│   │   ├── dino_detector.py      # Combines DINO and DETR with optional auxiliary decoder supervision.
│   │   ├── loss.py               # Loss for DETR after backbone (class loss modified to FocalLoss).
│   │   ├── position_encoding.py  # 2D positional encoding for DETR.
│   │   └── predict.py            # Rounds image size, runs batch inference, and postprocesses existing outputs for evaluation or visualization.
│   │
│   ├── logging/
│   │   ├── __init__.py           # Declares logging package.
│   │   ├── checkpoint_manager.py # Saves best.pt on improvement; last.pt + last_training_state.pt every save_period epochs and at the end of training.
│   │   ├── LOGGING.md            # Current logging behavior, usage, limitations, and planned work.
│   │   └── training_logger.py    # TrainingLogger (train.log, run_meta.json, and DINO TensorBoard events).
│   │
│   ├── utils/
│   │   ├── box_ops.py            # Bbox operations.
│   │   ├── config_utils.py       # Loads and saves configurations; resolves output directories and loads class names.
│   │   ├── plot_utils.py         # Functions to annotate images, save some visualizations and plot metric curves.
│   │   └── profiling.py          # A pytorch profiler factory function, for execution performance monitoring.
│   │
│   ├── yolo/
│   │   ├── inference/
│   │   │   └── run.py            # Main inference process, loads the best YOLO checkpoint and evaluates it on the configured dataset split.
│   │   │
│   │   ├── training/
│   │   │   └── run.py            # Main training process, resolves the Ultralytics model identifier, registers TensorBoard callbacks, and launches training.
│   │   │
│   │   └── predict.py            # Adapts Ultralytics YOLO predictions to the common detection prediction format.
│   │
│   ├── checkpoint.py             # Saves model weights and saves/loads optimizer, scaler, scheduler, and epoch state.
│   ├── config_printer.py         # Prints config when training.
│   ├── infer_config_dino.yaml    # Inference config for DINO (default).
│   ├── infer_config_yolo.yaml    # Inference config for YOLO.
│   ├── inference_context.py      # Shared run context and header tools for inference.
│   ├── metric.py                 # Metrics’ update, print, save, calculate functions.
│   ├── runner.py                 # Loads configs and dispatches training (detection/<model>/training/run.py/train_<model>) or inference (detection/<model>/inference/run.py/infer_<model>).
│   ├── test_vit7b16.py            # Standalone offline FP16 inference smoke test for the official DINOv3-7B COCO detector; measures CUDA memory usage, not COCO accuracy.
│   ├── train_config_dino.yaml    # Training config for DINO (default).
│   └── train_config_yolo.yaml    # Training config for YOLO.
│
└── main.py                       # Entry point, dispatches train or infer commands through detection/runner.py/train_from_config or infer_from_config.
```
