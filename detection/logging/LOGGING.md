# Training logging

The custom logging system is currently integrated with DINO training. YOLO
training continues to use Ultralytics logging and checkpoints.

## Configuration

The logging section in `detection/train_config.yaml` controls periodic DINO
checkpoints:

```yaml
logging:
  # Save last.pt and the training state every N epochs.
  # Save metrics.npy at the same time.
  # With 0, they are saved only after a normal completion.
  save_period: 5
```

## Generated files

Each DINO run writes:

```text
<run_dir>/
├── train.log                   # Human-readable log, also printed to the console
├── run_meta.json              # Status, PID, progress and best validation mAP50-95
├── resolved_config.yaml       # Configuration snapshot saved before training
├── last_training_state.pt     # Epoch, optimizer, scaler and scheduler state
├── metrics.npy                # Epoch metrics saved with the 2 last pt files
└── weights/
    ├── best.pt                # Model with the highest validation mAP50-95 among evaluated epochs
    └── last.pt                # Latest periodic or final model checkpoint
```

`run_meta.json` uses the statuses `running`, `resumed`, `done`, `done-earlystopped`, `error`, and
`interrupted`. It is updated after every epoch and when the process finishes,
fails, or receives `KeyboardInterrupt`.

Checkpoint behavior:

- `best.pt` is replaced only when validation mAP50-95 strictly improves. 
- With a positive `save_period`, both `last` files are replaced every N epochs,
  along with `metrics.npy`.
- A normal completion always writes both `last` files and `metrics.npy`, even
  when `save_period` is `0`.
- Resume requires `weights/last.pt` and `last_training_state.pt` with the same
  saved epoch.

`run_meta.json` records the actual last completed epoch, and uses `done-earlystopped` after successful early-stop completion (`done` after the epoch limit). Early-stopping counters/reference are saved in `last_training_state.pt`, not in the metadata.

## Commands

Run commands from the repository root:

```bash
# Start with the default configuration
python main.py train

# Start with another configuration
python main.py train --config path/to/train_config.yaml

# Resume an existing DINO run
python main.py train \
  --config detection/train_config.yaml \
  --resume results/detect/dinov3_small_pretrained/<run_id>

# Follow the text log from another terminal
tail -f results/detect/dinov3_small_pretrained/<run_id>/train.log

# Inspect current run metadata
cat results/detect/dinov3_small_pretrained/<run_id>/run_meta.json
```

## Running through SSH with tmux

Use `tmux` so training survives an SSH disconnection:

```bash
tmux new -s aquaia-training

# Inside tmux, from the repository root
python main.py train --config detection/train_config.yaml
```

Detach without stopping training with `Ctrl+B`, then `D`. Later:

```bash
tmux ls
tmux attach -t aquaia-training
```

Open another shell or tmux window to follow `train.log` while training
continues. If tmux is unavailable, a minimal alternative is:

```bash
nohup python main.py train --config detection/train_config.yaml \
  > runs/current.log 2>&1 &
echo $! > runs/current.pid
```

## Known limitations and planned work

- Integrate the custom text log, `run_meta.json`, and lifecycle handling with
  YOLO through Ultralytics callbacks; support YOLO resume through its native
  resume mechanism.
- Treat post-training evaluation and artifact generation as part of the run
  lifecycle. The current DINO code marks a run `done` before those steps, so a
  later failure is not reflected in the status.
- Preserve total elapsed time across resumed sessions; the current elapsed
  timer restarts when the process resumes.
