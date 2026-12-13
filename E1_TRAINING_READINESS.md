# E1 Exploratory Training Readiness

**Decision: READY FOR EXPLORATORY TRAINING on Kaggle GPU after uploading the frozen release and pinned trainer inputs.** Training has not been started. This decision is limited to the exploratory detection task; it does not authorize or establish a formal E0-versus-E1 evaluation.

## Frozen dataset

Use `datasets/derived/v2_exploratory/` as the dataset root. It contains only v1-proposed train/validation data that passed non-empty-label, image readability, dimensions, and YOLO box checks. Expected release size is 1,623 train and 351 validation images; 624 of 2,598 source images are excluded (537 quarantine, including all source-test images, plus 87 blank-label development images). The run-time trainer independently verifies the manifest file hashes and group separation. Check the generated `dataset_statistics.json` and manifest counts before uploading.

The train/validation grouping uses filename-derived date-camera proxies; it is not verified source independence. All original test rows stay excluded. No external independent test set exists.

## E1 settings and rationale

The architecture is YOLO11n, matching the architecture recorded for E0. E0 used 512-pixel inputs, 30 epochs, batch 16, optimizer `auto`, seed 0 and 60% of its training partition. E1 uses 640 pixels to retain detail for small chicks, 30 epochs to keep the initial run budget close to E0, batch 16 as a moderate Kaggle GPU starting point, AdamW with explicit `lr0=0.001`, `lrf=0.01` and `weight_decay=0.0005`, seed 42, deterministic mode, 3 warmup epochs, cosine learning-rate decay and patience 10. The full eligible split is used. These changes make the run explicit and repeatable but mean it is not a hyperparameter-matched E0 experiment. If the selected Kaggle GPU cannot fit batch 16, stop and revise the config deliberately; do not silently auto-adjust it.

The configured dependency set targets Python 3.12, Ultralytics 8.4.177 (matching the existing ONNX exporter metadata), PyTorch 2.7.1 / TorchVision 0.22.1 CUDA 12.6 wheels, and pinned numerical/runtime packages. `run_metadata.json` records all installed distributions with exact versions for the run. The local app environment has no PyTorch or Ultralytics; do not install the training stack into it. Kaggle's GPU driver must support the selected CUDA wheel.

The E0 training record stores `optimizer: auto`, and its historical resolved optimizer, initial pretrained checkpoint hash, and exact package lockfile are not available. `yolo11n.pt` is therefore a COCO-pretrained YOLO11n initialization for E1, with its resolved SHA-256 captured by the trainer; the E0 starting checkpoint cannot be reconstructed from the available args alone.

## Kaggle launch

1. Create a Kaggle dataset from the complete directory `datasets/derived/v2_exploratory/` and attach it to a new GPU notebook. Attach the following files as a second Kaggle dataset or upload them into the notebook working directory: `E1_TRAINING_CONFIG.yaml`, `requirements-e1.txt`, and `tools/train_e1_exploratory.py`.
2. Select a Python 3.12 Kaggle image and enable a GPU accelerator. In a setup cell, install the pinned CUDA wheels and remaining dependencies:

   ```bash
   python --version
   python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1 torchvision==0.22.1
   python -m pip install -r requirements-e1.txt
   ```

   If Kaggle's driver/runtime cannot support those wheels, stop and select a compatible pinned CUDA wheel pair; do not continue with silent version substitution. Verify the installed versions and GPU before training.
3. Copy or reference the trainer and config in `/kaggle/working/`. Set `DATA_ROOT` to the attached dataset directory (for example, `/kaggle/input/poultryguard-v2-exploratory`) and start the run:

   ```bash
   python /kaggle/working/tools/train_e1_exploratory.py \
     --config /kaggle/working/E1_TRAINING_CONFIG.yaml \
     --data-root /kaggle/input/poultryguard-v2-exploratory
   ```

   Ensure `yolo11n.pt` is available in the working directory or attached inputs. Ultralytics may download it on first use where Kaggle network access permits; record the checkpoint hash from `run_metadata.json`.
4. To resume, attach the run's `last.pt` and use:

   ```bash
   python /kaggle/working/tools/train_e1_exploratory.py \
     --config /kaggle/working/E1_TRAINING_CONFIG.yaml \
     --data-root /kaggle/input/poultryguard-v2-exploratory \
     --resume /kaggle/input/e1-checkpoint/last.pt
   ```

5. Preserve the complete `runs/e1_exploratory/poultryguard_yolo11n_v2_seed42/` output, including `args.yaml`, `results.csv`, plots, `weights/best.pt`, `weights/last.pt`, and run metadata. No step copies weights into the app or exports over E0.

The v2 trainer does not use a test partition. Do not interpret validation metrics as formal E0-versus-E1 results. That comparison requires evaluating both frozen E0 and E1 weights on the same newly collected independent external test set with the same image resizing/letterbox, confidence, NMS and metric implementation.

## Output and reproducibility records

`tools/train_e1_exploratory.py` checks Python/package versions, CUDA availability, manifest image and label hashes, non-empty labels, the chicken class contract, test exclusion, and group disjointness before it starts. It records Python/platform, package versions, CUDA/GPU, seed, effective config, dataset hashes, and initial/resume checkpoint hash. Ultralytics saves epoch checkpoints and validation outputs under `runs/e1_exploratory/`; `--resume` continues from `last.pt`.

## Limits

- The source test split is contaminated for independent model evaluation and remains excluded.
- Filename-derived group IDs are proxies, not proof of source independence.
- v1's earlier count of 56 train/test pHash pairs differs from the current generated count of 51. The prior run cannot be reproduced from available artifacts; the difference remains unresolved.
- The 44 blank-label quarantine images and the 87 blank-label development images are not relabeled. The latter are excluded from v2 pending human review.
- No external independent test set is available. Formal E0-versus-E1 evaluation is **not ready**.
