# Trained vehicle Re-ID checkpoint setup

This project has an OSNet inference adapter, but it does not bundle model weights or claim that generic/person-ReID weights are a vehicle model. For meaningful cross-camera vehicle matching, supply an OSNet checkpoint fine-tuned on a vehicle identity dataset (for example VeRi-776 or VehicleID) and validate it on your own cameras.

1. Install a PyTorch + torchvision build for your CPU/CUDA platform from https://pytorch.org/get-started/locally/.
2. Install the optional adapter: `python -m pip install -r requirements-reid.txt`.
3. Obtain/train a Torchreid-compatible OSNet checkpoint using a permitted vehicle Re-ID dataset. Keep the checkpoint on the API host; do not commit large model files to this source ZIP.
4. Set `REID_WEIGHTS=/absolute/path/to/vehicle_osnet_checkpoint.pth`, `REID_MODEL=osnet_x1_0`, and `REID_DEVICE=cpu` or `cuda` in `.env`.
5. Restart the API and inspect `GET /api/ai/status`. It must report `reid.trained: true` before treating the trained embedding path as active.
6. Re-analyze clips after changing the embedding model. Stored embeddings from older runs may have a different vector size and will not be compared to the new model.

If no compatible checkpoint is configured, the application remains usable and explicitly reports the HSV+HOG non-trained fallback. It must not be represented as trained Re-ID. Similarity is not identity proof; human review is mandatory.

## Optional fine-tuning starter

A training entry point is included at `tools/train_vehicle_reid.py`. After installing the optional dependencies and preparing the VeRi-776 dataset in Torchreid's expected layout, run:

```bash
python tools/train_vehicle_reid.py --data-dir ./reid-data --output-dir ./trained-vehicle-osnet --epochs 80 --device cpu
```

Use `--device cuda` when a compatible CUDA PyTorch build and GPU are available. Training can take substantial time and GPU memory. Confirm the checkpoint and dataset license/terms before use. Validate retrieval accuracy and false-match rates on held-out local-camera footage before operational use.
