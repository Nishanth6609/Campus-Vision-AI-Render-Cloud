"""Fine-tune OSNet on Torchreid's VeRi-776 dataset, then point REID_WEIGHTS at output.

Install PyTorch/torchvision for your platform and requirements-reid.txt first.
Dataset download/placement is handled by Torchreid when permitted, or place VeRi
under --data-dir in Torchreid's expected dataset layout.
"""
from __future__ import annotations
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='./reid-data')
    parser.add_argument('--output-dir', default='./trained-vehicle-osnet')
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    try:
        import torch
        import torchreid
    except ImportError as exc:
        raise SystemExit('Install PyTorch/torchvision and requirements-reid.txt first.') from exc
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA was requested but is unavailable. Re-run with --device cpu.')
    root = Path(args.data_dir).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    datamanager = torchreid.data.ImageDataManager(
        root=str(root), sources='veri', targets='veri', height=256, width=128,
        batch_size_train=args.batch_size, batch_size_test=100,
        transforms=['random_flip', 'random_crop', 'random_erase'],
    )
    model = torchreid.models.build_model(
        name='osnet_x1_0', num_classes=datamanager.num_train_pids,
        loss='softmax', pretrained=True,
    )
    model = model.cuda() if args.device == 'cuda' else model
    engine = torchreid.engine.ImageSoftmaxEngine(
        datamanager, model, optimizer='adam', lr=3e-4,
        weight_decay=5e-4, scheduler='cosine', label_smooth=True,
    )
    engine.run(
        save_dir=str(output), max_epoch=args.epochs, eval_freq=10,
        print_freq=50, test_only=False,
    )
    print('\nTraining finished. Find the latest model.pth.tar-* checkpoint in:', output)
    print('Set REID_WEIGHTS to that checkpoint, then re-analyze clips to regenerate embeddings.')


if __name__ == '__main__':
    main()
