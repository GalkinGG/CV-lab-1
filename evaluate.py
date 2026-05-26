"""
Повторная оценка сохранённой модели на тесте без переобучения.

Удобно, чтобы пересобрать метрики/графики из чекпоинта (например, во время
записи видео-сдачи). Считает F1_macro, строит confusion matrix и
classification_report по тестовой выборке.

Запуск: python evaluate.py --model resnet50_pretrained
"""

import os
import argparse

import torch

import config
import data as data_mod
import models as models_mod
import engine
import plots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=list(config.MODEL_CONFIGS.keys()))
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    config.ensure_dirs()
    device = config.DEVICE

    data = data_mod.prepare_data(seed=args.seed, verbose=True)
    _, _, test_loader = data_mod.build_dataloaders(
        data, batch_size=64, num_workers=config.NUM_WORKERS)

    ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"{args.model}.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = models_mod.build_model(args.model, data["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    criterion = torch.nn.CrossEntropyLoss()
    test_loss, test_f1, y_true, y_pred = engine.evaluate(
        model, test_loader, criterion, device)
    print(f"\n>>> {args.model}: TEST loss={test_loss:.4f}  F1_macro={test_f1:.4f}")

    plots.plot_confusion_matrix(y_true, y_pred, data["class_names"], args.model)
    plots.save_classification_report(y_true, y_pred, data["class_names"], args.model)


if __name__ == "__main__":
    main()
