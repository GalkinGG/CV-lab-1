import os
import argparse
import random

import numpy as np
import torch

import config
import data as data_mod
import models as models_mod
import engine
import plots


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser(description="Классификация цвета автомобиля (DVM)")
    p.add_argument("--models", nargs="+",
                   default=list(config.MODEL_CONFIGS.keys()),
                   choices=list(config.MODEL_CONFIGS.keys()))
    p.add_argument("--data-dir", default=config.DATA_DIR)
    p.add_argument("--min-count", type=int, default=config.MIN_CLASS_COUNT)
    p.add_argument("--max-per-class", type=int, default=config.MAX_PER_CLASS)
    p.add_argument("--epochs", type=int, default=None,
                   help="переопределить число эпох для всех моделей")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    return p.parse_args()


def run_one_model(name, data, args, device):
    cfg = dict(config.MODEL_CONFIGS[name])
    if args.epochs is not None:
        cfg["epochs"] = args.epochs

    print("\n" + "=" * 70)
    print(f"МОДЕЛЬ: {name}  |  конфиг: {cfg}")
    print("=" * 70)

    train_loader, val_loader, test_loader = data_mod.build_dataloaders(
        data, batch_size=cfg["batch_size"], num_workers=args.num_workers)

    model = models_mod.build_model(name, data["num_classes"])
    num_params = models_mod.count_parameters(model)
    print(f"Обучаемых параметров: {num_params:,}")

    history, best_state, best_val_f1 = engine.fit(
        model, train_loader, val_loader, cfg, device,
        class_weights=None, model_name=name)

    model.load_state_dict(best_state)
    ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"{name}.pt")
    torch.save({"state_dict": best_state, "class_names": data["class_names"],
                "model_name": name}, ckpt_path)
    print(f"чекпоинт: {ckpt_path}")

    criterion = torch.nn.CrossEntropyLoss()
    test_loss, test_f1, y_true, y_pred = engine.evaluate(
        model, test_loader, criterion, device)
    print(f"\n>>> {name}: TEST loss={test_loss:.4f}  F1_macro={test_f1:.4f}  "
          f"(best val_f1={best_val_f1:.4f})")

    plots.plot_training_curves(history, name)
    plots.plot_confusion_matrix(y_true, y_pred, data["class_names"], name)
    plots.save_classification_report(y_true, y_pred, data["class_names"], name)

    return {"test_f1": test_f1, "test_loss": test_loss, "best_val_f1": best_val_f1,
            "num_params": num_params, "history": history}


def main():
    args = parse_args()
    seed_everything(args.seed)
    config.ensure_dirs()
    device = config.DEVICE
    print(f"Устройство: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    data = data_mod.prepare_data(
        data_dir=args.data_dir, min_count=args.min_count,
        max_per_class=args.max_per_class, seed=args.seed)

    plots.plot_class_distribution(data["full_counts"], set(data["class_names"]))
    plots.plot_augmentation_demo(data["train"][0][0], data_mod.get_train_transform())

    results = {}
    for name in args.models:
        results[name] = run_one_model(name, data, args, device)

    plots.save_results_json(results)
    if len(results) > 1:
        plots.plot_model_comparison(results)

    print("\n" + "=" * 70)
    print("ИТОГ (F1_macro на тесте):")
    for name, r in sorted(results.items(), key=lambda kv: kv[1]["test_f1"], reverse=True):
        ok = "OK >0.8" if r["test_f1"] > 0.8 else "ниже 0.8"
        print(f"  {name:24s}  test_f1={r['test_f1']:.4f}  [{ok}]  "
              f"params={r['num_params']:,}")
    print("=" * 70)


if __name__ == "__main__":
    main()
