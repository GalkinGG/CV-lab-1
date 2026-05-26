import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

import config

# Кривые обучения
def plot_training_curves(history, model_name, out_dir=None):
    out_dir = out_dir or config.OUTPUT_DIR
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    # Loss
    axes[0].plot(epochs, history["train_loss"], "-o", label="train", ms=3)
    axes[0].plot(epochs, history["val_loss"], "-o", label="val", ms=3)
    axes[0].set_title(f"{model_name}: Loss"); axes[0].set_xlabel("эпоха")
    axes[0].set_ylabel("loss"); axes[0].legend(); axes[0].grid(alpha=0.3)
    # F1
    axes[1].plot(epochs, history["train_f1"], "-o", label="train", ms=3)
    axes[1].plot(epochs, history["val_f1"], "-o", label="val", ms=3)
    axes[1].axhline(0.8, ls="--", c="red", alpha=0.7, label="цель 0.8")
    axes[1].set_title(f"{model_name}: F1_macro"); axes[1].set_xlabel("эпоха")
    axes[1].set_ylabel("F1_macro"); axes[1].legend(); axes[1].grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(out_dir, f"curves_{model_name}.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"  сохранено: {path}")
    return path

# Confusion matrix + classification report
def plot_confusion_matrix(y_true, y_pred, class_names, model_name, out_dir=None):
    out_dir = out_dir or config.OUTPUT_DIR
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    cm_norm = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)

    fig, ax = plt.subplots(figsize=(1.0 * len(class_names) + 3,
                                    0.9 * len(class_names) + 2))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                vmin=0, vmax=1, cbar_kws={"label": "доля"}, ax=ax)
    ax.set_xlabel("предсказано"); ax.set_ylabel("истинный класс")
    ax.set_title(f"{model_name}: confusion matrix (нормированная по строкам, test)")
    fig.tight_layout()
    path = os.path.join(out_dir, f"confmat_{model_name}.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"  сохранено: {path}")
    return path


def save_classification_report(y_true, y_pred, class_names, model_name, out_dir=None):
    out_dir = out_dir or config.OUTPUT_DIR
    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    path = os.path.join(out_dir, f"report_{model_name}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Classification report (test) — {model_name}\n\n")
        f.write(report)
    print(f"  сохранено: {path}")
    print(report)
    return report

# Распределение классов
def plot_class_distribution(full_counts, kept_classes, out_dir=None):
    out_dir = out_dir or config.OUTPUT_DIR
    items = sorted(full_counts.items(), key=lambda kv: kv[1], reverse=True)
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = ["#2c7fb8" if (n in kept_classes) else "#cccccc" for n in names]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(names, vals, color=colors)
    ax.axhline(config.MIN_CLASS_COUNT, ls="--", c="red", alpha=0.7,
               label=f"порог min_count={config.MIN_CLASS_COUNT}")
    ax.set_yscale("log")
    ax.set_ylabel("число фото (log)")
    ax.set_title("Распределение цветов в датасете (синие — оставлены, серые — выброшены)")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    path = os.path.join(out_dir, "class_distribution.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"сохранено: {path}")
    return path

# Демонстрация аугментаций
def plot_augmentation_demo(image_path, train_transform, n=5, out_dir=None):
    out_dir = out_dir or config.OUTPUT_DIR
    from PIL import Image
    img = Image.open(image_path).convert("RGB")

    mean = np.array(config.IMAGENET_MEAN); std = np.array(config.IMAGENET_STD)

    def denorm(t):
        arr = t.permute(1, 2, 0).numpy() * std + mean
        return np.clip(arr, 0, 1)

    fig, axes = plt.subplots(1, n + 1, figsize=(3 * (n + 1), 3.2))
    axes[0].imshow(img.resize((config.IMG_SIZE, config.IMG_SIZE)))
    axes[0].set_title("оригинал"); axes[0].axis("off")
    for i in range(1, n + 1):
        axes[i].imshow(denorm(train_transform(img)))
        axes[i].set_title(f"аугментация {i}"); axes[i].axis("off")
    fig.suptitle("Аугментации НЕ меняют цвет (нет hue/saturation): только геометрия + слабый brightness/contrast")
    fig.tight_layout()
    path = os.path.join(out_dir, "augmentation_demo.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"сохранено: {path}")
    return path

# Сравнение моделей
def plot_model_comparison(results, out_dir=None):
    out_dir = out_dir or config.OUTPUT_DIR
    names = list(results.keys())
    test_f1 = [results[n]["test_f1"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    bars = axes[0].bar(names, test_f1, color=["#7570b3", "#1b9e77", "#d95f02"][:len(names)])
    axes[0].axhline(0.8, ls="--", c="red", alpha=0.7, label="цель 0.8")
    axes[0].set_ylabel("F1_macro (test)")
    axes[0].set_title("Итоговое сравнение моделей на тесте")
    axes[0].set_ylim(0, 1); axes[0].legend()
    for b, v in zip(bars, test_f1):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}",
                     ha="center", va="bottom")
    plt.setp(axes[0].get_xticklabels(), rotation=15, ha="right")

    for n in names:
        h = results[n]["history"]
        axes[1].plot(range(1, len(h["val_f1"]) + 1), h["val_f1"], "-o", ms=3, label=n)
    axes[1].axhline(0.8, ls="--", c="red", alpha=0.7)
    axes[1].set_xlabel("эпоха"); axes[1].set_ylabel("val F1_macro")
    axes[1].set_title("Кривые val F1_macro по эпохам"); axes[1].legend(); axes[1].grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(out_dir, "model_comparison.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"сохранено: {path}")
    return path


def save_results_json(results, out_dir=None):
    out_dir = out_dir or config.OUTPUT_DIR
    serializable = {}
    for n, r in results.items():
        serializable[n] = {
            "test_f1": r["test_f1"],
            "best_val_f1": r.get("best_val_f1"),
            "num_params": r.get("num_params"),
            "history": r["history"],
        }
    path = os.path.join(out_dir, "results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    print(f"сохранено: {path}")
    return path
