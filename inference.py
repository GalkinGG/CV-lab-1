import os
import argparse
import random

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import config
import data as data_mod
import models as models_mod


def load_model(model_name, device):
    ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"{model_name}.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]
    model = models_mod.build_model(model_name, len(class_names))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, class_names


@torch.no_grad()
def predict_one(model, image_path, class_names, eval_tf, device):
    img = Image.open(image_path).convert("RGB")
    x = eval_tf(img).unsqueeze(0).to(device)
    probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    idx = int(probs.argmax())
    return class_names[idx], float(probs[idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet50_pretrained",
                    choices=list(config.MODEL_CONFIGS.keys()))
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    config.ensure_dirs()
    device = config.DEVICE
    model, class_names = load_model(args.model, device)

    data = data_mod.prepare_data(seed=args.seed, verbose=False)
    f_test, y_test = data["test"]
    rng = random.Random(args.seed)
    idxs = rng.sample(range(len(f_test)), min(args.n, len(f_test)))

    eval_tf = data_mod.get_eval_transform()
    disp_tf = data_mod.get_display_transform()

    cols = 4
    rows = (len(idxs) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.2 * rows))
    axes = np.array(axes).reshape(-1)
    n_correct = 0
    for ax, i in zip(axes, idxs):
        path = f_test[i]
        true_name = class_names[y_test[i]]
        pred_name, conf = predict_one(model, path, class_names, eval_tf, device)
        n_correct += int(pred_name == true_name)
        ax.imshow(disp_tf(Image.open(path).convert("RGB")))  # ОРИГИНАЛ
        ok = pred_name == true_name
        ax.set_title(f"истина: {true_name}\nпредсказано: {pred_name} ({conf:.2f})",
                     color="green" if ok else "red", fontsize=10)
        ax.axis("off")
    for ax in axes[len(idxs):]:
        ax.axis("off")

    fig.suptitle(f"Инференс {args.model}: верно {n_correct}/{len(idxs)} "
                 f"(на исходных тестовых картинках)", fontsize=13)
    fig.tight_layout()
    path = os.path.join(config.OUTPUT_DIR, f"inference_{args.model}.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"сохранено: {path}  | верно {n_correct}/{len(idxs)}")


if __name__ == "__main__":
    main()
