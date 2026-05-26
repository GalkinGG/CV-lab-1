import os
import glob
import random
from collections import Counter, defaultdict

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image
from sklearn.model_selection import train_test_split
from torchvision import transforms

import config


# Сканирование датасета и отбор классов
def scan_dataset(root_dir):
    files, colors = [], []
    pattern = os.path.join(root_dir, "**", "*.jpg")
    for path in glob.glob(pattern, recursive=True):
        parts = os.path.basename(path).split("$$")
        if len(parts) >= 4:
            files.append(path)
            colors.append(parts[3])
    if not files:
        raise RuntimeError(
            f"Не найдено ни одной картинки в {root_dir}. Проверьте путь DATA_DIR."
        )
    return files, colors

# Отсеивание малых классов
def select_classes(colors, min_count, exclude):
    counts = Counter(colors)
    kept = sorted(
        c for c, n in counts.items()
        if c not in exclude and n >= min_count
    )
    return kept, counts

# Оставляем только картинки нужных классов
def filter_and_label(files, colors, kept_classes):
    class_to_idx = {c: i for i, c in enumerate(kept_classes)}
    f_out, y_out = [], []
    for path, color in zip(files, colors):
        if color in class_to_idx:
            f_out.append(path)
            y_out.append(class_to_idx[color])
    return f_out, y_out, class_to_idx

# Ограничиваем число объектов в самых крупных классах
def cap_per_class(files, labels, max_per_class, seed):
    if max_per_class is None:
        return files, labels
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for f, y in zip(files, labels):
        by_class[y].append(f)
    f_out, y_out = [], []
    for y, fs in by_class.items():
        if len(fs) > max_per_class:
            fs = rng.sample(fs, max_per_class)
        f_out.extend(fs)
        y_out.extend([y] * len(fs))
    return f_out, y_out

# Аугментации. Используем только те, которые не меняют цвет
def get_train_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(config.IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])

def get_eval_transform():
    return transforms.Compose([
        transforms.Resize(config.RESIZE_SIZE),
        transforms.CenterCrop(config.IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


def get_display_transform():
    return transforms.Compose([
        transforms.Resize(config.RESIZE_SIZE),
        transforms.CenterCrop(config.IMG_SIZE),
    ])



# Датасет. Читаем картинки только в момент обращения.
class CarColorDataset(Dataset):
    def __init__(self, files, labels, transform=None):
        self.files = files
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]



# Балансировка дисбаланса
def compute_class_weights(labels, num_classes):
    counts = Counter(labels)
    total = len(labels)
    weights = torch.ones(num_classes)
    for cls_idx, cnt in counts.items():
        weights[cls_idx] = total / (num_classes * cnt)
    return weights


def compute_sample_weights(labels):
    counts = Counter(labels)
    return [1.0 / counts[l] for l in labels]



# Сборка сплитов и DataLoader'ов
def make_splits(files, labels, seed):
    # Стратифицированное разбиение на train/val/test
    rel_val = config.VAL_RATIO / (config.VAL_RATIO + config.TEST_RATIO)
    f_train, f_tmp, y_train, y_tmp = train_test_split(
        files, labels, test_size=(config.VAL_RATIO + config.TEST_RATIO),
        stratify=labels, random_state=seed,
    )
    f_val, f_test, y_val, y_test = train_test_split(
        f_tmp, y_tmp, test_size=(1 - rel_val),
        stratify=y_tmp, random_state=seed,
    )
    return (f_train, y_train), (f_val, y_val), (f_test, y_test)

# Полный препроцессинг
def prepare_data(data_dir=None, min_count=None, max_per_class=None,
                 seed=None, verbose=True):
    data_dir = data_dir or config.DATA_DIR
    min_count = config.MIN_CLASS_COUNT if min_count is None else min_count
    max_per_class = config.MAX_PER_CLASS if max_per_class is None else max_per_class
    seed = config.SEED if seed is None else seed

    files, colors = scan_dataset(data_dir)
    kept_classes, full_counts = select_classes(colors, min_count, config.EXCLUDE_COLORS)
    files, labels, class_to_idx = filter_and_label(files, colors, kept_classes)
    files, labels = cap_per_class(files, labels, max_per_class, seed)

    train, val, test = make_splits(files, labels, seed)
    num_classes = len(kept_classes)
    class_weights = compute_class_weights(train[1], num_classes)

    if verbose:
        print(f"Всего картинок в датасете: {len(colors)}")
        print(f"Порог min_count={min_count}, исключены: {sorted(config.EXCLUDE_COLORS)}")
        print(f"Оставлено классов: {num_classes} -> {kept_classes}")
        print(f"После фильтрации и cap (max_per_class={max_per_class}): {len(files)} картинок")
        print(f"Сплит: train={len(train[1])}, val={len(val[1])}, test={len(test[1])}")
        tr_counts = Counter(train[1])
        print("Распределение train по классам:")
        for i, name in enumerate(kept_classes):
            print(f"  {name:12s}: {tr_counts.get(i, 0)}")

    return {
        "train": train, "val": val, "test": test,
        "class_names": kept_classes, "num_classes": num_classes,
        "class_weights": class_weights, "class_to_idx": class_to_idx,
        "full_counts": full_counts,
    }

# Строт DataLoader'ы
def build_dataloaders(data, batch_size, num_workers=None, use_sampler=True):
    num_workers = config.NUM_WORKERS if num_workers is None else num_workers
    f_train, y_train = data["train"]
    f_val, y_val = data["val"]
    f_test, y_test = data["test"]

    train_ds = CarColorDataset(f_train, y_train, get_train_transform())
    val_ds = CarColorDataset(f_val, y_val, get_eval_transform())
    test_ds = CarColorDataset(f_test, y_test, get_eval_transform())

    if use_sampler:
        sw = compute_sample_weights(y_train)
        sampler = WeightedRandomSampler(sw, num_samples=len(sw), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                                  num_workers=num_workers, pin_memory=True,
                                  persistent_workers=num_workers > 0)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=True,
                                  persistent_workers=num_workers > 0)

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True,
                            persistent_workers=num_workers > 0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True,
                             persistent_workers=num_workers > 0)
    return train_loader, val_loader, test_loader
