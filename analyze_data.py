from collections import Counter

import config
import data as data_mod
import plots


def main():
    config.ensure_dirs()
    files, colors = data_mod.scan_dataset(config.DATA_DIR)
    counts = Counter(colors)

    print(f"Всего фронтальных картинок: {len(colors)}")
    print(f"Уникальных значений цвета: {len(counts)}\n")
    print("Полное распределение (по убыванию):")
    for c, n in counts.most_common():
        mark = "  [исключён]" if c in config.EXCLUDE_COLORS else ""
        print(f"  {c:14s}: {n:6d}{mark}")

    print("\nЗависимость числа классов от порога min_count "
          f"(всегда исключаем {sorted(config.EXCLUDE_COLORS)}):")
    print(f"  {'порог':>6} | {'классов':>7} | оставшиеся (самый редкий)")
    for thr in [100, 200, 300, 400, 500, 600, 800, 1000]:
        kept = sorted(c for c, n in counts.items()
                      if c not in config.EXCLUDE_COLORS and n >= thr)
        if kept:
            rarest = min(kept, key=lambda c: counts[c])
            print(f"  {thr:>6} | {len(kept):>7} | редчайший: {rarest} ({counts[rarest]})")
        else:
            print(f"  {thr:>6} | {0:>7} |")

    # График распределения с текущим порогом.
    kept_now = set(c for c, n in counts.items()
                   if c not in config.EXCLUDE_COLORS and n >= config.MIN_CLASS_COUNT)
    plots.plot_class_distribution(counts, kept_now)
    print(f"\nТекущий порог в config: min_count={config.MIN_CLASS_COUNT} "
          f"-> {len(kept_now)} классов: {sorted(kept_now)}")


if __name__ == "__main__":
    main()
