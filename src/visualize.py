import json
from pathlib import Path
from typing import Annotated

import joblib
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import typer
from matplotlib.colors import BoundaryNorm, ListedColormap
from tensorflow import keras

from config import *
from data_processing import (
    center_crop,
    compute_stats,
    get_borders,
    get_dataset,
    neighborhood_features,
    normalize,
)
from metrics import MaskedAUCPR, masked_weighted_bce


def resolve_threshold(model_path: Path, user_threshold: float | None) -> float:
    if user_threshold is not None:
        return user_threshold

    if model_path.suffix.lower() == ".joblib":

        with (Path(OUT_DIR) / "baselines_metrics.json").open("r", encoding="utf-8") as f:
            records = json.load(f)

        stem = model_path.stem.lower()
        for rec in records:
            name = rec.get("model", "").lower()
            if ("logreg" in stem and "logistic" in name) or ("rf" in stem and "randomforest" in name):
                    return float(rec["threshold"])

    return 0.5


def load_predictor(model_path: Path):
    suffix = model_path.suffix.lower()

    if suffix == ".keras":
        model = keras.models.load_model(
            model_path,
            custom_objects={
                "masked_weighted_bce": masked_weighted_bce,
                "MaskedAUCPR": MaskedAUCPR(),
            },
        )
        return lambda x_crop32, _: tf.sigmoid(model(x_crop32, training=False)).numpy()[..., 0]

    if suffix == ".joblib":
        loaded = joblib.load(model_path)
        model = loaded["model"] if isinstance(loaded, dict) else loaded

        def predict_2d(_, x_crop34):
            N = x_crop34.shape[0]
            feats = neighborhood_features(x_crop34).reshape(-1, x_crop34.shape[-1] * 9)
            probs = model.predict_proba(feats)[:, 1]
            return probs.reshape(N, CROP, CROP)

        return predict_2d


def prepare_vis_test_dataset(batch_size: int = BATCH_SIZE):

    train_raw = get_dataset("train")
    test_raw = get_dataset("test")
    stats = compute_stats(train_raw)
    borders = get_borders(stats)

    def map_fn(x, y):
        x_norm, y_norm = normalize(x, y, borders=borders)
        x32, y32 = center_crop(x_norm, y_norm, crop=CROP)
        x34, _ = center_crop(x_norm, y_norm, crop=CROP + 2)
        return x32, x34, y32

    return test_raw.map(map_fn).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def main(
    model_path: Annotated[Path, typer.Argument(help="Path to the model (.keras or .joblib)")],
    threshold: Annotated[float | None, typer.Option("--threshold", "-t", help="Binarization threshold")] = None,
    min_fire: Annotated[int, typer.Option("--min-fire", help="Minimal number of fire pixels for a tile")] = 30,
    out_dir: Annotated[Path, typer.Option("--out-dir", "-o", help="Folder for outputs")] = Path("./illustrations"),
):
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    active_threshold = resolve_threshold(model_path, threshold)
    predict_fn = load_predictor(model_path)
    test_ds = prepare_vis_test_dataset()

    candidates = []  # (iou, prev_mask, true_mask, pred_vis)

    for x32_b, x34_b, y32_b in test_ds:
        x32_np = x32_b.numpy()
        x34_np = x34_b.numpy()
        y32_np = y32_b.numpy()

        probs_b = predict_fn(x32_np, x34_np)

        for i in range(len(x32_np)):
            prev_m = x32_np[i, ..., -1]
            true_m = y32_np[i, ..., 0]
            pred_bin = (probs_b[i] >= active_threshold).astype(np.float32)

            valid = true_m >= 0
            t_fire = (true_m == 1) & valid
            p_fire = (pred_bin == 1) & valid

            if np.sum(t_fire) < min_fire:
                continue

            inter = np.sum(t_fire & p_fire)
            union = np.sum(t_fire | p_fire)
            iou = float(inter / union) if union > 0 else 0.0

            pred_vis = np.where(valid, pred_bin, -1.0)
            candidates.append((iou, prev_m, true_m, pred_vis))

    if len(candidates) < 6:
        print(f"Found {len(candidates)} tiles with more than {min_fire} fire pixels. Try smaller --min-fire.")
        raise typer.Exit(code=1)

    candidates.sort(key=lambda item: item[0])
    selected = candidates[:3] + candidates[-3:]

    cmap = ListedColormap(["#2b2b2b", "#bdbdbd", "#ff4500"])
    norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], cmap.N)

    fig, axs = plt.subplots(3, 6, figsize=(13, 7.0), dpi=200)
    row_labels = ["Prev Fire\nMask", "Target\nFire Mask", f"Predicted\n({model_path.stem})"]

    for col, (iou, prev_m, true_m, pred_vis) in enumerate(selected):
        group = "Worst" if col < 3 else "Best"
        axs[0, col].imshow(prev_m, cmap=cmap, norm=norm, interpolation="nearest")
        axs[0, col].set_title(f"{group} #{col % 3 + 1}\nIoU={iou:.2f}", fontsize=10, fontweight="bold")

        axs[1, col].imshow(true_m, cmap=cmap, norm=norm, interpolation="nearest")
        axs[2, col].imshow(pred_vis, cmap=cmap, norm=norm, interpolation="nearest")

    for row in range(3):
        axs[row, 0].set_ylabel(row_labels[row], fontsize=10, fontweight="bold")
        for col in range(6):
            axs[row, col].set_xticks([])
            axs[row, col].set_yticks([])

    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#2b2b2b", label="No data (-1)"),
        plt.Rectangle((0, 0), 1, 1, color="#bdbdbd", label="No fire (0)"),
        plt.Rectangle((0, 0), 1, 1, color="#ff4500", label="Fire (1)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle(f"Qualitative Examples — {model_path.stem} (threshold={active_threshold:.2f})", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])

    save_path = out_dir / f"vis_{model_path.stem}.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    typer.run(main)
