"""
train_cnn.py - Huan luyen CNN phat hien viem phoi tu anh X-quang nguc.

Cach chay (Colab hoac may ca nhan):
    python train_cnn.py --data chest_xray --model densenet
    python train_cnn.py --data chest_xray --model cnn

  --data   : thu muc Kaggle "Chest X-Ray Images (Pneumonia)" (chua cac thu muc con
             train/val/test, ben trong co NORMAL va PNEUMONIA). Script GOM TOAN BO anh
             roi chia lai 70/15/15.
  --model  : densenet = DenseNet121 (transfer learning, dong bang)
             cnn      = CNN tu xay (12 layer)

Dau ra trong thu muc --out (mac dinh: ket_qua_<model>):
    pneumonia_model.h5 (densenet) hoac cnn_tu_xay.h5 (cnn), split_train/val/test.csv, history.png, confusion_matrix.png,
    roc_curve.png, metrics.json
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from tensorflow.keras import callbacks, layers, models, optimizers
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.preprocessing.image import ImageDataGenerator

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
CLASSES = ["NORMAL", "PNEUMONIA"]  # NORMAL = 0, PNEUMONIA = 1
EXTS = {".jpg", ".jpeg", ".png"}


# ----------------------------------------------------------------------------
# 1. DU LIEU
# ----------------------------------------------------------------------------
def load_dataframe(data_dir):
    """Gom tat ca anh trong data_dir, nhan lay theo ten thu muc cha.
    Bo qua __MACOSX va cac ban sao long nhau (file zip Kaggle co thu muc chest_xray lap lai)."""
    rows, seen, dup = [], set(), 0
    for p in sorted(Path(data_dir).rglob("*")):
        if "__MACOSX" in p.parts or p.name.startswith("._"):
            continue
        if p.suffix.lower() in EXTS and p.parent.name.upper() in CLASSES:
            key = (p.parent.name.upper(), p.name)
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            rows.append({"path": str(p), "label": p.parent.name.upper()})
    if dup:
        print(f"Bo qua {dup} anh trung ten (ban sao long nhau).")
    if not rows:
        raise SystemExit(f"Khong tim thay anh trong '{data_dir}'. "
                         "Kiem tra lai duong dan --data.")
    return pd.DataFrame(rows)


def split_data(df):
    """Chia 70% train / 15% val / 15% test, chia RIENG TUNG LOP (giong notebook XLA.ipynb),
    nen so anh moi tap khop voi bao cao: train 4.099, val 878, test 879 (khi du 5.856 anh)."""
    parts = {"train": [], "val": [], "test": []}
    for _, g in df.groupby("label"):
        tr, tmp = train_test_split(g, test_size=0.30, random_state=SEED)
        va, te = train_test_split(tmp, test_size=0.50, random_state=SEED)
        parts["train"].append(tr)
        parts["val"].append(va)
        parts["test"].append(te)
    train_df, val_df, test_df = [
        pd.concat(parts[k]).sample(frac=1, random_state=SEED).reset_index(drop=True)
        for k in ("train", "val", "test")]

    n = len(df)
    print(f"\nTong so anh: {n}")
    for name, d in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        counts = d["label"].value_counts().to_dict()
        print(f"  {name:5s}: {len(d):5d} anh ({len(d) / n:.1%})  {counts}")
    return train_df, val_df, test_df


def make_generators(train_df, val_df, test_df):
    # Augmentation CHI ap dung cho train; val/test chi chuan hoa ve [0, 1]
    aug = ImageDataGenerator(rescale=1.0 / 255, rotation_range=15,
                             width_shift_range=0.1, height_shift_range=0.1,
                             zoom_range=0.15, horizontal_flip=True)
    plain = ImageDataGenerator(rescale=1.0 / 255)
    kw = dict(x_col="path", y_col="label", target_size=(IMG_SIZE, IMG_SIZE),
              class_mode="binary", classes=CLASSES, batch_size=BATCH_SIZE)
    gen_train = aug.flow_from_dataframe(train_df, shuffle=True, seed=SEED, **kw)
    gen_val = plain.flow_from_dataframe(val_df, shuffle=False, **kw)
    gen_test = plain.flow_from_dataframe(test_df, shuffle=False, **kw)  # khong xao tron
    return gen_train, gen_val, gen_test


# ----------------------------------------------------------------------------
# 2. MO HINH
# ----------------------------------------------------------------------------
def build_densenet():
    """DenseNet121 (ImageNet) dong bang + dau phan loai nhi phan."""
    base = DenseNet121(weights="imagenet", include_top=False,
                       input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(base.input, out, name="densenet121_pneumonia")


def build_cnn():
    """CNN tu xay: 4 khoi (Conv + MaxPool) -> GAP -> Dense -> Dropout -> Dense."""
    inp = layers.Input((IMG_SIZE, IMG_SIZE, 3))
    x = inp
    for i, filters in enumerate([32, 64, 128, 256], start=1):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu",
                          name=f"conv{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="fc")(x)
    x = layers.Dropout(0.5, name="dropout")(x)
    out = layers.Dense(1, activation="sigmoid", name="output")(x)
    return models.Model(inp, out, name="cnn_tu_xay")


def describe_layers(model):
    n_all = len(model.layers)
    n_conv = sum(isinstance(l, layers.Conv2D) for l in model.layers)
    n_dense = sum(isinstance(l, layers.Dense) for l in model.layers)
    print(f"\n=== {model.name} ===")
    print(f"Tong so layer (len(model.layers), gom ca InputLayer): {n_all}")
    print(f"  - Conv2D: {n_conv} | Dense: {n_dense}")
    print(f"  - Tham so: {model.count_params():,} "
          f"(huan luyen duoc: {sum(int(np.prod(w.shape)) for w in model.trainable_weights):,})")
    return {"total_layers": n_all, "conv2d": n_conv, "dense": n_dense,
            "params": int(model.count_params())}


# ----------------------------------------------------------------------------
# 3. HUAN LUYEN
# ----------------------------------------------------------------------------
def train(model, train_gen, val_gen, epochs, out_dir):
    model.compile(optimizer=optimizers.Adam(learning_rate=1e-4),
                  loss="binary_crossentropy", metrics=["accuracy"])
    cbs = [
        callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                restore_best_weights=True),
        callbacks.ModelCheckpoint(str(out_dir / "best_model.keras"),
                                  monitor="val_loss", save_best_only=True),
    ]
    return model.fit(train_gen, validation_data=val_gen, epochs=epochs,
                     callbacks=cbs)


# ----------------------------------------------------------------------------
# 4. DANH GIA
# ----------------------------------------------------------------------------
def evaluate(model, test_gen, out_dir):
    probs = model.predict(test_gen).ravel()      # p(viem phoi) cho tung anh
    y_true = test_gen.classes                    # dung vi shuffle=False
    y_pred = (probs >= 0.5).astype(int)          # nguong 0.5

    print("\n=== KET QUA TREN TAP TEST ===")
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=2))
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    auc = roc_auc_score(y_true, probs)
    acc = (tn + tp) / cm.sum()
    recall = tp / (tp + fn)
    precision = tp / (tp + fp)
    print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(f"Accuracy={acc:.4f}  Recall(viem phoi)={recall:.4f}  "
          f"Precision={precision:.4f}  ROC-AUC={auc:.4f}")

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], CLASSES)
    ax.set_yticks([0, 1], CLASSES)
    ax.set_xlabel("Du doan")
    ax.set_ylabel("Thuc te")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ROC
    fpr, tpr, _ = roc_curve(y_true, probs)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curve.png", dpi=150)
    plt.close(fig)

    return {"accuracy": float(acc), "recall_pneumonia": float(recall),
            "precision_pneumonia": float(precision), "roc_auc": float(auc),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def plot_history(hist, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, key, title in zip(axes, ["accuracy", "loss"], ["Accuracy", "Loss"]):
        ax.plot(hist.history[key], label="train")
        ax.plot(hist.history["val_" + key], label="val")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "history.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", choices=["densenet", "cnn"], default="densenet")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    out_dir = Path(args.out or f"ket_qua_{args.model}")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataframe(args.data)
    train_df, val_df, test_df = split_data(df)
    train_df.to_csv(out_dir / "split_train.csv", index=False)
    val_df.to_csv(out_dir / "split_val.csv", index=False)
    test_df.to_csv(out_dir / "split_test.csv", index=False)  # luu de tai lap ket qua

    train_gen, val_gen, test_gen = make_generators(train_df, val_df, test_df)

    model = build_densenet() if args.model == "densenet" else build_cnn()
    model.summary()
    layer_info = describe_layers(model)

    hist = train(model, train_gen, val_gen, args.epochs, out_dir)
    plot_history(hist, out_dir)
    metrics = evaluate(model, test_gen, out_dir)

    model.save(out_dir / ("pneumonia_model.h5" if args.model == "densenet" else "cnn_tu_xay.h5"))
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"layers": layer_info, "test": metrics,
                   "epochs_run": len(hist.history["loss"]),
                   "split": {"train": len(train_df), "val": len(val_df),
                             "test": len(test_df)}}, f, indent=2)
    print(f"\nDa luu ket qua vao: {out_dir.resolve()}")


if __name__ == "__main__":
    main()