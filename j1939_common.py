"""
j1939_common.py - Shared data loaders, Keras 3 model architectures (M1..M5 + Classifier),
calibrated anomaly scoring, and TP rule-tracker fusion for SAE J1939 IDS.
"""
import json
from pathlib import Path
import numpy as np
import keras
from keras import layers, ops
from sklearn.metrics import precision_recall_fscore_support

EMBED_DIMS = [16, 12, 12, 4, 4, 16]


def load_all(root_dir):
    root = Path(root_dir)
    with open(root / "artifacts" / "dataset_artifacts.json", "r") as f:
        art = json.load(f)

    splits = {
        "ae_train": root / "train" / "ae_train.npz",
        "ae_val": root / "validate" / "ae_val.npz",
        "clf_train": root / "train" / "clf_train.npz",
        "clf_val": root / "validate" / "clf_val.npz",
        "test": root / "test" / "test.npz",
    }
    data = {}
    for name, path in splits.items():
        if path.exists():
            with np.load(path, allow_pickle=False) as npz:
                d = {k: npz[k] for k in npz.files}
                d["cat"] = d["cat"].astype("int32")
                d["num_p"] = np.nan_to_num(d["num_p"].astype("float32"), nan=0.0, posinf=10.0, neginf=-10.0)
                d["num_t"] = np.nan_to_num(d["num_t"].astype("float32"), nan=0.0, posinf=10.0, neginf=-10.0)
                if "viol" in d:
                    d["viol"] = d["viol"].astype("int32")
                if "y_win" not in d:
                    d["y_win"] = np.zeros(len(d["cat"]), dtype="int32")
                if "y_family" not in d:
                    d["y_family"] = np.zeros(len(d["cat"]), dtype="int32")
                data[name] = d
        else:
            data[name] = None
    return art, data


def cat_cardinalities(art):
    if "cardinalities" in art:
        return [int(c) + 2 for c in art["cardinalities"]]
    keys = ["pgn_vocab", "sa_vocab", "da_vocab", "prio_vocab", "tp_ctrl_vocab", "req_pgn_vocab"]
    defaults = [512, 300, 260, 10, 10, 512]
    return [len(art[k]) + 2 if k in art else d for k, d in zip(keys, defaults)]


def check_bounds(D, cards):
    for split_name, d in D.items():
        if d is None:
            continue
        for i, c in enumerate(cards):
            max_id = int(d["cat"][:, :, i].max())
            assert max_id < c, f"[{split_name}] cat[{i}] max={max_id} >= cardinality={c}"


def xs(d):
    return {"cat": d["cat"], "num_p": d["num_p"], "num_t": d["num_t"]}


def ys_ae(d):
    out = {"out_num_p": d["num_p"], "out_num_t": d["num_t"]}
    for i in range(6):
        out[f"out_cat_{i}"] = d["cat"][:, :, i]
    return out


class PositionalEncoding(layers.Layer):
    def __init__(self, seq_len, d_model, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model
        pos = np.arange(seq_len)[:, np.newaxis]
        div = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
        pe = np.zeros((1, seq_len, d_model), dtype="float32")
        pe[0, :, 0::2] = np.sin(pos * div)
        pe[0, :, 1::2] = np.cos(pos * div[:pe[0, :, 1::2].shape[-1]])
        self.pe = self.add_weight(
            name="pe", shape=(1, seq_len, d_model), initializer=keras.initializers.Constant(pe), trainable=False
        )

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"seq_len": self.seq_len, "d_model": self.d_model})
        return cfg

    def call(self, x):
        return x + self.pe[:, :ops.shape(x)[1], :]


def embed_inputs(cat_in, num_p_in, num_t_in, cards, drop, training_noise=0.03):
    embs = []
    for i, (c, dim) in enumerate(zip(cards, EMBED_DIMS)):
        tok = ops.take(cat_in, i, axis=-1)
        embs.append(layers.Embedding(c, dim, name=f"emb_{i}")(tok))
    cat_emb = layers.SpatialDropout1D(drop)(layers.Concatenate(axis=-1)(embs))
    num_p_noisy = layers.GaussianNoise(training_noise)(num_p_in)
    num_t_noisy = layers.GaussianNoise(training_noise)(num_t_in)
    return cat_emb, num_p_noisy, num_t_noisy


def build_decoder(z, T, cards, drop):
    h = layers.RepeatVector(T)(z)
    h = layers.Dense(96, activation="gelu")(h)
    h = layers.LayerNormalization()(h)
    h = layers.Dropout(drop)(h)
    h = layers.Dense(96, activation="gelu")(h)
    outputs = {
        "out_num_p": layers.Dense(8, name="out_num_p")(h),
        "out_num_t": layers.Dense(7, name="out_num_t")(h),
    }
    for i, c in enumerate(cards):
        outputs[f"out_cat_{i}"] = layers.Dense(c, name=f"out_cat_{i}")(h)
    return outputs


def build_ae(kind, T, cards, lat=16, drop=0.15):
    cat_in = keras.Input(shape=(T, 6), dtype="int32", name="cat")
    num_p_in = keras.Input(shape=(T, 8), dtype="float32", name="num_p")
    num_t_in = keras.Input(shape=(T, 7), dtype="float32", name="num_t")
    cat_emb, num_p, num_t = embed_inputs(cat_in, num_p_in, num_t_in, cards, drop)

    if kind == "mlp":
        x = layers.Flatten()(layers.Concatenate(axis=-1)([cat_emb, num_p, num_t]))
        x = layers.Dropout(drop)(layers.LayerNormalization()(layers.Dense(128, activation="gelu")(x)))
        x = layers.Dense(64, activation="gelu")(x)
        z = layers.Dense(lat, name="latent")(x)
    elif kind == "cnn":
        x = layers.Concatenate(axis=-1)([cat_emb, num_p, num_t])
        x = layers.Dropout(drop)(layers.LayerNormalization()(layers.Conv1D(64, 3, padding="same", activation="gelu")(x)))
        x = layers.GlobalAveragePooling1D()(layers.Conv1D(64, 3, strides=2, padding="same", activation="gelu")(x))
        z = layers.Dense(lat, name="latent")(x)
    elif kind == "lstm":
        x = layers.Concatenate(axis=-1)([cat_emb, num_p, num_t])
        x = layers.GlobalAveragePooling1D()(layers.Bidirectional(layers.LSTM(32, return_sequences=True, dropout=drop))(x))
        z = layers.Dense(lat, name="latent")(x)
    elif kind == "cnnattn":
        x = layers.Concatenate(axis=-1)([cat_emb, num_p, num_t])
        x = layers.LayerNormalization()(layers.Conv1D(64, 3, padding="same", activation="gelu")(x))
        x = PositionalEncoding(T, 64)(x)
        attn = layers.MultiHeadAttention(num_heads=4, key_dim=16, dropout=drop)(x, x)
        x = layers.GlobalAveragePooling1D()(layers.LayerNormalization()(x + attn))
        z = layers.Dense(lat, name="latent")(x)
    elif kind == "dual":
        p_h = layers.Concatenate(axis=-1)([cat_emb, num_p])
        p_h = layers.Dropout(drop)(layers.LayerNormalization()(layers.Dense(64, activation="gelu")(p_h)))
        p_h = layers.Dense(48, activation="gelu")(p_h)
        p_vec = layers.Dense(32, activation="gelu")(
            layers.Concatenate()([layers.GlobalAveragePooling1D()(p_h), layers.GlobalMaxPooling1D()(p_h)])
        )
        t_h = PositionalEncoding(T, 32)(layers.Dense(32, activation="gelu")(num_t))
        t_attn = layers.MultiHeadAttention(num_heads=4, key_dim=8, dropout=drop)(t_h, t_h)
        t_h = layers.LayerNormalization()(t_h + t_attn)
        t_h = layers.LayerNormalization()(t_h + layers.Dense(32, activation="gelu")(t_h))
        t_vec = layers.GlobalAveragePooling1D()(t_h)
        fused = layers.Dropout(drop)(layers.LayerNormalization()(layers.Concatenate()([p_vec, t_vec])))
        z = layers.Dense(lat, activation="gelu", name="latent")(fused)
    else:
        raise ValueError(f"Unknown model: {kind}")

    return keras.Model(inputs=[cat_in, num_p_in, num_t_in], outputs=build_decoder(z, T, cards, drop), name=f"ae_{kind}")


def compile_ae(model, lr, wd, total_steps):
    sched = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=lr * 0.05,
        decay_steps=max(total_steps, 10),
        alpha=0.01,
        warmup_target=lr,
        warmup_steps=max(total_steps // 15, 1),
    )
    losses = {"out_num_p": keras.losses.Huber(1.0), "out_num_t": keras.losses.Huber(1.0)}
    weights = {"out_num_p": 1.0, "out_num_t": 1.0}
    for i in range(6):
        losses[f"out_cat_{i}"] = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        weights[f"out_cat_{i}"] = 0.5
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=sched, weight_decay=wd, clipnorm=1.0),
        loss=losses,
        loss_weights=weights,
    )


def build_classifier(T, cards, n_classes, drop=0.2):
    cat_in = keras.Input(shape=(T, 6), dtype="int32", name="cat")
    num_p_in = keras.Input(shape=(T, 8), dtype="float32", name="num_p")
    num_t_in = keras.Input(shape=(T, 7), dtype="float32", name="num_t")
    cat_emb, num_p, num_t = embed_inputs(cat_in, num_p_in, num_t_in, cards, drop, training_noise=0.02)

    p_h = layers.LayerNormalization()(layers.Dense(64, activation="gelu")(layers.Concatenate(axis=-1)([cat_emb, num_p])))
    p_vec = layers.Concatenate()([layers.GlobalAveragePooling1D()(p_h), layers.GlobalMaxPooling1D()(p_h)])

    t_h = PositionalEncoding(T, 32)(layers.Dense(32, activation="gelu")(num_t))
    t_h = layers.LayerNormalization()(t_h + layers.MultiHeadAttention(num_heads=4, key_dim=8, dropout=drop)(t_h, t_h))
    t_vec = layers.GlobalAveragePooling1D()(t_h)

    x = layers.Dropout(drop)(layers.Concatenate()([p_vec, t_vec]))
    x = layers.Dropout(drop)(layers.LayerNormalization()(layers.Dense(64, activation="gelu")(x)))
    return keras.Model(inputs=[cat_in, num_p_in, num_t_in], outputs=layers.Dense(n_classes, name="logits")(x), name="j1939_classifier")


def per_frame_errors(model, d, batch_size=1024):
    preds = model.predict(xs(d), batch_size=batch_size, verbose=0)
    err_p = np.mean((d["num_p"] - preds["out_num_p"]) ** 2, axis=-1)
    err_t = np.mean((d["num_t"] - preds["out_num_t"]) ** 2, axis=-1)
    err_c = np.zeros_like(err_p)
    for i in range(6):
        logits = preds[f"out_cat_{i}"]
        lmax = np.max(logits, axis=-1, keepdims=True)
        log_probs = logits - lmax - np.log(np.sum(np.exp(logits - lmax), axis=-1, keepdims=True))
        nll = -np.take_along_axis(log_probs, d["cat"][:, :, i][..., None], axis=-1).squeeze(-1)
        err_c += nll / 6.0
    err = np.stack([err_p, err_t, err_c], axis=-1)
    viol = d["viol"] if "viol" in d else np.zeros(err_p.shape, dtype="int32")
    return {"err": err, "viol": viol}


def fit_normalizer(Ev_half_a):
    flat = Ev_half_a["err"].reshape(-1, 3)
    med = np.median(flat, axis=0)
    iqr = np.maximum(np.percentile(flat, 75, axis=0) - np.percentile(flat, 25, axis=0), 1e-4)
    return {"med": med, "iqr": iqr}


def window_scores(E, q):
    norm_err = np.maximum(0.0, (E["err"] - q["med"]) / q["iqr"])
    frame_score = np.mean(norm_err, axis=-1)
    ae_mean = np.mean(frame_score, axis=-1)
    ae_max = np.max(frame_score, axis=-1)
    viol_any = (np.max(E["viol"], axis=-1) > 0).astype("float32")
    # Fixed hybrid fusion: strong ae_mean + deterministic TP state-tracker override
    hybrid = ae_mean + 500.0 * viol_any
    return {"ae_mean": ae_mean, "ae_max": ae_max, "hybrid": hybrid}


def binary_metrics(scores, y_true, threshold):
    y_pred = (scores > threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "fpr": fp / max(fp + tn, 1)}
