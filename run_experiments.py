from __future__ import annotations
import os, gc, json, time, hashlib, platform
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler

def env_list(name, default, cast=str):
    raw = os.getenv(name, default)
    return [cast(x.strip()) for x in raw.split(",") if x.strip()]

def env_bool(name, default=False):
    raw = os.getenv(name, "1" if default else "0")
    return raw.strip().lower() in {"1", "true", "yes", "y"}

# GPU memory growth (harmless on CPU); avoids TF grabbing all VRAM up front
for _gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except Exception:
        pass

# ============================================================
# 1. Activations
# ============================================================
PARAM_CLIP_MIN, PARAM_CLIP_MAX = -20.0, 20.0
INIT_PARAMS = {
    "kanb17": {
        "yp1": float(os.getenv("KANB17_YP1", "-0.5")),
        "a": float(os.getenv("KANB17_A", "3.0")),
    },
    "kanb18": {
        "yp1": float(os.getenv("KANB18_YP1", "-0.1")),
        "yp2": float(os.getenv("KANB18_YP2", "-0.2")),
    },
    "kanb21": {
        "yp1": float(os.getenv("KANB21_YP1", "-0.5")),
        "a": float(os.getenv("KANB21_A", "3.0")),
        "b": float(os.getenv("KANB21_B", "1.0")),
    },
}

def _const_init(k, p, fb):
    v = INIT_PARAMS.get(k, {}).get(p)
    return tf.constant_initializer(float(v)) if v is not None else fb

class ClipRange(tf.keras.constraints.Constraint):
    def __call__(self, w):
        return tf.clip_by_value(w, PARAM_CLIP_MIN, PARAM_CLIP_MAX)

def _scalar(init="zeros"):
    return dict(shape=(), initializer=init, trainable=True, constraint=ClipRange())

def _kanb_cubic(t, yp1, yp2):
    return 3.0 * (1.0 - t) ** 2 * t * yp1 + 3.0 * (1.0 - t) * t ** 2 * yp2 + t ** 3

class ParametricGELUActivation(tf.keras.layers.Layer):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.a = self.add_weight(name="a", **_scalar(tf.constant_initializer(1.0)))
        self.b = self.add_weight(name="b", **_scalar(tf.constant_initializer(1.0)))
    def call(self, x):
        return 0.5 * x * (self.a + self.b * tf.math.erf(x / tf.sqrt(2.0)))

class KANB17Activation(tf.keras.layers.Layer):
    """a * quad"""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.yp1 = self.add_weight(name="yp1", **_scalar(_const_init("kanb17", "yp1", tf.random_uniform_initializer(-1., 1.))))
        self.a   = self.add_weight(name="a",   **_scalar(_const_init("kanb17", "a", "zeros")))
    def call(self, x):
        t = tf.math.sigmoid(x)
        quad = 2.0 * t * (1.0 - t) * self.yp1 + t ** 2
        return self.a * quad

class KANB18Activation(tf.keras.layers.Layer):
    """cubic(yp1,yp2) + relu(x)"""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.yp1 = self.add_weight(name="yp1", **_scalar(_const_init("kanb18", "yp1", tf.random_uniform_initializer(-1., 1.))))
        self.yp2 = self.add_weight(name="yp2", **_scalar(_const_init("kanb18", "yp2", tf.random_uniform_initializer(-1., 1.))))
    def call(self, x):
        t = tf.math.sigmoid(x)
        return _kanb_cubic(t, self.yp1, self.yp2) + tf.nn.relu(x)

class KANB21Activation(tf.keras.layers.Layer):
    """max(a*quad, b*x)"""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.yp1 = self.add_weight(name="yp1", **_scalar(_const_init("kanb21", "yp1", tf.random_uniform_initializer(-1., 1.))))
        self.a   = self.add_weight(name="a",   **_scalar(_const_init("kanb21", "a", "ones")))
        self.b   = self.add_weight(name="b",   **_scalar(_const_init("kanb21", "b", "ones")))
    def call(self, x):
        t = tf.math.sigmoid(x)
        quad = 2.0 * t * (1.0 - t) * self.yp1 + t ** 2
        return tf.maximum(self.a * quad, self.b * x)

def get_activation_layer(name, trainable=True):
    n = name.strip().lower()
    if n == "relu": return layers.Activation("relu")
    if n == "gelu": return layers.Activation(tf.nn.gelu)
    if n in ("leakyrelu", "leaky_relu", "lrelu"): return layers.LeakyReLU(alpha=0.01)
    if n == "tanh": return layers.Activation("tanh")
    if n == "sigmoid": return layers.Activation("sigmoid")
    if n == "kanb17": layer = KANB17Activation()
    elif n == "kanb18": layer = KANB18Activation()
    elif n == "kanb21": layer = KANB21Activation()
    elif n in ("parametricgelu", "parametric_gelu", "pgelu"): layer = ParametricGELUActivation()
    else: raise ValueError(f"Unknown activation: {name}")
    layer.trainable = trainable
    return layer

def activation_params(act_layer):
    """Return the current trainable activation parameters as JSON-safe values."""
    out = {}
    for v in act_layer.weights:
        key = v.name.split("/")[-1].split(":")[0]
        val = v.numpy()
        out[key] = float(val) if val.shape == () else val.tolist()
    return out


def final_params_json(act_layer):
    """Dump learned activation params (RQ3). {} for paramless baselines."""
    return json.dumps(activation_params(act_layer))


def optimizer_learning_rate(optimizer):
    """Read the optimizer's current LR, including callback-updated variables."""
    value = optimizer.learning_rate
    try:
        return float(tf.keras.backend.get_value(value))
    except (TypeError, ValueError):
        return float(value(optimizer.iterations).numpy())


def set_optimizer_learning_rate(optimizer, value):
    """Set a callback-managed scalar learning rate."""
    learning_rate = optimizer.learning_rate
    try:
        learning_rate.assign(float(value))
    except AttributeError:
        tf.keras.backend.set_value(learning_rate, float(value))


class WarmRestartAtLowLR(tf.keras.callbacks.Callback):
    """Reset Adam's LR after ReduceLROnPlateau drives it below a threshold.

    This callback is intentionally placed after ReduceLROnPlateau. It performs a
    small, pre-specified number of restarts and records exactly when they occur.
    """

    def __init__(self, threshold, restart_lr, max_restarts=1, verbose=0):
        super().__init__()
        self.threshold = float(threshold)
        self.restart_lr = float(restart_lr)
        self.max_restarts = int(max_restarts)
        self.verbose = int(verbose)
        self.events = []

    def on_epoch_end(self, epoch, logs=None):
        if len(self.events) >= self.max_restarts:
            return

        current_lr = optimizer_learning_rate(self.model.optimizer)
        if current_lr > self.threshold * (1.0 + 1e-12):
            return

        set_optimizer_learning_rate(self.model.optimizer, self.restart_lr)
        event = {
            "epoch": int(epoch) + 1,
            "learning_rate_before": float(current_lr),
            "learning_rate_after": float(self.restart_lr),
            "val_loss": (
                float(logs["val_loss"])
                if logs and logs.get("val_loss") is not None
                else None
            ),
        }
        self.events.append(event)
        if self.verbose:
            print(
                f"\nEpoch {event['epoch']}: warm LR restart "
                f"{current_lr:.6g} -> {self.restart_lr:.6g}"
            )


class ParameterHistory(tf.keras.callbacks.Callback):
    """Persist activation parameters and losses at fixed epoch checkpoints."""

    def __init__(self, act_layers, out_csv, interval, total_epochs, metadata):
        super().__init__()
        self.act_layers = list(act_layers)
        self.out_csv = Path(out_csv)
        self.interval = int(interval)
        self.total_epochs = int(total_epochs)
        self.metadata = dict(metadata)
        self.rows = []
        self.last_completed_epoch = 0
        self.last_logs = {}
        self.saved_epochs = set()

    def _snapshot(self, completed_epoch, logs=None):
        if completed_epoch in self.saved_epochs:
            return
        logs = logs or {}
        learning_rate = optimizer_learning_rate(self.model.optimizer)
        common = {
            **self.metadata,
            "epoch": int(completed_epoch),
            "learning_rate": learning_rate,
            "loss": float(logs["loss"]) if logs.get("loss") is not None else np.nan,
            "val_loss": float(logs["val_loss"]) if logs.get("val_loss") is not None else np.nan,
        }
        for layer_index, act_layer in enumerate(self.act_layers):
            params = activation_params(act_layer)
            for parameter_name, parameter_value in params.items():
                value = np.asarray(parameter_value)
                self.rows.append({
                    **common,
                    "layer_index": int(layer_index),
                    "parameter_name": parameter_name,
                    "parameter_value": (
                        float(value) if value.shape == () else json.dumps(value.tolist())
                    ),
                })
        self.saved_epochs.add(int(completed_epoch))
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.rows).to_csv(self.out_csv, index=False)

    def on_train_begin(self, logs=None):
        self._snapshot(0, logs)

    def on_epoch_end(self, epoch, logs=None):
        completed_epoch = int(epoch) + 1
        self.last_completed_epoch = completed_epoch
        self.last_logs = dict(logs or {})
        if completed_epoch % self.interval == 0 or completed_epoch == self.total_epochs:
            self._snapshot(completed_epoch, logs)

    def on_train_end(self, logs=None):
        # Early stopping can end on an epoch that is not a multiple of the interval.
        if self.last_completed_epoch not in self.saved_epochs:
            self._snapshot(self.last_completed_epoch, self.last_logs)

class TransformerBlockSharedAct(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, act_layer, rate, causal):
        super().__init__()
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.ffn_dense1 = layers.Dense(ff_dim)
        self.ffn_act = act_layer
        self.ffn_dense2 = layers.Dense(embed_dim)
        self.ln1 = layers.LayerNormalization(epsilon=1e-6)
        self.ln2 = layers.LayerNormalization(epsilon=1e-6)
        self.d1 = layers.Dropout(rate)
        self.d2 = layers.Dropout(rate)
        self.causal = causal
    def call(self, inputs, training=False):
        a = self.att(inputs, inputs, use_causal_mask=self.causal)
        a = self.d1(a, training=training)
        o1 = self.ln1(inputs + a)
        f = self.ffn_dense1(o1)
        f = self.ffn_act(f)
        f = self.ffn_dense2(f)
        f = self.d2(f, training=training)
        return self.ln2(o1 + f)

# ============================================================
# 2. Data prep  (from pipeline.py)
# ============================================================
HORIZONS = range(1, 7)
REGION_TARGET = {"Aegean": "mmsi", "Brest": "Target_mmsi"}

# reads the Phase A parquet files and prepares the multi-horizon supervised datasets
def load_grids(region, base="processed"):
    out = {}
    for f in sorted(Path(base, region).glob("*.parquet")):
        out[int(f.stem)] = pd.read_parquet(f)
    return out

# turns a single grid's DataFrame into X, Y, valid masks for all horizons
def make_supervised(g, target, horizons=HORIZONS):
    real = g["is_real"]
    feat_cols = [c for c in g.columns if c not in {"grid_id", "source", "is_real"}]
    X = g[feat_cols] # input features
    feat_ok = real & X.notna().all(axis=1) # a row is valid if it is real and all features are non-NaN
    Y, valid = {}, {}
    for h in horizons:
        Y[h] = g[target].shift(-h) # pulls the target value from h steps ahead into the current row
        valid[h] = feat_ok & real.shift(-h, fill_value=False)
    Y = pd.DataFrame({f"y_t+{h}": Y[h] for h in horizons})
    valid = pd.DataFrame({f"ok_t+{h}": valid[h] for h in horizons})
    return X, Y, valid

def prepare_grid(g, target, horizons=HORIZONS, train_frac=0.70, val_frac=0.15):
    X, Y, valid = make_supervised(g, target, horizons)
    n = len(g) # total number of rows in the grid's DataFrame/number of time bins
    c1 = g.index[int(n * train_frac)] # 70% of the way through the index
    c2 = g.index[int(n * (train_frac + val_frac))] # 85% of the way through the index
    split = pd.Series("train", index=g.index)
    split[g.index >= c1] = "val"
    split[g.index >= c2] = "test"
    for h in horizons:
        valid[f"ok_t+{h}"] &= split.shift(-h).eq(split)
    fit = (split == "train") & g["is_real"] & X.notna().all(axis=1)
    scaler = StandardScaler().fit(X[fit])       # fit the scaler only on valid training rows
    Xs = (X - scaler.mean_) / scaler.scale_          # NaN-safe transform
    return {"X": Xs, "Y": Y, "valid": valid, "split": split,
            "y_now": g[target], "target_series": g[target]}

def build_datasets(base="processed"):
    ds = {}
    for region, target in REGION_TARGET.items():
        for gid, g in load_grids(region, base).items():
            ds[(region, gid)] = prepare_grid(g, target)
    return ds

# ============================================================
# 3. Model and training
# ============================================================
D_MODEL = int(os.getenv("D_MODEL", "64"))
N_LAYERS = int(os.getenv("N_LAYERS", "2"))
N_HEADS = int(os.getenv("N_HEADS", "4"))
FF_DIM = int(os.getenv("FF_DIM", "128"))
DROPOUT = float(os.getenv("DROPOUT", "0.1"))

if D_MODEL % N_HEADS != 0:
    raise ValueError(
        f"D_MODEL={D_MODEL} must be divisible by N_HEADS={N_HEADS}"
    )

class FeatureTokenizer(layers.Layer):
    def __init__(self, d_model=D_MODEL, **kw):
        super().__init__(**kw)
        self.d_model = d_model
        self.proj = layers.Dense(d_model)
    def build(self, input_shape):
        self.pos = self.add_weight(name="pos", shape=(input_shape[-1], self.d_model), initializer="zeros") # adds a learned positional embedding for each feature
    def call(self, x):
        return self.proj(tf.expand_dims(x, -1)) + self.pos # turns each of the scalars into a length-1 token

# confirms RQ4: each Transformer block gets its own fresh instance of the activation layer, 
# so that each block can learn its own parameters. The shared act is only within a single 
# block (for the two dense layers of the FFN).

def build_encoder(input_dim, activation, d_model=D_MODEL, n_layers=N_LAYERS,
                  n_heads=N_HEADS, ff_dim=FF_DIM, dropout=DROPOUT, kanb_trainable=True):
    inp = layers.Input(shape=(input_dim,), name="features")
    x = FeatureTokenizer(d_model)(inp)
    acts = []
    for _ in range(n_layers):
        act = get_activation_layer(activation, trainable=kanb_trainable)
        acts.append(act)
        x = TransformerBlockSharedAct(d_model, n_heads, ff_dim, act, dropout, causal=False)(x)
    pooled = layers.GlobalAveragePooling1D()(x)
    return tf.keras.Model(inp, pooled, name="encoder_body"), acts

def build_model(input_dim, activation, out_act=None, kanb_trainable=True):
    body, acts = build_encoder(input_dim, activation, kanb_trainable=kanb_trainable)
    out = layers.Dense(6, activation=out_act, name="horizons")(body.output)
    return tf.keras.Model(body.input, out, name="kanb_forecaster"), acts

def clip0(y):
    return np.maximum(0.0, y)

def horizon_mae(h):
    def fn(y_true, y_pred):
        yp = tf.maximum(0.0, y_pred[:, h])
        return tf.reduce_mean(tf.abs(y_true[:, h] - yp))
    fn.__name__ = f"mae_t{h+1}"
    return fn

PER_HORIZON_METRICS = [horizon_mae(h) for h in range(6)]

def get_split_arrays(d):
    allok = d["valid"].all(axis=1)
    out = {}
    for sp in ("train", "val", "test"):
        m = (d["split"] == sp) & allok
        out[sp] = (d["X"][m].to_numpy("float32"), d["Y"][m].to_numpy("float32"))
    return out

def persistence_mae(d, split="test"):
    m = (d["split"] == split) & d["valid"].all(axis=1)
    y = d["Y"][m].to_numpy("float32")
    yhat = d["y_now"][m].to_numpy("float32")[:, None]
    return np.abs(y - yhat).mean(axis=0)

def seasonal_persistence_mae(d, period=4, split="test"):
    """Seasonal-naive forecast using the most recent observed value at the same phase."""
    m = (d["split"] == split) & d["valid"].all(axis=1)
    y = d["Y"][m].to_numpy("float32")
    preds = []
    for h in HORIZONS:
        # target is t+h; move back whole periods until the source is <= t
        back = period * int(np.ceil(h / period)) - h
        preds.append(d["target_series"].shift(back)[m].to_numpy("float32"))
    return np.abs(y - np.column_stack(preds)).mean(axis=0)

def run_once(
    datasets,
    region,
    grid,
    activation,
    seed=0,
    epochs=150,
    batch=512,
    lr=1e-3,
    adam_epsilon=1e-7,
    use_early_stopping=False,
    patience=20,
    min_delta=1e-4,
    evaluate_test=False,
    verbose=0,
    kanb_trainable=True,
    lr_schedule="none",
    lr_schedule_factor=0.5,
    lr_schedule_patience=10,
    lr_schedule_min_lr=1e-6,
    lr_schedule_min_delta=1e-4,
    lr_restart_threshold=1e-5,
    lr_restart_value=None,
    lr_restart_max=1,
    param_log_interval=0,
    param_history_path=None,
    experiment_id="baseline",
):
    """Run one series/activation/seed and always evaluate on validation data."""
    d = datasets[(region, grid)]
    tf.keras.utils.set_random_seed(seed)
    arr = get_split_arrays(d)
    Xtr, ytr = arr["train"]; Xva, yva = arr["val"]; Xte, yte = arr["test"]
    model, acts = build_model(Xtr.shape[1], activation, kanb_trainable=kanb_trainable)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=lr,
            epsilon=adam_epsilon,
        ),
        loss="mae",
        metrics=PER_HORIZON_METRICS,
    )

    callbacks = []
    if use_early_stopping:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                mode="min",
                patience=patience,
                min_delta=min_delta,
                restore_best_weights=True,
            )
        )

    warm_restart_callback = None
    if lr_schedule in {"reduce_on_plateau", "reduce_on_plateau_warm_restart"}:
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                mode="min",
                factor=lr_schedule_factor,
                patience=lr_schedule_patience,
                min_lr=lr_schedule_min_lr,
                min_delta=lr_schedule_min_delta,
                verbose=1 if verbose else 0,
            )
        )

    if lr_schedule == "reduce_on_plateau_warm_restart":
        restart_value = float(lr if lr_restart_value is None else lr_restart_value)
        warm_restart_callback = WarmRestartAtLowLR(
            threshold=lr_restart_threshold,
            restart_lr=restart_value,
            max_restarts=lr_restart_max,
            verbose=1 if verbose else 0,
        )
        callbacks.append(warm_restart_callback)

    if param_log_interval > 0:
        if param_history_path is None:
            raise ValueError("param_history_path is required when param_log_interval > 0")
        callbacks.append(
            ParameterHistory(
                acts,
                param_history_path,
                interval=param_log_interval,
                total_epochs=epochs,
                metadata={
                    "experiment_id": experiment_id,
                    "region": region,
                    "grid_id": grid,
                    "activation": activation,
                    "seed": seed,
                    "depth": N_LAYERS,
                    "lr_schedule": lr_schedule,
                },
            )
        )

    t0 = time.time()
    hist = model.fit(
        Xtr,
        ytr,
        validation_data=(Xva, yva),
        epochs=epochs,
        batch_size=batch,
        callbacks=callbacks,
        verbose=verbose,
    )
    train_time = time.time() - t0

    # Hyperparameter selection is based only on the validation split.
    val_pred = clip0(model.predict(Xva, verbose=0))
    val_model_mae = np.abs(yva - val_pred).mean(axis=0)
    val_pers = persistence_mae(d, "val")
    val_pers_mean = float(val_pers.mean())
    val_relative_mae = (
        float(val_model_mae.mean() / val_pers_mean)
        if val_pers_mean > 0
        else float("nan")
    )

    val = hist.history["val_loss"]
    rec = {
        "region": region,
        "grid_id": grid,
        "activation": activation,
        "seed": seed,
        "epochs": epochs,
        "epochs_requested": epochs,
        "epochs_ran": len(hist.history["loss"]),
        "batch": batch,
        "learning_rate": float(lr),
        "learning_rate_final": optimizer_learning_rate(model.optimizer),
        "adam_epsilon": float(adam_epsilon),
        "lr_schedule": lr_schedule,
        "lr_schedule_factor": lr_schedule_factor if lr_schedule != "none" else None,
        "lr_schedule_patience": lr_schedule_patience if lr_schedule != "none" else None,
        "lr_schedule_min_lr": lr_schedule_min_lr if lr_schedule != "none" else None,
        "lr_schedule_min_delta": lr_schedule_min_delta if lr_schedule != "none" else None,
        "lr_restart_threshold": (
            lr_restart_threshold
            if lr_schedule == "reduce_on_plateau_warm_restart"
            else None
        ),
        "lr_restart_value": (
            float(lr if lr_restart_value is None else lr_restart_value)
            if lr_schedule == "reduce_on_plateau_warm_restart"
            else None
        ),
        "lr_restart_max": (
            int(lr_restart_max)
            if lr_schedule == "reduce_on_plateau_warm_restart"
            else None
        ),
        "lr_restart_count": (
            len(warm_restart_callback.events) if warm_restart_callback else 0
        ),
        "lr_restart_events": json.dumps(
            warm_restart_callback.events if warm_restart_callback else []
        ),
        "param_log_interval": int(param_log_interval),
        "param_history_file": str(param_history_path) if param_history_path else None,
        "use_early_stopping": bool(use_early_stopping),
        "evaluate_test": bool(evaluate_test),
        "patience": patience if use_early_stopping else None,
        "min_delta": min_delta if use_early_stopping else None,
        "depth": N_LAYERS,
        "heads": N_HEADS,
        "d_model": D_MODEL,
        "ff_dim": FF_DIM,
        "dropout": DROPOUT,
        "initial_params": json.dumps(INIT_PARAMS.get(activation.lower(), {}), sort_keys=True),
        "train_time_s": round(train_time, 1),
        "n_val": int(len(yva)),
        "n_test": int(len(yte)),
        "val_loss_final": float(val[-1]),
        "val_loss_best": float(np.min(val)),
        "val_loss_best_epoch": int(np.argmin(val) + 1),
        "kanb_trainable": bool(kanb_trainable),
        "final_params": json.dumps([json.loads(final_params_json(a)) for a in acts]),
        "val_relative_mae": val_relative_mae,
        "val_skill_persistence": float(1.0 - val_relative_mae),
    }
    for h in range(6):
        rec[f"val_mae_t{h+1}_model"] = float(val_model_mae[h])
        rec[f"val_mae_t{h+1}_pers"] = float(val_pers[h])

    # The test split stays untouched during tuning and is evaluated only for a final run.
    if evaluate_test:
        pred = clip0(model.predict(Xte, verbose=0))
        model_mae = np.abs(yte - pred).mean(axis=0)
        pers = persistence_mae(d, "test")
        seasonal = seasonal_persistence_mae(d, period=4, split="test")
        for h in range(6):
            rec[f"mae_t{h+1}_model"] = float(model_mae[h])
            rec[f"mae_t{h+1}_pers"] = float(pers[h])
            rec[f"mae_t{h+1}_seasonal4"] = float(seasonal[h])

    return rec

# ============================================================
# 4. The grid
# ============================================================
EXPERIMENT_ID = os.getenv("EXPERIMENT_ID", "baseline")

ACTIVATIONS = env_list("ACTIVATIONS", "kanb21")
SEEDS = env_list("SEEDS", "0,1,2", int)

EPOCHS      = int(os.getenv("EPOCHS", "150"))
BATCH       = int(os.getenv("BATCH", "512"))
LR = float(os.getenv("LR", "1e-3"))
ADAM_EPSILON = float(os.getenv("ADAM_EPSILON", "1e-7"))

LR_SCHEDULE = os.getenv("LR_SCHEDULE", "none").strip().lower()
if LR_SCHEDULE in {"plateau", "reduce", "reduce_lr_on_plateau"}:
    LR_SCHEDULE = "reduce_on_plateau"
if LR_SCHEDULE in {
    "warm_restart",
    "plateau_warm_restart",
    "reduce_on_plateau_with_warm_restart",
}:
    LR_SCHEDULE = "reduce_on_plateau_warm_restart"
LR_SCHEDULE_FACTOR = float(os.getenv("LR_SCHEDULE_FACTOR", "0.5"))
LR_SCHEDULE_PATIENCE = int(os.getenv("LR_SCHEDULE_PATIENCE", "10"))
LR_SCHEDULE_MIN_LR = float(os.getenv("LR_SCHEDULE_MIN_LR", "1e-6"))
LR_SCHEDULE_MIN_DELTA = float(os.getenv("LR_SCHEDULE_MIN_DELTA", "1e-4"))
LR_RESTART_THRESHOLD = float(os.getenv("LR_RESTART_THRESHOLD", "1e-5"))
LR_RESTART_VALUE = float(os.getenv("LR_RESTART_VALUE", str(LR)))
LR_RESTART_MAX = int(os.getenv("LR_RESTART_MAX", "1"))

PARAM_LOG_INTERVAL = int(os.getenv("PARAM_LOG_INTERVAL", "0"))
PARAM_HISTORY_DIR = os.getenv("PARAM_HISTORY_DIR", "results/parameter_history")

USE_EARLY_STOPPING = env_bool("USE_EARLY_STOPPING", False)
PATIENCE = int(os.getenv("PATIENCE", "20"))
MIN_DELTA = float(os.getenv("MIN_DELTA", "1e-4"))

RUN_SCOPE = os.getenv("RUN_SCOPE", "dev").lower()
EVALUATE_TEST = env_bool("EVALUATE_TEST", False)

DEV_SERIES = {
    ("Aegean", 19285),
    ("Aegean", 19653),
    ("Aegean", 19837),
    ("Aegean", 20017),
    ("Brest", 74769),
}

OUT_CSV = os.getenv(
    "OUT_CSV",
    f"results/tuning/{EXPERIMENT_ID}.csv"
)
DATA_DIR    = os.getenv("DATA_DIR", "processed")

if not ACTIVATIONS:
    raise ValueError("ACTIVATIONS must contain at least one activation")
if not SEEDS:
    raise ValueError("SEEDS must contain at least one integer seed")
if LR <= 0 or ADAM_EPSILON <= 0:
    raise ValueError("LR and ADAM_EPSILON must both be positive")
if LR_SCHEDULE not in {
    "none",
    "reduce_on_plateau",
    "reduce_on_plateau_warm_restart",
}:
    raise ValueError(
        "LR_SCHEDULE must be 'none', 'reduce_on_plateau', or "
        "'reduce_on_plateau_warm_restart'"
    )
if not 0.0 < LR_SCHEDULE_FACTOR < 1.0:
    raise ValueError("LR_SCHEDULE_FACTOR must be between 0 and 1")
if LR_SCHEDULE_PATIENCE < 0 or LR_SCHEDULE_MIN_LR <= 0:
    raise ValueError("LR_SCHEDULE_PATIENCE cannot be negative and MIN_LR must be positive")
if LR_SCHEDULE == "reduce_on_plateau_warm_restart":
    if LR_RESTART_THRESHOLD <= 0 or LR_RESTART_VALUE <= LR_RESTART_THRESHOLD:
        raise ValueError(
            "Warm restart requires LR_RESTART_THRESHOLD > 0 and "
            "LR_RESTART_VALUE > LR_RESTART_THRESHOLD"
        )
    if LR_RESTART_THRESHOLD <= LR_SCHEDULE_MIN_LR:
        raise ValueError(
            "LR_RESTART_THRESHOLD must be greater than LR_SCHEDULE_MIN_LR so the "
            "restart can trigger after a ReduceLROnPlateau step"
        )
    if LR_RESTART_MAX <= 0:
        raise ValueError("LR_RESTART_MAX must be positive")
if PARAM_LOG_INTERVAL < 0:
    raise ValueError("PARAM_LOG_INTERVAL cannot be negative")
if EPOCHS <= 0 or BATCH <= 0:
    raise ValueError("EPOCHS and BATCH must both be positive")
if USE_EARLY_STOPPING and PATIENCE < 0:
    raise ValueError("PATIENCE cannot be negative")

def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def write_manifest(out_csv, activations, seeds, epochs, batch, data_dir):
    files = sorted(Path(data_dir).glob("*/*.parquet"))
    manifest = {
        "runner": str(Path(__file__).resolve()), "runner_sha256": _sha256(__file__),
        "output_csv": str(Path(out_csv).resolve()), "data_dir": str(Path(data_dir).resolve()),
        "processed_files": {str(p): _sha256(p) for p in files},
        "experiment_id": EXPERIMENT_ID,
        "activations": list(activations), "seeds": list(seeds), "epochs": epochs,
        "batch": batch,
        "optimizer": {
            "name": "Adam",
            "learning_rate": LR,
            "epsilon": ADAM_EPSILON,
            "schedule": {
                "name": LR_SCHEDULE,
                "factor": LR_SCHEDULE_FACTOR,
                "patience": LR_SCHEDULE_PATIENCE,
                "min_lr": LR_SCHEDULE_MIN_LR,
                "min_delta": LR_SCHEDULE_MIN_DELTA,
                "restart_threshold": (
                    LR_RESTART_THRESHOLD
                    if LR_SCHEDULE == "reduce_on_plateau_warm_restart"
                    else None
                ),
                "restart_learning_rate": (
                    LR_RESTART_VALUE
                    if LR_SCHEDULE == "reduce_on_plateau_warm_restart"
                    else None
                ),
                "max_restarts": (
                    LR_RESTART_MAX
                    if LR_SCHEDULE == "reduce_on_plateau_warm_restart"
                    else 0
                ),
            },
        },
        "initial_parameters": INIT_PARAMS,
        "early_stopping": {
            "enabled": USE_EARLY_STOPPING,
            "patience": PATIENCE,
            "min_delta": MIN_DELTA,
        },
        "run_scope": RUN_SCOPE,
        "evaluate_test": EVALUATE_TEST,
        "parameter_tracking": {
            "interval": PARAM_LOG_INTERVAL,
            "output_directory": str(Path(PARAM_HISTORY_DIR).resolve()),
        },
        "model": {"architecture": "feature-tokenized Transformer, one model per series",
                  "d_model": D_MODEL, "layers": N_LAYERS, "heads": N_HEADS,
                  "ff_dim": FF_DIM, "dropout": DROPOUT},
        "python": platform.python_version(), "tensorflow": tf.__version__,
        "numpy": np.__version__, "pandas": pd.__version__,
    }
    path = Path(out_csv).with_suffix(".manifest.json")
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def validate_resume_config(previous, epochs, batch):
    """Prevent one CSV from silently mixing incompatible configurations."""
    ok = previous
    if "status" in ok.columns:
        ok = ok[ok["status"].fillna("ok").eq("ok")]
    if ok.empty:
        return

    expected = {
        "experiment_id": EXPERIMENT_ID,
        "epochs_requested": epochs,
        "batch": batch,
        "learning_rate": LR,
        "adam_epsilon": ADAM_EPSILON,
        "lr_schedule": LR_SCHEDULE,
        "param_log_interval": PARAM_LOG_INTERVAL,
        "use_early_stopping": USE_EARLY_STOPPING,
        "evaluate_test": EVALUATE_TEST,
        "depth": N_LAYERS,
        "heads": N_HEADS,
        "d_model": D_MODEL,
        "ff_dim": FF_DIM,
        "dropout": DROPOUT,
        "run_scope": RUN_SCOPE,
    }
    if USE_EARLY_STOPPING:
        expected["patience"] = PATIENCE
        expected["min_delta"] = MIN_DELTA
    if LR_SCHEDULE != "none":
        expected["lr_schedule_factor"] = LR_SCHEDULE_FACTOR
        expected["lr_schedule_patience"] = LR_SCHEDULE_PATIENCE
        expected["lr_schedule_min_lr"] = LR_SCHEDULE_MIN_LR
        expected["lr_schedule_min_delta"] = LR_SCHEDULE_MIN_DELTA
    if LR_SCHEDULE == "reduce_on_plateau_warm_restart":
        expected["lr_restart_threshold"] = LR_RESTART_THRESHOLD
        expected["lr_restart_value"] = LR_RESTART_VALUE
        expected["lr_restart_max"] = LR_RESTART_MAX

    missing = [column for column in expected if column not in ok.columns]
    if missing:
        raise ValueError(
            f"Cannot safely resume {OUT_CSV}: existing rows lack configuration columns {missing}. "
            "Use a new EXPERIMENT_ID/OUT_CSV."
        )

    for column, wanted in expected.items():
        observed = ok[column].dropna()
        if isinstance(wanted, bool):
            normalized = observed.astype(str).str.lower().map(
                {"true": True, "false": False, "1": True, "0": False}
            )
            compatible = normalized.notna().all() and normalized.eq(wanted).all()
        elif isinstance(wanted, (int, float)) and not isinstance(wanted, bool):
            numeric = pd.to_numeric(observed, errors="coerce")
            compatible = numeric.notna().all() and np.isclose(
                numeric.to_numpy(dtype=float), float(wanted), rtol=1e-12, atol=1e-15
            ).all()
        else:
            compatible = observed.astype(str).eq(str(wanted)).all()
        if not compatible:
            values = observed.astype(str).unique().tolist()
            raise ValueError(
                f"Cannot resume {OUT_CSV}: {column} has {values}, but this run requests {wanted!r}. "
                "Use a new EXPERIMENT_ID/OUT_CSV."
            )

    for activation, group in ok.groupby("activation"):
        if "initial_params" not in group.columns:
            raise ValueError(
                f"Cannot safely resume {OUT_CSV}: initial_params is missing. "
                "Use a new EXPERIMENT_ID/OUT_CSV."
            )
        wanted = json.dumps(INIT_PARAMS.get(str(activation).lower(), {}), sort_keys=True)
        if not group["initial_params"].dropna().astype(str).eq(wanted).all():
            raise ValueError(
                f"Cannot resume {OUT_CSV}: initial parameters changed for {activation}. "
                "Use a new EXPERIMENT_ID/OUT_CSV."
            )

def run_experiments(out_csv=OUT_CSV, activations=ACTIVATIONS, seeds=SEEDS,
                    epochs=EPOCHS, batch=BATCH, data_dir=DATA_DIR):
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    datasets = build_datasets(data_dir)
    if RUN_SCOPE == "dev":
        missing = DEV_SERIES.difference(datasets)
        if missing:
            raise KeyError(f"Development series missing from {data_dir}: {sorted(missing)}")
        series = [key for key in datasets if key in DEV_SERIES]
    elif RUN_SCOPE == "all":
        series = list(datasets.keys())
    else:
        raise ValueError(f"RUN_SCOPE must be 'dev' or 'all', got {RUN_SCOPE!r}")

    total = len(series) * len(activations) * len(seeds)

    # resume: skip (series, activation, seed) combos already completed successfully
    results, done = [], set()
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        validate_resume_config(prev, epochs, batch)
        results = prev.to_dict("records")
        for r in prev.itertuples():
            st = getattr(r, "status", "ok")
            if pd.isna(st): st = "ok"
            if st == "ok":
                done.add((r.region, int(r.grid_id), r.activation, int(r.seed)))
        print(f"[resume] {len(done)} successful runs already in {out_csv}")

    manifest_path = write_manifest(out_csv, activations, seeds, epochs, batch, data_dir)
    print(f"[provenance] locked configuration -> {manifest_path}")

    i = 0
    for (region, gid) in series:
        for act in activations:
            for seed in seeds:
                i += 1
                if (region, gid, act, seed) in done:
                    print(f"[{i}/{total}] skip {region} {gid} {act} seed={seed} (done)")
                    continue
                print(f"[{i}/{total}] {region} {gid} {act} seed={seed} ...", flush=True)
                gc.collect(); tf.keras.backend.clear_session()
                try:
                    param_history_path = None
                    if PARAM_LOG_INTERVAL > 0:
                        param_history_path = Path(PARAM_HISTORY_DIR) / (
                            f"{EXPERIMENT_ID}__{region}_{gid}__{act}__seed{seed}.csv"
                        )
                    rec = run_once(
                        datasets,
                        region,
                        gid,
                        act,
                        seed=seed,
                        epochs=epochs,
                        batch=batch,
                        lr=LR,
                        adam_epsilon=ADAM_EPSILON,
                        use_early_stopping=USE_EARLY_STOPPING,
                        patience=PATIENCE,
                        min_delta=MIN_DELTA,
                        evaluate_test=EVALUATE_TEST,
                        lr_schedule=LR_SCHEDULE,
                        lr_schedule_factor=LR_SCHEDULE_FACTOR,
                        lr_schedule_patience=LR_SCHEDULE_PATIENCE,
                        lr_schedule_min_lr=LR_SCHEDULE_MIN_LR,
                        lr_schedule_min_delta=LR_SCHEDULE_MIN_DELTA,
                        lr_restart_threshold=LR_RESTART_THRESHOLD,
                        lr_restart_value=LR_RESTART_VALUE,
                        lr_restart_max=LR_RESTART_MAX,
                        param_log_interval=PARAM_LOG_INTERVAL,
                        param_history_path=param_history_path,
                        experiment_id=EXPERIMENT_ID,
                    )
                    rec["experiment_id"] = EXPERIMENT_ID
                    rec["run_scope"] = RUN_SCOPE
                    rec["status"] = "ok"
                    if EVALUATE_TEST:
                        metric = (
                            f"test t+1 MAE {rec['mae_t1_model']:.3f} "
                            f"(pers {rec['mae_t1_pers']:.3f})"
                        )
                    else:
                        metric = f"validation relative MAE {rec['val_relative_mae']:.4f}"
                    print(f"    ok in {rec['train_time_s']}s | {metric}", flush=True)
                except Exception as e:
                    rec = {"region": region, "grid_id": gid, "activation": act, "seed": seed,
                           "experiment_id": EXPERIMENT_ID, "status": "FAIL", "error": str(e)}
                    print(f"    FAIL: {e}", flush=True)
                results.append(rec)
                pd.DataFrame(results).to_csv(out_csv, index=False)   # save after EVERY run

    print(f"\nAll done. {len(results)} rows -> {out_csv}")
    return pd.DataFrame(results)

if __name__ == "__main__":
    print(
        f"experiment={EXPERIMENT_ID} | activations={ACTIVATIONS} | seeds={SEEDS} | "
        f"epochs={EPOCHS} | batch={BATCH} | lr={LR:g} | adam_epsilon={ADAM_EPSILON:g} | "
        f"lr_schedule={LR_SCHEDULE} | param_log_interval={PARAM_LOG_INTERVAL} | "
        f"scope={RUN_SCOPE} | evaluate_test={EVALUATE_TEST}"
    )
    run_experiments()
