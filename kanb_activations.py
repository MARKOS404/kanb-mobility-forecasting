"""
kanb_activations.py — αποσπάσματα από το kanbv7.py για τα πειράματα της πτυχιακής.
====================================================================================
Περιέχει ΜΟΝΟ ό,τι χρειάζεται το time-series πείραμα:
  - Τις 3 τελικές KANB παραλλαγές (17, 18, 21) + υποδομή init/constraints
  - Baselines: relu, gelu, leakyrelu (+ tanh/sigmoid ως one-liners, βλ. σημείωση)
  - TransformerBlockSharedAct (το FFN block με injectable activation)
  - final_params_json (dump των μαθημένων YP -> Κεφ. 4.4 / RQ3) και cleanup()

Όλος ο κώδικας προέρχεται αυτούσιος από το kanbv7.py, εκτός από:
  - INIT_PARAMS: κομμένο στα kanb17/18/21
  - get_activation_layer: κομμένο στις τελικές επιλογές + προσθήκη tanh/sigmoid
    (δύο γραμμές στο ίδιο pattern, επειδή τα αναφέρουν τα ερευνητικά ερωτήματα)

ΧΡΗΣΗ — shared vs per-block instance (αποφάσισε και τεκμηρίωσέ το στο Κεφ. 3.3):
  shared (όπως στο kanbv7):   act = get_activation_layer("kanb18")
                              ... ίδιο act σε όλα τα blocks -> 1 καμπύλη/δίκτυο
  per-block:                  κάλεσε get_activation_layer ΜΕΣΑ στο loop των blocks
                              -> κάθε layer μαθαίνει δική του καμπύλη (4.4 per-layer plots)
"""

import gc
import json
from typing import Optional

import tensorflow as tf
from tensorflow.keras import layers

# ---------------------------------------------------------
# Init values & constraints (από kanbv7)
# ---------------------------------------------------------

PARAM_CLIP_MIN = -20.0
PARAM_CLIP_MAX = 20.0

INIT_PARAMS = {
    "kanb17": {'yp1': -0.5, 'a': 3.0},
    "kanb18": {'yp1': -0.1, 'yp2': -0.2},
    "kanb21": {'yp1': -0.5, 'a': 3.0, 'b': 1.0},
}


def _const_init(act_key: str, param_name: str, fallback_initializer):
    """Use Constant(init) if available for this activation/param, else fallback."""
    v = INIT_PARAMS.get(act_key, {}).get(param_name)
    if v is None:
        return fallback_initializer
    return tf.constant_initializer(float(v))


class ClipRange(tf.keras.constraints.Constraint):
    def __call__(self, w):
        return tf.clip_by_value(w, PARAM_CLIP_MIN, PARAM_CLIP_MAX)



def _scalar(init="zeros"):
    return dict(shape=(), initializer=init, trainable=True, constraint=ClipRange())



def _kanb_cubic(t, yp1, yp2):
    return 3.0 * (1.0 - t) ** 2 * t * yp1 + 3.0 * (1.0 - t) * t ** 2 * yp2 + t ** 3

class ParametricGELUActivation(tf.keras.layers.Layer):
    """Trainable GELU initialized exactly at standard GELU."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.a = self.add_weight(name="a", **_scalar(tf.constant_initializer(1.0)))
        self.b = self.add_weight(name="b", **_scalar(tf.constant_initializer(1.0)))
    def call(self, inputs):
        return 0.5 * inputs * (self.a + self.b * tf.math.erf(inputs / tf.sqrt(2.0)))


# ---------------------------------------------------------
# Οι 3 τελικές KANB παραλλαγές
# ---------------------------------------------------------

class KANB17Activation(tf.keras.layers.Layer):
    """KANB17: scaled quadratic (a * quad)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.yp1 = self.add_weight(name="yp1", **_scalar(_const_init("kanb17", "yp1", tf.random_uniform_initializer(-1.0, 1.0))))
        self.a = self.add_weight(name="a", **_scalar(_const_init("kanb17", "a", "zeros")))

    def call(self, inputs):
        t = tf.math.sigmoid(inputs)
        quad = 2.0 * t * (1.0 - t) * self.yp1 + t ** 2
        return self.a * quad


class KANB18Activation(tf.keras.layers.Layer):
    """KANB18: KANB1 + ReLU(inputs)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.yp1 = self.add_weight(name="yp1", **_scalar(_const_init("kanb18", "yp1", tf.random_uniform_initializer(-1.0, 1.0))))
        self.yp2 = self.add_weight(name="yp2", **_scalar(_const_init("kanb18", "yp2", tf.random_uniform_initializer(-1.0, 1.0))))

    def call(self, inputs):
        t = tf.math.sigmoid(inputs)
        return _kanb_cubic(t, self.yp1, self.yp2) + tf.nn.relu(inputs)


class KANB21Activation(tf.keras.layers.Layer):
    """KANB21: max(a*quad, b*inputs)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.yp1 = self.add_weight(name="yp1", **_scalar(_const_init("kanb21", "yp1", tf.random_uniform_initializer(-1.0, 1.0))))
        self.a = self.add_weight(name="a", **_scalar(_const_init("kanb21", "a", "ones")))
        self.b = self.add_weight(name="b", **_scalar(_const_init("kanb21", "b", "ones")))

    def call(self, inputs):
        t = tf.math.sigmoid(inputs)
        quad = 2.0 * t * (1.0 - t) * self.yp1 + t ** 2
        return tf.maximum(self.a * quad, self.b * inputs)


# ---------------------------------------------------------
# Factory (κομμένο + tanh/sigmoid)
# ---------------------------------------------------------

def get_activation_layer(name: str) -> tf.keras.layers.Layer:
    n = name.strip().lower()
    if n == "relu":
        return layers.Activation("relu")
    if n in ("leakyrelu", "leaky_relu", "lrelu"):
        return layers.LeakyReLU(alpha=0.01)
    if n == "gelu":
        return layers.Activation(tf.nn.gelu)
    if n == "tanh":
        return layers.Activation("tanh")
    if n == "sigmoid":
        return layers.Activation("sigmoid")

    if n == "kanb17":
        return KANB17Activation()
    if n == "kanb18":
        return KANB18Activation()
    if n == "kanb21":
        return KANB21Activation()
    if n in ("parametricgelu", "parametric_gelu", "pgelu"):
        return ParametricGELUActivation()

    raise ValueError(f"Unknown activation: {name}")


# ---------------------------------------------------------
# Transformer block με injectable activation
# ---------------------------------------------------------

class TransformerBlockSharedAct(layers.Layer):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        act_layer: tf.keras.layers.Layer,
        rate: float,
        causal: bool,
    ):
        super().__init__()
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.ffn_dense1 = layers.Dense(ff_dim, activation=None)
        self.ffn_act = act_layer
        self.ffn_dense2 = layers.Dense(embed_dim, activation=None)
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)
        self.causal = causal

    def call(self, inputs, training: bool = False):
        attn_output = self.att(inputs, inputs, use_causal_mask=self.causal)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)

        ffn = self.ffn_dense1(out1)
        ffn = self.ffn_act(ffn)
        ffn = self.ffn_dense2(ffn)
        ffn = self.dropout2(ffn, training=training)
        return self.layernorm2(out1 + ffn)


# ---------------------------------------------------------
# Utilities 
# ---------------------------------------------------------

def cleanup():
    gc.collect()
    tf.keras.backend.clear_session()


def final_params_json(act_layer: Optional[tf.keras.layers.Layer]) -> str:
    if act_layer is None:
        return json.dumps({})
    out = {}
    for v in act_layer.trainable_variables:
        key = v.name.split("/")[-1].split(":")[0]
        val = v.numpy()
        out[key] = float(val) if val.shape == () else val.tolist()
    return json.dumps(out)
