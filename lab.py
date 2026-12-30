"""A tiny next-byte model for measuring the costs of compression on a CPU."""

import argparse
from pathlib import Path

import numpy as np

CONTEXT = 6
WIDTH = 24


def batches(text):
    raw = np.frombuffer(text, dtype=np.uint8)
    if len(raw) <= CONTEXT:
        raise ValueError("need more than six bytes per split")
    windows = np.lib.stride_tricks.sliding_window_view(raw, CONTEXT + 1)
    return windows[:, :-1], windows[:, -1]


def initialize(rng):
    def weights(*shape):
        return rng.normal(0, 0.09, shape).astype(np.float32)

    return {
        "embed": weights(256, 8),
        "hidden": weights(CONTEXT * 8, WIDTH),
        "head": weights(WIDTH, 256),
    }


def gradient(model, x, y):
    features = model["embed"][x].reshape(len(x), -1)
    hidden = np.tanh(features @ model["hidden"])
    logits = hidden @ model["head"]
    logits -= logits.max(axis=1, keepdims=True)
    normalizer = np.exp(logits).sum(axis=1)
    target = np.arange(len(y)), y
    loss = (np.log(normalizer) - logits[target]).mean()
    delta = np.exp(logits) / normalizer[:, None]
    delta[target] -= 1
    delta /= len(y)
    inner = (delta @ model["head"].T) * (1 - hidden**2)
    emb = np.zeros_like(model["embed"])
    np.add.at(emb, x, (inner @ model["hidden"].T).reshape(*x.shape, -1))
    return float(loss), {
        "embed": emb,
        "hidden": features.T @ inner,
        "head": hidden.T @ delta,
    }


def train(model, data, rng, steps, rate, head_only=False):
    x, y = batches(data)
    for _ in range(steps):
        idx = rng.integers(len(x), size=48)
        _, grads = gradient(model, x[idx], y[idx])
        for key in ["head"] if head_only else model.keys():
            model[key] -= rate * grads[key]


def prune(model, fraction):
    """Drop the smallest floor(fraction * n) magnitudes per tensor."""
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0,1]")
    out = {}
    for key, arr in model.items():
        copy = arr.copy()
        chosen = np.argsort(np.abs(copy), axis=None, kind="stable")[
            : int(arr.size * fraction)
        ]
        copy.flat[chosen] = 0
        out[key] = copy
    return out


def pack(model):
    """Symmetric signed quantization with one scale per output column."""
    result = {}
    for key, w in model.items():
        peak = np.max(np.abs(w), axis=0)
        scale = np.where(peak > 0, peak / 127, 1).astype(np.float32)
        result[key] = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
        result[key + "_scale"] = scale
    return result


def unpack(state):
    return {
        key: state[key].astype(np.float32) * state[key + "_scale"]
        for key in ("embed", "hidden", "head")
    }


def evaluate(model, data):
    x, y = batches(data)
    total = 0
    for i in range(0, len(x), 256):
        loss, _ = gradient(model, x[i : i + 256], y[i : i + 256])
        total += loss * len(y[i : i + 256])
    return total / len(y) / np.log(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus", type=Path, default=Path(__file__).with_name("corpus.txt")
    )
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--save", type=Path, help="write a new packed NumPy archive")
    args = parser.parse_args()
    data = args.corpus.read_bytes().replace(b"\r\n", b"\n")
    cut, end = int(len(data) * 0.65), int(len(data) * 0.85)
    base, adaptation, test = data[:cut], data[cut:end], data[end:]
    if min(map(len, (base, adaptation, test))) <= CONTEXT:
        parser.error("each sequential split needs at least 7 bytes")
    rng = np.random.default_rng(args.seed)
    net = initialize(rng)
    print("variant             bits/byte   bytes   zeros")

    def report(label, state, weights=None):
        weights = weights or state
        size = sum(a.nbytes for a in state.values())
        zero = sum((a == 0).sum() for a in weights.values()) / sum(
            a.size for a in weights.values()
        )
        print(f"{label:<20} {evaluate(weights, test):8.3f} {size:7d} {zero:7.1%}")

    report("untrained", net)
    train(net, base, rng, 500, 0.25)
    report("pretrained", net)
    train(net, adaptation, rng, 120, 0.08, head_only=True)
    report("head-tuned", net)
    sparse = prune(net, 0.40)
    report("40% pruned", sparse)
    for label, weights in [("int8", net), ("pruned + int8", sparse)]:
        packed = pack(weights)
        report(label, packed, unpack(packed))
    if args.save:
        with args.save.open("xb") as target:
            np.savez(target, **packed)


if __name__ == "__main__":
    main()
