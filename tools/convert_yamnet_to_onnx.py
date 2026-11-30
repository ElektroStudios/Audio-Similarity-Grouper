"""
Converts the official YAMNet TensorFlow model to ONNX and VERIFIES that both produce the same fingerprints.

Used by build.py (runs in its own process so TensorFlow's memory is released afterwards).

    python tools/convert_yamnet_to_onnx.py --output assets/yamnet.onnx
    python tools/convert_yamnet_to_onnx.py --saved-model-dir <local SavedModel> --output assets/yamnet.onnx

The model is downloaded through KaggleHub (or taken from its local cache). The conversion is accepted only if
the mean 1,024-dimension embeddings of several test signals (silence, noise, tones and 180-second music-like
signals) match TensorFlow's: the largest difference, relative to the largest value of the embedding, must be below
--max-rel-diff and the cosine similarity above --min-cosine. (A relative limit is used because a pure tone drives
some dimensions to large values, where float32 rounding alone produces absolute differences around 1e-3.)
A JSON file with the verification results is written next to the model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

DEFAULT_MODEL_ID = "google/yamnet/tensorFlow2/yamnet"
SR = 16000


def test_signals():
    import numpy as np
    rng = np.random.default_rng(1234)

    def music_like(seconds, seed):
        r = np.random.default_rng(seed)
        t = np.arange(int(seconds * SR)) / SR
        sig = np.zeros_like(t)
        for _ in range(6):
            sig += r.uniform(0.05, 0.3) * np.sin(2 * np.pi * r.uniform(80, 900) * t) * \
                (1 + 0.5 * np.sin(2 * np.pi * r.uniform(0.2, 3) * t))
        beat = (np.sin(2 * np.pi * r.uniform(1.5, 3.0) * t) > 0.95) * r.normal(0, 0.4, t.size)
        return (sig + beat + r.normal(0, 0.01, t.size)).astype(np.float32)

    yield "silence (3 s)", np.zeros(3 * SR, np.float32)
    yield "very short (0.3 s)", music_like(0.3, 1)
    yield "white noise (30 s)", rng.uniform(-0.5, 0.5, 30 * SR).astype(np.float32)
    yield "sine 440 Hz (5 s)", np.sin(2 * np.pi * 440 * np.arange(5 * SR) / SR).astype(np.float32)
    for i in range(3):
        yield f"music-like (180 s) #{i + 1}", music_like(180, 10 + i)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--saved-model-dir", default="", help="Use a local SavedModel instead of KaggleHub.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--max-rel-diff", type=float, default=1e-3)
    parser.add_argument("--min-cosine", type=float, default=0.99999)
    args = parser.parse_args()

    import numpy as np
    import onnxruntime as ort
    import tensorflow as tf
    import tf2onnx

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output.with_suffix(".onnx.partial")
    model_dir = args.saved_model_dir
    if not model_dir:
        import kagglehub
        print(f"[ONNX] Getting '{args.model_id}' through KaggleHub (local cache if available)...", flush=True)
        model_dir = kagglehub.model_download(args.model_id)
    print(f"[ONNX] Loading the TensorFlow SavedModel:\n    {model_dir}", flush=True)
    model = tf.saved_model.load(model_dir)

    @tf.function(input_signature=[tf.TensorSpec(shape=[None], dtype=tf.float32, name="waveform")])
    def yamnet_fn(waveform):
        out = model(waveform)
        if isinstance(out, dict):
            return out["predictions"], out["embeddings"], out["log_mel_spectrogram"]
        return out[0], out[1], out[2]

    print(f"[ONNX] Converting with tf2onnx {tf2onnx.__version__} (opset {args.opset})...", flush=True)
    t0 = time.perf_counter()
    # The official model keeps its weights as variables captured by nested functions. They are frozen into
    # constants first; otherwise tf2onnx leaves them as extra, empty graph inputs.
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
    frozen = convert_variables_to_constants_v2(yamnet_fn.get_concrete_function(), lower_control_flow=False,
                                               aggressive_inlining=True)
    tf2onnx.convert.from_graph_def(frozen.graph.as_graph_def(), opset=args.opset, output_path=str(tmp_output),
                                   input_names=[t.name for t in frozen.inputs],
                                   output_names=[t.name for t in frozen.outputs])
    print(f"[ONNX] Converted in {time.perf_counter() - t0:,.1f} seconds.", flush=True)

    session = ort.InferenceSession(str(tmp_output), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    if len(inputs) != 1:
        del session
        tmp_output.unlink(missing_ok=True)
        print(f"[ONNX] CONVERSION FAILED: the model has {len(inputs):,} inputs instead of 1 (the waveform).",
              flush=True)
        return 2
    in_name = inputs[0].name
    emb_name = next(o.name for o in session.get_outputs() if o.shape and o.shape[-1] == 1024)
    worst_diff, worst_rel, worst_cos = 0.0, 0.0, 1.0
    print("[ONNX] Verifying ONNX Runtime against TensorFlow (mean 1,024-D embeddings):", flush=True)
    for label, wav in test_signals():
        ref = np.mean(yamnet_fn(wav)[1].numpy(), axis=0)
        got = np.mean(session.run([emb_name], {in_name: wav})[0], axis=0)
        diff = float(np.max(np.abs(ref - got)))
        rel = diff / (float(np.max(np.abs(ref))) + 1e-12)
        cos = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
        worst_diff, worst_rel, worst_cos = max(worst_diff, diff), max(worst_rel, rel), min(worst_cos, cos)
        print(f"    {label:24s} max difference = {diff:.2e} (relative {rel:.2e})   cosine = {cos:.9f}", flush=True)
    ok = worst_rel <= args.max_rel_diff and worst_cos >= args.min_cosine
    del session
    if not ok:
        tmp_output.unlink(missing_ok=True)
        print(f"[ONNX] VERIFICATION FAILED (relative difference {worst_rel:.2e}, cosine {worst_cos:.9f}).",
              flush=True)
        return 2
    os.replace(tmp_output, output)
    metadata = {
        "source_model_id": args.model_id, "opset": args.opset, "tensorflow_version": tf.__version__,
        "tf2onnx_version": tf2onnx.__version__, "onnxruntime_version": ort.__version__,
        "max_abs_diff": float(f"{worst_diff:.3e}"), "max_rel_diff": float(f"{worst_rel:.3e}"),
        "min_cosine": round(min(worst_cos, 1.0), 9),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    output.with_name("yamnet.onnx.json").write_text(json.dumps(metadata, indent=4), encoding="utf-8")
    print(f"[ONNX] Verified and saved ({output.stat().st_size / 1024 / 1024:,.1f} MB):\n    {output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
