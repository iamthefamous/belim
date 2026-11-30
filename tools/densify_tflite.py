"""Replace DENSIFY ops in a .tflite model with dense constant tensors so tf2onnx can convert it.

Usage: python densify_tflite.py in.tflite out.tflite
"""
import sys

import flatbuffers
import numpy as np
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema


def main(src, dst):
    raw = open(src, "rb").read()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(raw, 0))

    # Run once and keep every intermediate tensor, so DENSIFY outputs can be read back.
    NODELEG = tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    it = tf.lite.Interpreter(model_path=src, experimental_preserve_all_tensors=True,
                            experimental_op_resolver_type=NODELEG)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    it.set_tensor(inp["index"], np.zeros(inp["shape"], dtype=inp["dtype"]))
    it.invoke()

    densify_code = None
    for idx, oc in enumerate(model.operatorCodes):
        code = max(oc.builtinCode, oc.deprecatedBuiltinCode)
        if code == schema.BuiltinOperator.DENSIFY:
            densify_code = idx
    assert densify_code is not None, "no DENSIFY op found"

    sg = model.subgraphs[0]
    kept, replaced = [], 0
    for op in sg.operators:
        if op.opcodeIndex != densify_code:
            kept.append(op)
            continue
        out_t = op.outputs[0]
        dense = it.get_tensor(out_t)
        buf = schema.BufferT()
        buf.data = np.frombuffer(dense.tobytes(), dtype=np.uint8).tolist()
        model.buffers.append(buf)
        sg.tensors[out_t].buffer = len(model.buffers) - 1
        sg.tensors[out_t].sparsity = None
        replaced += 1
    sg.operators = kept

    # Drop tensors nothing uses any more (the old sparse weights) and renumber the rest.
    used = set(sg.inputs) | set(sg.outputs)
    for op in sg.operators:
        used |= {t for t in op.inputs if t >= 0} | set(op.outputs)
    order = sorted(used)
    remap = {old: new for new, old in enumerate(order)}
    sg.tensors = [sg.tensors[i] for i in order]
    sg.inputs = [remap[i] for i in sg.inputs]
    sg.outputs = [remap[i] for i in sg.outputs]
    for op in sg.operators:
        op.inputs = [remap[t] if t >= 0 else t for t in op.inputs]
        op.outputs = [remap[t] for t in op.outputs]

    b = flatbuffers.Builder(1024 * 1024)
    b.Finish(model.Pack(b), file_identifier=b"TFL3")
    open(dst, "wb").write(b.Output())
    print(f"replaced {replaced} DENSIFY ops -> {dst}")

    # Check the rewritten model gives the same outputs on a real input.
    x = np.random.default_rng(0).uniform(-1, 1, inp["shape"]).astype(np.float32)
    outs = []
    for path in (src, dst):
        m = tf.lite.Interpreter(model_path=path, experimental_op_resolver_type=NODELEG)
        m.allocate_tensors()
        m.set_tensor(m.get_input_details()[0]["index"], x)
        m.invoke()
        outs.append([m.get_tensor(d["index"]) for d in m.get_output_details()])
    for a, c in zip(*outs):
        print("max abs diff", float(np.abs(a - c).max()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
