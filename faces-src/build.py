# Собирает ../faces.js: движок net.c в WebAssembly и веса модели BlazeFace.
# Нужны clang, wasm-ld и пакеты tflite, numpy. Модель:
# https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite
import base64, pathlib, subprocess, sys
import numpy as np, tflite

here = pathlib.Path(__file__).parent
model = tflite.Model.GetRootAs(open(sys.argv[1], 'rb').read(), 0)
g = model.Subgraphs(0)
up4 = lambda n: (n + 3) & ~3

def weights(i):  # веса сжаты в float16 и распаковываются отдельным шагом DEQUANTIZE
    for k in range(g.OperatorsLength()):
        o = g.Operators(k)
        if o.Outputs(0) == i: i = o.Inputs(0); break
    t = g.Tensors(int(i))
    return np.frombuffer(model.Buffers(t.Buffer()).DataAsNumpy().tobytes(), np.float16).reshape(t.ShapeAsNumpy())

def pad(a, n): return np.concatenate([a, np.zeros((*a.shape[:-1], n - a.shape[-1]), a.dtype)], -1)

def conv(k, b):  # (выходы, h, w, входы) -> сдвиги, затем блоки по 8 (последний может быть 4) выходов
    n = up4(len(b)); k = pad(k.reshape(len(b), -1).T, n)
    return [pad(b, n)] + [k[:, i:min(i + 8, n)].ravel() for i in range(0, n, 8)]

parts, heads = [], []
for k in range(g.OperatorsLength()):
    o = g.Operators(k)
    c = model.OperatorCodes(o.OpcodeIndex()); code = max(c.BuiltinCode(), c.DeprecatedBuiltinCode())
    if code not in (tflite.BuiltinOperator.CONV_2D, tflite.BuiltinOperator.DEPTHWISE_CONV_2D): continue
    f, b = weights(o.Inputs(1)), weights(o.Inputs(2))
    if code == tflite.BuiltinOperator.DEPTHWISE_CONV_2D: n = up4(len(b)); parts.append([pad(b, n), pad(f[0], n).ravel()])
    elif len(b) in (2, 32, 6, 96) and k >= 148: heads.append(conv(f, b))  # в модели: счёт16, счёт8, рамки16, рамки8
    else: parts.append(conv(f, b))
# порядок чтения в net.c: 11 блоков, выходы 16×16, 5 блоков, выходы 8×8
order = parts[:1 + 22] + [heads[0], heads[2]] + parts[23:] + [heads[1], heads[3]]
data = np.concatenate([x for p in order for x in p])

wasm = here / 'net.wasm'
subprocess.run(['clang', '--target=wasm32', '-O3', '-ffast-math', '-msimd128', '-ffreestanding', '-nostdlib', '-Wl,--no-entry', '-Wl,-z,stack-size=16384', '-Wl,--strip-all', '-o', wasm, here / 'net.c'], check=True)
js = (here / 'faces.js').read_text()
js = js.replace('@WASM@', base64.b64encode(wasm.read_bytes()).decode()).replace('@WEIGHTS@', base64.b64encode(data.tobytes()).decode()).replace('@COUNT@', str(len(data)))
(here.parent / 'faces.js').write_text(js)
print('весов', len(data), 'wasm', wasm.stat().st_size, 'faces.js', len(js))
wasm.unlink()
