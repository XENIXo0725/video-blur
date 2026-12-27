/* Поиск лиц прямо на устройстве, без сети. Модель: BlazeFace short range (Google MediaPipe, Apache License 2.0, https://github.com/google-ai-edge/mediapipe), веса переупакованы. Собрано из faces-src. */
window.Faces = (() => {
  const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
  let ready = null;
  const half = h => { const e = h >> 10 & 31, f = h & 1023, s = h >> 15 ? -1 : 1; return s * (e ? 2 ** (e - 15) * (1 + f / 1024) : 2 ** -14 * f / 1024); };
  const load = () => ready = ready || WebAssembly.instantiate(bytes('@WASM@'), {}).then(({instance: {exports: n}}) => {
    const packed = new Uint16Array(bytes('@WEIGHTS@').buffer), W = new Float32Array(n.memory.buffer, n.weights(), packed.length);
    for (let i = 0; i < packed.length; i++) W[i] = half(packed[i]);
    const image = new Uint8Array(n.memory.buffer, n.image(), 128 * 128 * 4), S = new Float32Array(n.memory.buffer, n.scores(), 896), B = new Float32Array(n.memory.buffer, n.boxes(), 896 * 16);
    // один квадрат 128×128, уже лежащий в image
    const look = min => {
      if (n.run() !== @COUNT@) throw new Error('faces: weights');
      const edge = Math.log(min / (1 - min)), found = [];
      for (let i = 0; i < 896; i++) {
        if (S[i] < edge) continue;
        const near = i < 512, c = near ? i >> 1 : Math.floor((i - 512) / 6), m = near ? 16 : 8, b = i * 16;
        found.push({x: (c % m + .5) / m + B[b] / 128, y: (Math.floor(c / m) + .5) / m + B[b + 1] / 128, w: B[b + 2] / 128, h: B[b + 3] / 128, score: 1 / (1 + Math.exp(-S[i]))});
      }
      return found;
    };
    // px — кадр RGBA w×h с короткой стороной 256. Возвращает [{x, y, w, h, score}]: доли кадра, x и y — середина лица
    return (px, w, h) => {
      const near = [], far = [], line = w * 4;
      const scan = (size, step, min, out) => {
        const k = size / 128;
        for (const oy of spread(h, size, step)) for (const ox of spread(w, size, step)) {
          for (let y = 0, q = 0; y < 128; y++) for (let x = 0, p = ((oy + y * k) * w + ox) * 4; x < 128; x++, p += 4 * k, q += 4) for (let c = 0; c < 3; c++)
            image[q + c] = k === 1 ? px[p + c] : px[p + c] + px[p + c + 4] + px[p + c + line] + px[p + c + line + 4] + 2 >> 2;
          for (const f of look(min)) out.push({x: (ox + f.x * size) / w, y: (oy + f.y * size) / h, w: f.w * size / w, h: f.h * size / h, score: f.score});
        }
      };
      scan(256, 170, .35, near);
      // уверенного лица нет: ищем мелкие, вдвое ближе
      if (!near.some(f => f.score > .6)) scan(128, 86, .5, far);
      return merge([...near, ...far]);
    };
  });
  // где поставить квадраты size вдоль стороны len, чтобы они перекрывались
  const spread = (len, size, step) => { const n = len > size ? Math.ceil((len - size) / step) + 1 : 1; return Array.from({length: n}, (_, i) => n > 1 ? Math.round((len - size) * i / (n - 1)) : 0); };
  // Сливает рамки одного и того же лица
  const merge = list => {
    const over = (a, b) => {
      const w = Math.min(a.x + a.w / 2, b.x + b.w / 2) - Math.max(a.x - a.w / 2, b.x - b.w / 2), h = Math.min(a.y + a.h / 2, b.y + b.h / 2) - Math.max(a.y - a.h / 2, b.y - b.h / 2);
      return w > 0 && h > 0 ? w * h / Math.min(a.w * a.h, b.w * b.h) : 0;
    };
    const rest = [...list].sort((a, b) => b.score - a.score), out = [];
    while (rest.length) {
      const top = rest[0], same = rest.filter(f => f === top || over(f, top) > .4), sum = same.reduce((s, f) => s + f.score, 0), mean = k => same.reduce((s, f) => s + f[k] * f.score, 0) / sum;
      out.push({x: mean('x'), y: mean('y'), w: mean('w'), h: mean('h'), score: top.score});
      for (const f of same) rest.splice(rest.indexOf(f), 1);
    }
    return out;
  };
  return {load};
})();
