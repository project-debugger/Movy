// GGUF reading for Movy's model files (models/*.gguf): float16 or int8 (+ float16 scale) tensors plus the network's JSON metadata.
// GGUF is the ggml / llama.cpp container; llama.cpp cannot run this network, animalnet.js does.

const SIZE = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

export function parseGGUF(buf) {
  const dv = new DataView(buf), dec = new TextDecoder(); let p = 0;
  const u32 = () => { const v = dv.getUint32(p, true); p += 4; return v; };
  const u64 = () => { const v = Number(dv.getBigUint64(p, true)); p += 8; return v; };
  const str = () => { const n = u64(), v = dec.decode(new Uint8Array(buf, p, n)); p += n; return v; };
  if (dec.decode(new Uint8Array(buf, 0, 4)) !== 'GGUF') throw new Error('not a GGUF file');
  p = 4; const version = u32(); if (version < 2) throw new Error(`GGUF v${version} unsupported`);
  const nT = u64(), nKV = u64(), kv = {};
  const val = (t) => {
    if (t === 8) return str();
    if (t === 4) return u32(); if (t === 10) return u64(); if (t === 2) { const v = dv.getUint16(p, true); p += 2; return v; }
    if (t === 5) { const v = dv.getInt32(p, true); p += 4; return v; } if (t === 6) { const v = dv.getFloat32(p, true); p += 4; return v; }
    if (t === 9) { const et = u32(), n = u64(), a = []; for (let i = 0; i < n; i++) a.push(val(et)); return a; }
    const v = SIZE[t]; if (!v) throw new Error(`GGUF value type ${t}`); p += v; return null;
  };
  for (let i = 0; i < nKV; i++) { const k = str(); kv[k] = val(u32()); }
  const tensors = [];
  for (let i = 0; i < nT; i++) {
    const name = str(), nd = u32(), dims = []; for (let d = 0; d < nd; d++) dims.push(u64());
    const type = u32(), offset = u64();
    tensors.push({ name, dims, type, offset });
  }
  const align = kv['general.alignment'] || 32, data = Math.ceil(p / align) * align;
  for (const t of tensors) t.offset += data;
  return { kv, tensors, buf };
}

// a Movy network (quadruped 'mann-quadruped' or human 'mann-biped'): float16 / int8 tensors (optionally prefixed
// "animal.") + JSON metadata, in DogNet's layout. int8 tensors (ggml type 24) come with a float16 "<name>.scale" tensor.
const DTYPE = { 1: 'f16', 24: 'i8' };
export function readMovyNet(buf) {
  const g = parseGGUF(buf), arch = g.kv['general.architecture'] || 'mann-quadruped', meta = JSON.parse(g.kv[`${arch}.meta_json`]);
  meta.arch = arch;
  meta.tensors = g.tensors.filter((t) => DTYPE[t.type] && (t.name.startsWith('animal.') || !t.name.includes('.') || /^(gate|W|B|[xyg]_)/.test(t.name)))
    .map((t) => ({ name: t.name.replace(/^animal\./, ''), shape: t.dims.slice().reverse(), offset: t.offset, dtype: DTYPE[t.type] }));
  return { meta, buffer: buf };
}
export const readAnimalNet = readMovyNet;
