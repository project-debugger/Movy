#!/usr/bin/env python3
"""Pack the trained animal network (dognet.bin + dognet.json from train_mann.py) into one GGUF file.

GGUF is the single-file tensor container of ggml / llama.cpp. Here it simply holds this network's float16 (or int8 codes
plus float16 scales, from train_mann.py --quant int8) weights and its metadata; it is not a language model and llama.cpp cannot run it. runtime/web/gguf.js reads it.

    python3 training/to_gguf.py DIR_WITH_DOGNET models/aianimal.gguf
"""
import json
import struct
import sys
from pathlib import Path

ALIGN = 32
T_UINT32, T_STRING, T_UINT64 = 4, 8, 10
GGML_F16, GGML_I8 = 1, 24
NBYTES = {'f16': 2, 'i8': 1}
GTYPE = {'f16': GGML_F16, 'i8': GGML_I8}


def s(b: str) -> bytes:
    e = b.encode()
    return struct.pack('<Q', len(e)) + e


def kv(key: str, typ: int, val) -> bytes:
    out = s(key) + struct.pack('<I', typ)
    if typ == T_STRING: return out + s(val)
    if typ == T_UINT32: return out + struct.pack('<I', val)
    if typ == T_UINT64: return out + struct.pack('<Q', val)
    raise ValueError(typ)


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2]); stem = sys.argv[3] if len(sys.argv) > 3 else 'dognet'
    meta = json.loads((src / f'{stem}.json').read_text()); blob = (src / f'{stem}.bin').read_bytes()
    tensors = meta.pop('tensors')
    arch = meta.get('arch', 'mann-quadruped'); name = meta.get('name', 'Movy aianimal (quadruped motion network)')
    kvs = [kv('general.architecture', T_STRING, arch), kv('general.name', T_STRING, name),
           kv('general.license', T_STRING, meta.get('license', '')), kv('general.alignment', T_UINT32, ALIGN),
           kv(f'{arch}.expert_count', T_UINT32, meta['experts']), kv(f'{arch}.hidden_size', T_UINT32, meta['hidden']),
           kv(f'{arch}.meta_json', T_STRING, json.dumps(meta, separators=(',', ':')))]
    infos, datas, off = [], [], 0
    for t in tensors:
        n = 1
        for d in t['shape']: n *= d
        dt = t.get('dtype', 'f16')
        raw = blob[t['offset']:t['offset'] + NBYTES[dt] * n]
        pad = -off % ALIGN; datas.append(b'\0' * pad); off += pad
        dims = list(reversed(t['shape']))  # ggml order: innermost dimension first
        infos.append(s(t['name']) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<IQ', GTYPE[dt], off))
        datas.append(raw); off += len(raw)
    head = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(kvs)) + b''.join(kvs) + b''.join(infos)
    head += b'\0' * (-len(head) % ALIGN)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(head + b''.join(datas))
    print(f'{dst}: {len(tensors)} tensors, {(len(head) + off) / 1e6:.2f} MB')


if __name__ == '__main__':
    main()
