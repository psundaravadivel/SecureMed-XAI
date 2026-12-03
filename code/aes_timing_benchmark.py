import sys, time, hashlib, statistics, platform, os
from pathlib import Path
import pandas as pd
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
import Crypto
sys.stdout.reconfigure(encoding="utf-8")
sm = pd.read_csv(sys.argv[1]); row = sm[sm.split == "test"].iloc[0]
name = Path(row.source_path).name
path = next(Path(sys.argv[2]).rglob(name))
data = path.read_bytes(); print("image", name, len(data), "bytes")
key = get_random_bytes(32)
def enc():
    n = get_random_bytes(12); c = AES.new(key, AES.MODE_GCM, nonce=n); ct, tag = c.encrypt_and_digest(data); return n, ct, tag
def dec(n, ct, tag):
    return AES.new(key, AES.MODE_GCM, nonce=n).decrypt_and_verify(ct, tag)
# first (cold) call, as in the notebook
t0 = time.perf_counter(); n, ct, tag = enc(); cold_enc = (time.perf_counter() - t0) * 1e3
t0 = time.perf_counter(); dec(n, ct, tag); cold_dec = (time.perf_counter() - t0) * 1e3
def bench(f, reps=5000, warm=200):
    for _ in range(warm): f()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); f(); ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort(); q = lambda p: ts[int(p * (len(ts) - 1))]
    return q(0.5), q(0.25), q(0.75)
e = bench(enc); d = bench(lambda: dec(n, ct, tag)); h = bench(lambda: hashlib.sha256(ct).hexdigest())
print(f"cold first call: encrypt {cold_enc:.3f} ms, decrypt {cold_dec:.3f} ms")
for nm, (m, a, b) in [("encrypt", e), ("decrypt", d), ("sha256", h)]:
    print(f"steady-state {nm}: median {m:.4f} ms (IQR {a:.4f}-{b:.4f}), 5000 reps after 200 warm-ups")
print("pycryptodome", Crypto.__version__, "| python", platform.python_version(), "|", platform.processor())
