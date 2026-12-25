"""Fixed-PRF short ensembles. All velocities internally in native Nyquist units."""

from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter

OUT = Path("results/short")
LENGTHS = (2, 3, 4, 6, 8, 16, 32)
VN = 0.308  # m/s, 4 kHz and 5 MHz


def save(name, obj):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / (name + ".json")).write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n"
    )


def simulate(count, seed, size=32, frames=32):
    """Beamformed IQ surrogate. Spatially correlated initial speckle and AR innovations."""
    g = np.random.default_rng(seed)
    z, x = np.mgrid[-1 : 1 : complex(size), -1 : 1 : complex(size)]

    def draw(a, b):
        return g.uniform(a, b, (count, 1, 1))

    def speckle():
        a = g.standard_normal((2, count, size, size)).astype("f")
        a = gaussian_filter(a, (0, 0, 0.7, 1.15))
        y = a[0] + 1j * a[1]
        return y / np.sqrt(np.mean(abs(y) ** 2, axis=(1, 2), keepdims=True))

    phi = draw(0, np.pi)
    s = x * np.cos(phi) + z * np.sin(phi)
    r = (
        z * np.cos(phi) - x * np.sin(phi) - draw(-0.32, 0.32) - draw(-0.2, 0.2) * s * s
    ) / draw(0.23, 0.53)
    mask = abs(r) < 1
    v = (
        draw(0.3, 1.65)
        * np.sign(draw(-1, 1))
        * (1 - r * r).clip(0)
        * (1 + draw(-0.35, 0.35) * r)
    )
    db = g.choice([0, 10, 20, 30, 40, 50, 60], count)
    b = speckle() * 10 ** (db[:, None, None] / 20)
    omega = draw(-0.045, 0.045) + draw(-0.03, 0.03) * x + draw(-0.03, 0.03) * z
    spread = draw(0, 0.012)
    b2 = speckle() * 0.25 * 10 ** (db[:, None, None] / 20)
    u = speckle()
    a = draw(0.86, 0.99)
    pulse = draw(-0.16, 0.16)
    noise = draw(0.04, 0.25)
    q = []
    blood = []
    tissue = []
    for j in range(frames):
        blood.append(mask * u)
        tissue.append(b + b2)
        q.append(blood[-1] + tissue[-1] + noise * speckle())
        b *= np.exp(1j * np.pi * omega)
        b2 *= np.exp(1j * np.pi * (omega + spread))
        u = (
            a * u * np.exp(1j * np.pi * v * (1 + pulse * j / 32))
            + np.sqrt(1 - a * a) * speckle()
        )
    return tuple(np.stack(k, -1).astype("complex64") for k in (q, blood, tissue)) + (
        v.astype("f"),
        mask,
        db,
        pulse,
    )


def lag(q):
    return np.angle((q[..., 1:] * q[..., :-1].conj()).sum(-1)) / np.pi


def svd(q):
    y = q.reshape(len(q), -1, q.shape[-1])
    h = np.linalg.eigh(y.conj().transpose(0, 2, 1) @ y)[1][:, :, -1:]
    return (y - (y @ h) @ h.conj().transpose(0, 2, 1)).reshape(q.shape)


def pencil(q):
    # Rank-two forward linear prediction. Assign the slower pole to tissue.
    h = np.stack([q[..., 1:-1], q[..., :-2]], -1).astype(complex)
    ht = h.conj().swapaxes(-2, -1)
    co = np.linalg.solve(ht @ h + 1e-8 * np.eye(2), ht @ q[..., 2:, None])
    a, b = co[..., 0, 0], co[..., 1, 0]
    d = np.sqrt(a * a + 4 * b)
    f = np.angle(np.stack([a + d, a - d])) / np.pi
    return np.where(abs(f[0]) > abs(f[1]), f[0], f[1])


def target(v, p, n):
    return v * (1 + p * (n - 2) / 64)


def main():
    q, u, b, v, m, db, p = simulate(96, 71601)
    assert np.max(abs(q - u - b)) < 1.5
    rows = {}
    for n in LENGTHS:
        y = q[..., :n]
        r = svd(y)
        truth = target(v, p, n)
        w = abs(truth) > 1
        models = {
            "raw": lag(y),
            "centre": lag(y - y.mean(-1, keepdims=True)),
            "svd": lag(r),
            "blood_only": lag(u[..., :n]),
        }
        if n >= 4:
            models["pencil"] = pencil(y)
        row = {}
        for name, pred in models.items():
            err = (truth - pred) * VN
            row[name] = [
                float(np.sqrt(np.mean(err[k] ** 2)))
                for k in (m, m & ~w, m & w, m & (db[:, None, None] >= 40))
            ]
        row["svd_blood_nrmse"] = float(
            np.linalg.norm((r[..., -1] - u[..., n - 1])[m])
            / np.linalg.norm(u[..., n - 1][m])
        )
        rows[n] = row
        print(n, {k: round(a[0], 3) for k, a in row.items() if isinstance(a, list)})
    save(
        "controls",
        dict(
            seed=71601,
            fields=96,
            columns=["all", "unfolded", "folded", "at_least_40dB"],
            rmse_m_s=rows,
        ),
    )


if __name__ == "__main__":
    main()
