import numpy as np, time
from scipy.interpolate import CubicSpline
from numpy import sqrt, maximum as mx, minimum as mn, clip, abs

t0 = time.time()


def info(*msg):
    print(round(time.time() - t0, 2), *msg, flush=True)


# x to the right, y to the back. All coordinates in mm
def smooth(a, b, k):
    if k <= 0:
        return mn(a, b)
    return mn(a, b) - mx(k - abs(a - b), 0) ** 2 * (0.25 / k)


def joinmax(a, b, k):
    return -smooth(-a, -b, k)


def ell(x, y, z, a, b, c, u, v, w):
    return (sqrt(((x - a) / u) ** 2 + ((y - b) / v) ** 2 + ((z - c) / w) ** 2) - 1) * min(u, v, w)


class Figure:
    def __init__(self, n, step=0.185):
        self.n = n
        self.laugh = n == 2
        self.step = step
        self.org = np.array([-33.027, -31.049, -2.112])
        self.grid = [np.arange(a, b, step, dtype="f") for a, b in zip(self.org, [33, 25, 94])]
        self.colors = False
        self.field = np.full([len(g) for g in self.grid], 9, dtype="f")

    def section(self, z):
        a, b, y = np.moveaxis(self.prof(clip(z, self.lo, self.hi)).astype("f"), -1, 0)
        return mx(0.001, a), mx(0.001, b), y

    def skin(self, x, z):
        a, b, y = self.section(z)
        return y - sqrt(mx(0.001, b * (1 - x * x / a)))

    def region(self, lo, hi, pad):
        lo = np.array(lo) - pad
        hi = np.array(hi) + pad
        if self.colors:
            X, Y, Z = self.pts
            ix = np.nonzero(
                (X >= lo[0]) & (X <= hi[0]) & (Y >= lo[1]) & (Y <= hi[1]) & (Z >= lo[2]) & (Z <= hi[2])
            )[0]
            return ix, X[ix], Y[ix], Z[ix]
        sl = tuple(slice(g.searchsorted(l), g.searchsorted(h, "right")) for g, l, h in zip(self.grid, lo, hi))
        return (
            sl,
            self.grid[0][sl[0]][:, None, None],
            self.grid[1][sl[1]][None, :, None],
            self.grid[2][sl[2]][None, None, :],
        )

    def put(self, ix, d, k=0, col=0, cut=False):
        a = self.field[ix]
        if self.colors and col is not None:
            f = (-d > a) if cut else (d < a)
            self.paint[ix[f]] = col if np.isscalar(col) else col[f]
        self.field[ix] = joinmax(a, -d, k) if cut else smooth(a, d, k)

    def oval(self, xyz, r, k=0.25, col=0):
        ix, x, y, z = self.region(np.subtract(xyz, r), np.add(xyz, r), k + 1.2)
        self.put(ix, ell(x, y, z, *xyz, *r), k, col)

    def tube(self, pts, k=0.25, col=0, squash=(1, 1, 1), cut=False):
        # Smooth variable-radius swept curve in scaled 3-space
        pts = np.array(pts, dtype="f")
        ss = np.array(squash, dtype="f")
        if len(pts) > 2:
            u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts[:, :3], axis=0), axis=1))]
            pts = CubicSpline(u, pts, bc_type="natural")(np.linspace(0, u[-1], 3 * len(pts) + 2)).astype("f")
        low = (pts[:, :3] - pts[:, 3:] * ss).min(0)
        high = (pts[:, :3] + pts[:, 3:] * ss).max(0)
        ix, x, y, z = self.region(low, high, k + 1.3)
        X = x / ss[0]
        Y = y / ss[1]
        Z = z / ss[2]
        pts[:, :3] /= ss
        d = 100
        for p, q in zip(pts[:-1], pts[1:]):
            a, b, c, r = p
            u, v, w, dr = q - p
            l = u * u + v * v + w * w
            A = X - a
            B = Y - b
            C = Z - c
            along = (A * u + B * v + C * w) / l
            # Closest generator on the tangent cone, including dr/ds
            radial = mx(0, A * A + B * B + C * C - l * along * along)
            t = clip(along + dr * sqrt(radial / (l * mx(0.00001, l - dr * dr))), 0, 1)
            dist = sqrt((A - u * t) ** 2 + (B - v * t) ** 2 + (C - w * t) ** 2) - (r + t * dr)
            d = mn(d, dist)
        self.put(ix, d * min(ss), k, col, cut)

    def sculpt(self):
        self.body()
        for s in (-1, 1):
            self.legs(s)
            if self.laugh:
                self.hug(s)
            elif self.n == 3 and s < 0:
                self.like()
            else:
                self.down(s)
            if not self.laugh:
                self.eye(s)
        if self.laugh:
            self.laughter()
        else:
            self.smile()
