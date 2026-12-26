from frog import Figure, joinmax, ell, info
import numpy as np, manifold3d as md, trimesh
from numpy import minimum as mn, maximum as mx, clip, sqrt
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from skimage.measure import marching_cubes
from pathlib import Path
from shapely.geometry import MultiPoint, Point

ROOT = Path("build")
# Ids 0..7 match the previously sculpted frogs
colours = "FFD548 FFF0CA 624432 A7C65B 181315 FFFBF1 4E191C E56A72 EB7548 F59EA8 ED7A9D F4B032 CD3929 A8D4E2 D4A45D F8D7BB 55342D F9D985 65BAA0 F9DFB2 B7C1CA 3797A1 D08960 D4E78B FFEE8A 26649E 123767 287758".split()
titles = [
    "奶蛙",
    "小奶蛙",
    "奶蛋",
    "奶鼠",
    "奶粉",
    "奶狗",
    "奶豆",
    "奶屎",
    "豆奶",
    "奶鸡",
    "奶格玛",
    "奶猫",
    "奶鱼",
    "大耳奶兜",
    "奶神",
    "奶天使",
    "奶跳蛙",
    "奶小棠",
]
labels = [
    "",
    "踢腿打招呼",
    "经典微笑",
    "握拳加油",
    "叉腰",
    "仰头笑",
    "两小脚",
    "螺旋卷",
    "捧奶碗",
    "扇尾",
    "托腮沉思",
    "歪头趴坐",
    "甩尾",
    "垂耳",
    "张臂",
    "振翅",
    "白肚皮",
    "海棠花开",
]


def fade(x):
    a = clip(x, 0, 1)
    return a * a * (3 - 2 * a)


class Model(Figure):
    def __init__(self, n, step=0.209):
        self.n = n
        self.step = step
        box = {
            1: (36, 28, 23, 64),
            2: (25, 26, 26, 54),
            3: (48, 24, 30, 75),
            4: (36, 25, 25, 92),
            5: (28, 43, 52, 72),
            6: (26, 26, 26, 57),
            7: (29, 29, 29, 65),
            8: (30, 38, 27, 88),
            9: (34, 27, 47, 83),
            10: (40, 34, 27, 80),
            11: (32, 35, 47, 66),
            12: (37, 26, 24, 88),
            13: (48, 27, 27, 98),
            14: (46, 30, 30, 98),
            15: (58, 28, 34, 102),
            16: (31, 34, 37, 58),
            17: (42, 32, 26, 110),
        }
        w, front, back, h = box[n]
        self.org = np.array([-w - 0.027, -front - 0.049, (-2.112 if n in (2, 16) else -6.112)])
        self.grid = [np.arange(a, b, step, dtype="f") for a, b in zip(self.org, [w, back, h])]
        self.colors = False
        self.field = np.full([len(g) for g in self.grid], 12, dtype="f")
        self.base = 0

    def o(self, p, r, k=0.55, c=None, cut=False, rot=None):
        if c == None:
            c = self.base
        if rot is None:
            ix, x, y, z = self.region(np.subtract(p, r), np.add(p, r), k + 1.0)
            self.put(ix, ell(x, y, z, *p, *r), k, c, cut)
            return
        from scipy.spatial.transform import Rotation

        M = Rotation.from_euler("xyz", rot, degrees=True).as_matrix().astype("f")
        ext = sqrt((M**2) @ (np.array(r) ** 2))
        ix, x, y, z = self.region(p - ext, p + ext, k + 0.75)
        d = 0
        for (a, b, h), rad in zip(M.T, r):
            d = d + ((a * (x - p[0]) + b * (y - p[1]) + h * (z - p[2])) / rad) ** 2
        self.put(ix, (sqrt(d) - 1) * min(r), k, c, cut)

    def t(self, p, k=0.45, c=None, sq=(1, 1, 1), cut=False):
        if c == None:
            c = self.base
        # moving spheres, scaled in local axes; smooth cubic center line
        pts = np.asarray(p, dtype="f")
        if self.colors:
            return self.tube(p, k, c, sq, cut)
        scale = np.asarray(sq, dtype="f")
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts[:, :3], axis=0), axis=1))]
        if len(pts) > 2:
            pts = CubicSpline(u, pts, bc_type="natural")(
                np.linspace(0, u[-1], 3 * (len(pts) - 1) + 1)
            ).astype("f")
        lo = (pts[:, :3] - pts[:, 3:] * scale).min(0)
        hi = (pts[:, :3] + pts[:, 3:] * scale).max(0)
        ix, _, _, _ = self.region(lo, hi, k + 0.8)
        dims = [g[m] for g, m in zip(self.grid, ix)]
        buf = np.full([len(g) for g in dims], 12, dtype="f")
        for p, q in zip(pts[:-1], pts[1:]):
            r = p[3]
            dr = q[3] - r
            v = (q[:3] - p[:3]) / scale
            l = v @ v
            low = mn(p[:3], q[:3]) - max(p[3], q[3]) * scale - k - 0.65
            high = mx(p[:3], q[:3]) + max(p[3], q[3]) * scale + k + 0.65
            sl = tuple(
                slice(g.searchsorted(a), g.searchsorted(b, "right")) for g, a, b in zip(dims, low, high)
            )
            A, B, C = [(g[m] - d) / f for g, m, d, f in zip(dims, sl, p, scale)]
            A = A[:, None, None]
            B = B[None, :, None]
            C = C[None, None, :]
            T = (v[0] * A + v[1] * B + v[2] * C) / l
            H = mx(0, A * A + B * B + C * C - l * T * T)
            t = clip(T + dr * sqrt(H / (l * max(0.00001, l - dr * dr))), 0, 1)
            buf[sl] = mn(buf[sl], sqrt(H + l * (t - T) ** 2) - r - dr * t)
        self.put(ix, buf * min(scale), k, c, cut)

    def profile(self, rows, belly=None, k=0, c=None):
        if c is None:
            c = self.base
        # z, horizontal and sagittal radii, center y, optional lateral offset
        z, a, b, y, x = np.array([list(r) + [0.0] * (5 - len(r)) for r in rows], dtype="f").T
        self.lo = z[0]
        self.hi = z[-1]
        self.prof = CubicSpline(z, np.array([a * a, b * b, y, x]).T)
        ix, X, Y, Z = self.region((min(x - a), min(y - b), z[0]), (max(x + a), max(y + b), z[-1]), k + 2)
        A, B, U, V = self.sec(Z)
        rr = (X - V) ** 2 + (Y - U) ** 2 * (A / B)
        val = (rr - A) / (sqrt(rr) + sqrt(A) + 0.07)
        val = mx(val, mx(self.lo - Z, Z - self.hi))
        if belly:
            w, h, z0, cc = belly
            patch = sqrt(((X - V) / w) ** 2 + ((Z - z0) / h) ** 2)
            bump = fade((1.033 - patch) * 13) * fade((U - Y) / 4)
            val -= 0.397 * bump
            if self.colors:
                c = np.where((Y < U) & (patch <= 1.0), cc, c)
        self.put(ix, val, k, c)

    def sec(self, z):
        a, b, cy, cx = np.moveaxis(self.prof(clip(z, self.lo, self.hi)).astype("f"), -1, 0)
        return mx(0.001, a), mx(0.001, b), cy, cx

    def front(self, x, z):
        a, b, y, cx = self.sec(z)
        return y - sqrt(mx(0.0001, b * (1 - (x - cx) ** 2 / a)))

    def eyes(self, z, span, r, off=0, tilt=0, eye=3, p=0.544, mode="open", aim=(0, 0)):
        for s in [-1, 1]:
            X = off + s * span
            Z = z + tilt * s
            Y = float(self.front(X, Z))
            if mode == "shut":
                ix, x, y, h = self.region((X - r * 1.35, Y - 4, Z - r), (X + r * 1.35, Y + 7, Z + r), 1)
                u = (x - X) / r
                d = self.front(x, h) - y
                l = h - Z - r * (0.26 - 0.425 * u * u) + 0.065 * s * u * r
                self.put(ix, ell(u * r, l, d, 0.0, -0.06, -0.32, r * 1.14, r * 0.42, 1.17), 0.81, self.base)
                val = sqrt(l * l + (mx(abs(u) - 0.91, 0) * r) ** 2) - r * (0.139 - 0.075 * u * u)
                self.put(ix, mx(val, -d - 0.29), 0.09, 4, True)
                continue
            # orthonormal basis with a small forward cant for bright visible eyes
            dx = float(self.front(X + 0.08, Z) - self.front(X - 0.08, Z)) / 0.16
            dz = float(self.front(X, Z + 0.08) - self.front(X, Z - 0.08)) / 0.16
            N = np.array([dx * 0.78, -1.0, dz * 0.76])
            N /= np.linalg.norm(N)
            U = np.array([-N[1], N[0], 0])
            U /= np.linalg.norm(U)
            V = np.cross(N, U)
            ix, x, y, h = self.region(
                (X - r * 1.43, Y - r * 1.46, Z - r * 1.41), (X + r * 1.43, Y + r * 1.35, Z + r * 1.41), 1.1
            )

            def dot(t):
                return t[0] * (x - X) + t[1] * (y - Y) + t[2] * (h - Z)

            u, v, d = dot(U), dot(V), dot(N)
            # gently domed ring, proud black pupil and catchlight; printable without colour
            self.put(ix, ell(u, v, d, 0, 0, -0.15 * r, r, r * 1.025, r * 0.66), 0.175, eye)
            ax, az = -s * r * 0.065 + aim[0], -0.066 * r + aim[1]
            self.put(ix, ell(u, v, d, ax, az, 0.307 * r, p * r, p * r * 1.034, 0.362 * r), 0.075, 4)
            self.put(
                ix,
                ell(
                    u, v, d, ax - 0.31 * p * r, az + 0.355 * p * r, 0.62 * r, 0.135 * r, 0.135 * r, 0.096 * r
                ),
                0.041,
                5,
            )

    def smile5(self, z, w, up=0.76, tilt=0, off=0, depth=0.98):
        Y = float(self.front(off, z))
        ix, x, y, h = self.region((off - w - 2, Y - 4, z - 3), (off + w + 2, Y + 8, z + 4), 1)
        u = (x - off) / w
        line = h - z - up * u * u - tilt * u
        d = self.front(x, h) - y
        r = clip(0.39 + 0.014 * w, 0.414, 0.571) * (1.0 - 0.65 * u * u)
        self.put(ix, ell(u * w, d, line, 0, -0.42, -0.12, w * 1.12, 0.89, 0.97), 0.48, self.base)
        cut = mx(sqrt(line**2 + mx(abs(x - off) - w + 0.18, 0) ** 2) - r, -d - depth + 0.36 * abs(line))
        self.put(ix, cut, 0.123, 6, True)

    def grin(self, z, w, h, teeth=False):
        Y = float(self.front(0, z))
        ix, x, y, l = self.region((-w - 1.5, Y - 6, z - h - 2), (w + 1.5, Y + 11, z + 3), 1)
        d = self.front(x, l) - y
        u = x / w
        top = z + 1.14 * u * u + 0.21 * u
        bottom = z - h + h * (0.68 * u * u + 0.43 * u**6)
        val = joinmax(
            joinmax((bottom - l) / sqrt(1 + (h * (1.36 * u + 2.58 * u**5) / w) ** 2), l - top, 0.6),
            abs(x) - w,
            1.05,
        )
        self.put(ix, sqrt((val + 0.04) ** 2 + (d + 0.39) ** 2) - 0.82, 0.39, self.base)
        deep = 3.4 - 0.66 * u * u
        self.put(ix, joinmax(val, -deep - d, 0.9), 0.18, 6, True)
        if teeth:
            # continuous support behind the scalloped smile
            btm = top - 1.31 - 0.19 * np.cos(x * 3.15)
            ledge = joinmax(btm - l, abs(x) - w * 0.815, 0.42)
            ledge = joinmax(ledge, -d - 4.4, 0.19)
            self.put(ix, mx(ledge, d + 1.27 + 0.41 * clip(top - l, 0, 1.46)), 0.22, 5)
            self.put(ix, ell(x, l, d, 0, z - h + 0.78, -2.07, w * 0.47, 1.13, 0.94), 0.24, 5)
        self.put(ix, ell(x, l, d, 0, z - h * 0.77, -2.78, w * 0.639, h * 0.229, 1.5), 0.4, 7)

    def paw(self, X, Y, Z=2.27, r=1.0, c=2, count=3):
        self.o((X, Y, Z), (5.48 * r, 5.55 * r, 4.0 * r), 1.13, c)
        for j in range(count):
            a = j - (count - 1) / 2
            self.o(
                (X + a * r * 3.24, Y - r * (4.11 - 0.77 * a * a), Z - 0.21 * r),
                (2.21 * r, 3.02 * r, 3 * r),
                0.309,
                c,
            )

    def disc(self, r, s, h=3.1, c=1):
        # soft double bevel integral stand
        ix, x, y, z = self.region((-r, -s, -1.6), (r, s, h + 1), 1)
        sh = (sqrt((x / r) ** 2 + (y / s) ** 2) - 1) * min(r, s)
        a = joinmax(sh, mx(-1.1 - z, z - h), 1.68)
        self.put(ix, a, 0.39, c)

    def build(self):
        info("start", self.n, self.field.shape)
        self.sculpt()
        boundary = [min(self.field.take(i, axis=j).min() for i in [0, -1]) for j in range(3)]
        assert min(boundary) > 0, ("clipped!", boundary)
        info("isosurface")
        v, f, _, _ = marching_cubes(self.field, 0, gradient_direction="ascent", allow_degenerate=False)
        self.field = None
        v = self.org + v * self.step
        # Taubin smoothing with volume compensation
        i, j = f.ravel(), f[:, [1, 2, 0]].ravel()
        M = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
        deg = np.asarray(M.sum(1))
        for k in [0.52, -0.38, 0.52, -0.38, 0.52, -0.38, 0.45]:
            v += k * (M @ v / deg - v)
        m = trimesh.Trimesh(v, f, process=False)
        if m.volume < 0:
            f = f[:, ::-1]
        a = md.Manifold(
            md.Mesh64(np.ascontiguousarray(v, dtype="d"), np.ascontiguousarray(f, dtype="uint64"))
        )
        info("raw", a.status(), a.num_tri(), a.genus())
        a = a.trim_by_plane((0, 0, 1), -0.08)
        solids = a.decompose()
        info("parts", len(solids), [round(p.volume(), 3) for p in solids][:10])
        a = max(solids, key=lambda p: p.volume()).simplify(0.0128).trim_by_plane((0, 0, 1), 0)
        info("final", a.status(), a.num_tri(), a.genus(), a.bounding_box())
        mesh = a.to_mesh64()
        v = mesh.vert_properties[:, :3].copy()
        f = mesh.tri_verts.astype("i")
        v[abs(v[:, 2]) < 1e-5, 2] = 0
        # Retain only the exterior surface. No sealed bubbles inside the solid.
        labels = trimesh.graph.connected_component_labels(
            trimesh.Trimesh(v, f, process=False).face_adjacency, node_count=len(f)
        )
        if labels.max() > 0:
            ext = trimesh.Trimesh(v, f[labels == np.bincount(labels).argmax()], process=False)
            ext.remove_unreferenced_vertices()
            v, f = ext.vertices.copy(), ext.faces.copy()
        # Reevaluate materials on final triangle centroids
        self.colors = True
        self.pts = v[f].mean(1).T.astype("f")
        self.field = np.full(len(f), 8, dtype="f")
        self.paint = np.zeros(len(f), dtype="u1")
        self.sculpt()
        print("materials", np.bincount(self.paint))
        m = trimesh.Trimesh(v, f, process=False)
        info("mesh", m.is_volume, m.center_mass, m.euler_number, m.extents)
        stem = str(ROOT / ("n%02d" % self.n))
        assert m.is_volume and m.body_count == 1 and abs(m.bounds[0, 2]) < 0.0001
        foot = MultiPoint(v[v[:, 2] == 0, :2]).convex_hull
        info("margin", foot.exterior.distance(Point(m.center_mass[:2])))
        assert foot.contains(Point(m.center_mass[:2]))
        m.export(stem + ".stl")
        np.savez(stem + ".npz", v=v, f=f, m=self.paint)
