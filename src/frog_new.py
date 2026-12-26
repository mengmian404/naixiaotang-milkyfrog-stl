"""New 90 mm figures. All lengths in mm, front toward -Y, build plane at Z=0.
Run via src/build.py. Coordinates are in millimetres.
"""

from pathlib import Path
import numpy as np
import trimesh, manifold3d as md
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from skimage.measure import marching_cubes
from numpy import minimum as mn, maximum as mx, sqrt, clip, abs
from frog import Figure, info, joinmax, smooth, ell

OUT = Path("build")


def ease(x):
    t = clip(x, 0, 1)
    return t * t * (3 - 2 * t)


class Milk(Figure):
    def __init__(self, n, step):
        super().__init__(n, step)
        # Profiles follow the front, rear and side references independently.
        # Loft squared radii. Rounded crown, a little muzzle, receding neck and
        # forward weight of the abdomen are all in this skin.
        if n == 2:
            profile = [
                (23.4, 0, 0, 1.65),
                (24.8, 9.0, 8.8, 1.75),
                (28, 15.4, 14.2, 1.8),
                (33, 19, 17.9, 1.95),
                (40, 20.95, 19.8, 1.95),
                (46, 20.82, 19.55, 1.64),
                (52, 19.55, 18.36, 1.15),
                (57, 18.1, 17.08, 0.38),
                (62, 16.45, 16.13, -1.05),
                (65, 15, 16.34, -3.4),
                (68, 13.6, 16.76, -5.58),
                (72, 12.12, 15.99, -7.62),
                (76, 11.02, 14.21, -9.23),
                (80, 10.0, 11.92, -10.5),
                (83, 8.94, 9.65, -11.34),
                (86, 6.89, 6.98, -12.02),
                (88.25, 4.01, 3.94, -12.31),
                (89.35, 0, 0, -12.45),
            ]
        else:
            profile = [
                (24.9, 0, 0, -0.45),
                (26.05, 8.0, 7.5, -0.5),
                (28.8, 14.44, 12.65, -0.78),
                (33.5, 18.17, 16.16, -0.95),
                (40, 19.77, 17.93, -1.04),
                (46, 19.87, 18.03, -0.85),
                (52, 19.03, 16.93, -0.23),
                (57, 17.72, 15.4, 0.5),
                (62, 15.68, 13.72, 1.35),
                (67, 13.07, 11.61, 1.96),
                (71, 11.36, 10.47, 1.7),
                (74.2, 10.52, 10.34, 0.28),
                (77.8, 9.97, 10.63, -0.98),
                (81, 9.47, 9.93, -1.58),
                (84, 8.51, 8.54, -1.83),
                (86.6, 6.71, 6.73, -1.86),
                (89.12, 3.65, 3.55, -1.85),
                (90, 0, 0, -1.84),
            ]
        z, r, d, y = np.array(profile, dtype="f").T
        self.prof = CubicSpline(z, np.array([r * r, d * d, y]).T)
        self.lo = z[0]
        self.hi = z[-1]

    def belly(self, x, z):
        # Egg-shaped splash, slightly fuller in its lower half.
        h = (z - (46.02 if self.laugh else 46.95)) / (13.2 if self.laugh else 12.93)
        radius = (19.45 if self.laugh else 18.98) - 1.6 * h
        return sqrt(h * h + (x / radius) ** 2)

    def body(self):
        ix, x, y, z = self.region((-22, -25, self.lo), (22, 23, self.hi), 1.4)
        a, b, cy = self.section(z)
        rr = x * x + (y - cy) ** 2 * (a / b)
        val = (rr - a) / (sqrt(rr) + sqrt(a) + 0.05)
        del rr
        # Do not leave a tiny flat on the crown when the loft goes to zero.
        val = mx(val, mx(self.lo - z, z - self.hi))
        patch = self.belly(x, z)
        val -= ease((1.035 - patch) * 11.25) * ease((cy - y) / 5.6) * 0.43
        self.put(ix, val, 0, ((y < cy) & (patch < 0.995)).astype("u1") if self.colors else 0)
        del val
        # Build up both cheeks, keeping the effect continuous into the smile.
        if self.laugh:
            ix, x, y, z = self.region((-11, -26, 71), (11, -12, 85), 0.6)
            extra = 0.65 * np.exp(-(((abs(x) - 6.85) / 3.01) ** 2) - ((z - 77.05) / 2.18) ** 2)
            extra += 0.49 * np.exp(-((x / 5.52) ** 2) - ((z - 76.25) / 1.87) ** 2)
        else:
            ix, x, y, z = self.region((-10, -14, 72), (10, -5, 85), 0.5)
            extra = 0.42 * np.exp(-(((abs(x) - 5.22) / 3.18) ** 2) - ((z - 78.43) / 2.23) ** 2)
            extra += 0.85 * np.exp(-((x / 3.62) ** 2) - ((z - 78.32) / 1.58) ** 2)
        self.field[ix] -= extra

    def legs(self, s):
        # Knees bend a little forward, calf and ankle recede. Each foot carries
        # four splayed, webbed toes with separately rolled pads.
        h = 1.16 if self.laugh else 0

        def m(p):
            return [(s * x, y + h, z, r) for x, y, z, r in p]

        self.tube(
            m(
                [
                    (9.55, 0.02, 31.4, 6.52),
                    (10.66, -0.56, 26.37, 6.15),
                    (11.12, -0.69, 22.15, 5.7),
                    (11.75, 0.53, 17.54, 5.02),
                    (12.39, 2.48, 12.33, 4.01),
                    (12.79, 3.21, 8.18, 2.98),
                    (13.12, 2.77, 4.46, 2.42),
                ]
            ),
            3.16,
            0,
            (1, 1.12, 1),
        )
        self.tube(
            m(
                [
                    (13.14, 2.94, 5.44, 2.41),
                    (13.28, 2.06, 3.74, 2.76),
                    (14.6, -0.65, 2.28, 3.63),
                    (16.48, -3.58, 1.72, 3.63),
                ]
            ),
            1.21,
            2,
            (1.1, 1.1, 0.81),
        )
        self.oval((s * 13.08, 3.03 + h, 1.55), (3.19, 3.33, 2.53), 1.45, 2)
        # Soft arc through the toe roots rather than a rectangular sole.
        self.tube(
            m(
                [
                    (13.24, -5.95, 1.25, 2.45),
                    (16.37, -5.9, 1.19, 2.5),
                    (19.12, -4.35, 1.15, 2.21),
                    (20.32, -2.66, 1.07, 1.82),
                ]
            ),
            0.77,
            2,
            (1, 1, 0.74),
        )
        for j, (x1, y1, x2, y2, r) in enumerate(
            [
                (13.22, -6.54, 13.22, -10.45, 1.54),
                (15.78, -6.34, 16.73, -10.05, 1.5),
                (18.33, -5.36, 20.29, -8.46, 1.4),
                (20.1, -3.67, 22.98, -5.38, 1.29),
            ]
        ):
            self.tube(
                m(
                    [
                        (x1 - 0.69, -3.08 + j * 0.42, 1.56, 1.6),
                        (x1, y1, 1.38, r + 0.14),
                        (0.37 * x1 + 0.63 * x2, 0.37 * y1 + 0.63 * y2, 1.16, r - 0.06),
                        (x2, y2, 1.03, r),
                    ]
                ),
                0.49,
                2,
                (1, 1, 0.93),
            )
            self.oval((s * x2, y2 + h, 1.07), (r * 1.05, r * 1.07, r * 0.97), 0.22, 2)

    def down(self, s):
        def m(p):
            return [(s * x, y, z, r) for x, y, z, r in p]

        # Broad shoulder, tucked elbow, softly tapering wrist.
        self.tube(
            m(
                [
                    (12.36, 0.12, 62.13, 5.19),
                    (16.38, -0.05, 59.16, 4.83),
                    (20.24, -0.5, 54.35, 4.21),
                    (22.73, -1.73, 49.12, 4.07),
                    (23.45, -3.12, 44.36, 4.01),
                    (23.31, -4.56, 40.44, 3.52),
                    (22.69, -6.07, 36.28, 2.82),
                ]
            ),
            1.52,
            0,
            (1, 1.16, 1),
        )
        self.tube(
            m([(22.74, -6.05, 36.93, 2.8), (22.34, -6.61, 34.72, 2.97), (21.54, -6.62, 33, 2.83)]),
            0.82,
            2,
            (0.85, 1.38, 1),
        )
        # Fingers follow a shell around the outer thigh. They overlap at the
        # roots and turn inwards at their tips.
        for j, (f, l) in enumerate([(0.08, 0.73), (0.0, 0.0), (0.1, 0.23), (0.44, 1.1)]):
            self.tube(
                m(
                    [
                        (21.61 + f, -9.28 + 1.8 * j, 33.96, 1.27),
                        (21.54 + f, -9.28 + 1.98 * j, 31.89 + l * 0.48, 1.28 if self.n == 3 else 1.16),
                        (20.83 + f, -9.06 + 2.05 * j, 30.28 + l, 1.16 if self.n == 3 else 1.02),
                        (19.97 + f, -8.71 + 2.09 * j, 29.78 + l, 1.06 if self.n == 3 else 0.995),
                    ]
                ),
                0.49 if self.n == 3 else 0.39,
                2,
            )
        self.tube(
            m(
                [
                    (22.14, -9.04, 35.66, 1.43),
                    (21.53, -10.01, 34.41, 1.39),
                    (20.38, -10.68, 33.16, 1.21),
                    (19.65, -10.74, 32.61, 1.06),
                ]
            ),
            0.55,
            2,
        )

    def like(self):
        self.tube(
            [
                (-12.25, -0.3, 62.1, 5.38),
                (-17.02, -1.32, 59.05, 5.14),
                (-21.51, -4.6, 54.13, 4.74),
                (-23.18, -8.97, 49.81, 4.61),
                (-23.11, -12.22, 49.02, 4.72),
                (-21.87, -15.84, 50.27, 4.49),
                (-19.51, -18.28, 53.45, 3.95),
                (-17.56, -19.96, 56.65, 3.49),
            ],
            1.66,
        )
        # Fist in three-quarter view, rounded heel of the palm and thenar mound.
        self.tube(
            [(-17.71, -19.88, 56.3, 3.55), (-16.72, -20.4, 58.61, 4.49), (-16.47, -20.24, 61.04, 4.37)],
            0.85,
            2,
            (1.08, 0.86, 1),
        )
        self.oval((-19.11, -21.17, 60.12), (2.91, 3.05, 4.2), 0.75, 2)
        self.oval((-13.62, -20.24, 60.08), (2.85, 2.17, 4.62), 0.5, 2)
        self.tube(
            [
                (-19.18, -21.71, 60.18, 2.5),
                (-19.94, -21.39, 62.79, 2.26),
                (-19.57, -21.21, 65.44, 1.92),
                (-19.88, -20.95, 67.89, 1.84),
                (-20.45, -20.6, 69.56, 1.66),
            ],
            0.69,
            2,
            (1, 1.07, 1),
        )
        # Each finger wraps backwards into the palm at a different angle.
        for j, (left, end, h, r, a) in enumerate(
            [
                (-17.08, -11.51, 63.8, 1.51, 0.18),
                (-17.33, -10.96, 61.23, 1.51, 0.29),
                (-17.75, -11.39, 58.66, 1.43, 0.62),
                (-17.63, -12.55, 56.32, 1.28, 1.02),
            ]
        ):
            self.tube(
                [
                    (left - 0.44, -22.04, h - 0.61 + a * 0.38, r + 0.13),
                    (left + 0.89, -23.34, h - 0.09, r),
                    ((left + end) / 2 + 0.85, -23.34 - 0.15 * (1 - j), h + 0.15, r * 0.98),
                    (end, -22.54, h - 0.04 - a * 0.24, r * 0.97),
                    (end + 0.49, -20.73, h - 0.45, r * 0.94),
                    (end - 0.93, -19.01, h - 0.76, r * 0.86),
                ],
                0.235,
                2,
                (1, 1, 0.98),
            )

    def hug(self, s):
        def m(p):
            return [(s * x, y, z + s * 0.31, r) for x, y, z, r in p]

        self.tube(
            m(
                [
                    (12.7, -1.21, 62.26, 5.65),
                    (17.98, -4.12, 59.58, 5.34),
                    (21.8, -7.62, 55.35, 4.82),
                    (23, -10.03, 50.51, 4.76),
                    (22.26, -12.22, 47.34, 4.9),
                    (18.86, -15.22, 44.09, 4.73),
                    (14.18, -17.7, 41.78, 4.23),
                    (10.34, -18.91, 40.22, 3.49),
                ]
            ),
            1.52,
        )
        self.tube(
            m([(10.52, -18.91, 40.38, 3.53), (8.54, -19.54, 39.92, 4.05), (6.62, -19.79, 39.4, 3.74)]),
            0.91,
            2,
            (1, 0.76, 1.12),
        )
        self.oval((s * 7.57, -17.14, 39.84 + s * 0.31), (4.72, 2.99, 5.16), 0.74, 2)
        # Blend the inner forearm into the abdomen, so no hidden void prints.
        self.tube(
            m(
                [
                    (9.33, -15.6, 40.55, 3.38),
                    (14.6, -13.09, 43.54, 3.58),
                    (18.26, -9.97, 47.6, 3.42),
                    (19.8, -6.75, 51.4, 3.1),
                ]
            ),
            1.76,
            0,
        )
        for j, (z, end, drop, dy) in enumerate(
            [
                (42.17, 1.59, 0.7, 0.0),
                (39.91, 1.35, 0.76, 0.28),
                (37.55, 1.95, 0.98, 0.94),
                (35.5, 3.66, 1.36, 1.96),
            ]
        ):
            r = 1.34 if j < 3 else 1.18
            self.tube(
                m(
                    [
                        (7.71, -20.2 + dy, z + 0.76, r + 0.28),
                        (5.27 + 0.48 * j, -20.68 + dy, z + 0.01, r + 0.05),
                        (end + 0.86, -20.39 + dy, z - drop * 0.64, r - 0.09),
                        (end, -19.63 + dy, z - drop, r - 0.16),
                    ]
                ),
                0.37,
                2,
            )
        self.tube(
            m(
                [
                    (8.73, -19.37, 42.16, 1.96),
                    (7.39, -19.57, 44.02, 1.63),
                    (5.53, -19.56, 45.22, 1.44),
                    (3.28, -19.38, 45.56, 1.31),
                ]
            ),
            0.44,
            2,
        )

    def put(self, ix, d, k=0, col=0, cut=False):
        if self.colors or k not in (1.52, 1.66):
            return super().put(ix, d, k, col, cut)
        a = self.field[ix]
        z = self.grid[2][ix[2]][None, None, :]
        wide = k + 2.9 * ease((z - 51.0) / 8.5)
        self.field[ix] = mn(a, d) - mx(wide - abs(a - d), 0) ** 2 * (0.25 / wide)

    def bridge(self):
        if not self.laugh:
            return
        # Back every finger against the belly. A short fill runs exactly
        # along the view ray, leaving the front silhouette and grooves intact.
        ix, x, y, z = self.region((-13, -25, 31), (13, -8, 50), 0)
        a = self.field[ix]
        p = np.minimum.accumulate(a, axis=1)
        q = np.minimum.accumulate(a[:, ::-1, :], axis=1)[:, ::-1, :]
        mask = mx(abs(x) - 10.7, abs(z - 40.25) - 7.27)
        wedge = joinmax(p, q, 0.28)
        self.field[ix] = smooth(a, mx(wedge, mask), 0.28)

    def eye(self, s):
        cx = s * 5.16
        cz = 82.87 + (s * 0.105 if self.n == 3 else 0)
        cy = float(self.skin(np.float32(cx), np.float32(cz)))
        ix, x, y, z = self.region((cx - 4.6, cy - 4.5, cz - 4.6), (cx + 4.6, cy + 4.5, cz + 4.6), 0.25)
        # A low socket and a dome are built in the local tangent frame.
        u = (x - cx) * 0.855 + s * 0.519 * (y - cy)
        v = (z - cz) * 0.957 + 0.29 * (-s * 0.519 * (x - cx) + 0.855 * (y - cy))
        w = (z - cz) * 0.29 + 0.957 * (s * 0.519 * (x - cx) - 0.855 * (y - cy))
        self.put(ix, ell(u, v, w, 0, 0.04, -0.98, 3.74, 3.78, 1.27), 0.56, 0)
        r = sqrt((u / 2.61) ** 2 + (v / 2.66) ** 2)
        self.put(ix, ell(u, v, w, 0, 0, -0.55, 2.96, 3.05, 0.91), 0.21, 0)
        self.put(ix, ell(u, v, w, 0, 0, -0.12, 2.69, 2.72, 1.355), 0.13, 3)
        # Pupils look forward, accounting for the outward curvature of the face.
        pu = -s * 0.45 + (0.21 if self.n == 3 else 0)
        pv = -0.34 + (0.085 if self.n == 3 else 0)
        self.put(ix, ell(u, v, w, pu, pv, 0.58, 1.68, 1.75, 1.075), 0.07, 4)
        # A physical catchlight, integrated into the pupil.
        self.put(ix, ell(u, v, w, pu - 0.54, pv + 0.66, 1.467, 0.396, 0.417, 0.292), 0.065, 5)

    def smile(self):
        ix, x, y, z = self.region((-6.9, -15, 74), (6.9, -6, 81.1), 1)
        u = x / (4.43 if self.n == 1 else 4.82)
        mid = 77.92 + (0.62 * u * u + 0.058 * u if self.n == 1 else 0.88 * u * u - 0.38 * u + 0.085 * u**3)
        d = self.skin(x, z) - y
        a = z - mid
        # Plump upper muzzle over a rounded tapered crease.
        self.put(ix, ell(x, d, a, 0, 0.17, 0.26, 4.46, 0.91, 0.69), 0.33, 0)
        self.put(ix, ell(x, d, a, 0, 0.14, -0.48, 4.07, 0.75, 0.86), 0.44, 0)
        self.put(ix, ell(x, d, a, 0, -0.25, -1.0, 3.67, 0.79, 1.36), 0.71, 0)
        r = (0.398 if self.n == 1 else 0.455) - 0.175 * u * u
        line = sqrt(a * a + mx(abs(u) - 0.965, 0) ** 2 * 20)
        cut = joinmax(line - r, -d - 0.56 + line * 0.9, 0.2)
        self.put(ix, cut, 0.1, 6, True)

    def laughter(self):
        for s in (-1, 1):
            ix, x, y, z = self.region((s * 5.84 - 4.6, -26, 76), (s * 5.84 + 4.6, -13, 85), 0.62)
            u = (x - s * 5.84) / 2.98
            h = z - (81.03 - 0.88 * u * u + 0.21 * s * u + 0.06 * s)
            d = self.skin(x, z) - y
            self.put(ix, ell(u, h, d, 0, 0.17, -0.27, 1.16, 1.92, 1.57) * 1.3, 0.45, 0)
            self.put(ix, ell(u, h, d, 0, -0.51, -0.19, 1.0, 1.37, 1.39) * 1.3, 0.45, 0)
            slit = sqrt(h * h + mx(abs(u) - 0.963, 0) ** 2 * 9) - (0.513 - 0.328 * u * u)
            self.put(ix, joinmax(slit, -d + 0.02, 0.25), 0.084, 4, True)
        ix, x, y, z = self.region((-9, -27, 63), (9, -13, 79), 0.64)
        d = self.skin(x, z) - y
        t = x / 6.8
        top = 76.38 + 0.73 * t * t + 0.085 * t
        bottom = 65.98 + 5.31 * t * t + 4.03 * t**6 + 0.07 * t
        edge = joinmax(
            joinmax((bottom - z) / sqrt(1 + (1.56 * t + 3.56 * t**5) ** 2), z - top, 0.7), abs(x) - 6.8, 1.15
        )
        lip = sqrt((edge + 0.025) ** 2 + (d + 0.49) ** 2) - 1.09
        self.put(ix, lip, 0.49, 0)
        self.put(ix, ell(x, z, d, 0, 66.05, -0.54, 5.29, 2.09, 1.04), 0.63, 0)
        # Round the back of the mouth rather than ending it on a flat recess.
        depth = 4.38 - 1.56 * t * t - 0.021 * (z - 71.8) ** 2
        self.put(ix, joinmax(edge, -depth - d, 1.67), 0.24, 6, True)
        seat = joinmax(74.81 + 0.016 * x * x - z, abs(x) - 5.43, 0.58)
        seat = joinmax(seat, -d - 4.75, 0.18)
        self.put(ix, mx(seat, d + 1.79 + clip((76.21 - z) * 1.94, 0, 2.8)), 0.21, 6)
        for j in range(8):
            a = (j - 3.5) * 1.29
            # Tiny scallops and two slightly longer cuspids, as in the reference.
            deep = 1.015 - 0.012 * a * a + (0.48 if j in (1, 6) else 0)
            tooth = (
                ((x - a) / 0.78) ** 4 + ((z - top + 0.32) / deep) ** 4 + ((d + 1.49) / 1.16) ** 4
            ) ** 0.25 - 1
            self.put(ix, tooth * 0.85, 0.066, 5)
        tongue = ell(x, z, d, 0, 68.32, -3.95, 4.81, 1.92, 1.55)
        self.put(ix, tongue, 0.5, 7)
        # Lower incisors and a short rounded return at both corners.
        for j in range(6):
            a = (j - 2.5) * 1.28
            tooth = (
                ((x - a) / 0.78) ** 4
                + ((z - 67.46 - 0.138 * x * x) / 0.548) ** 4
                + ((d + 1.95 + 0.031 * x * x) / 0.88) ** 4
            ) ** 0.25 - 1
            self.put(ix, tooth * 0.74, 0.134, 5)

    def tone(self, v, f):
        x, y, z = v.T
        i, j = f.ravel(), f[:, [1, 2, 0]].ravel()
        M = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
        deg = np.asarray(M.sum(1)).ravel()

        def alpha(k, n):
            a = np.bincount(i, weights=np.repeat(self.paint == k, 3), minlength=len(v)) / deg
            for _ in range(n):
                a = 0.16 * a + 0.84 * (M @ a) / deg
            return a

        # Keep the colour guide attached to the physical ridges. The soft
        # boundaries of the original are stored as optional vertex tints.
        def tint(a, b, t):
            return a + (np.asarray(b) - a) * t[:, None]

        body = tint(np.array([255.0, 189.0, 44.0]), [255.0, 228.0, 92.0], ease((z - 19) / 67))
        cheeks = np.exp(-(((abs(x) - 6.7) / 3.4) ** 2) - ((z - (77 if self.laugh else 78)) / 2.18) ** 2)
        body = tint(body, [252, 129, 62], 0.285 * cheeks * ease((-y - 3) / 5))
        belly = alpha(1, 8)
        cream = tint(np.array([251.0, 226.0, 183.0]), [255.0, 247.0, 220.0], ease((z - 33) / 23))
        body = tint(body, cream, belly)
        # Contact-shaded pads with a soft fade into the limbs at the wrists.
        hands = alpha(2, 14)
        feet = ease((7.63 - z) / 3.89)
        hands = np.where(z < 13, feet, hands)
        umber = tint(np.array([72.0, 57.0, 44.0]), [107.0, 88.0, 64.0], ease((z - 1) / 65))
        return (tint(body, umber, hands) / 255).astype("f")

    def pose(self, v):
        x, y, z = v.T.copy()
        # Bend through the spine. Keep all facial details in the same tangent
        # frame and preserve the flat soles without compensating platforms.
        if self.n == 2:
            a = np.deg2rad(-6.6) * ease((z - 47) / 24)
            v[:, 0] = np.cos(a) * x + np.sin(a) * (z - 56)
            v[:, 2] = np.cos(a) * (z - 56) - np.sin(a) * x + 56
            v[:, 1] -= 0.78 * ease((z - 60) / 21)
        if self.n == 3:
            a = np.deg2rad(5.9) * ease((z - 55) / 20) * ease((x + 18) / 8)
            v[:, 0] = np.cos(a) * x + np.sin(a) * (z - 63)
            v[:, 2] = np.cos(a) * (z - 63) - np.sin(a) * x + 63
            v[:, 1] -= 1.23 * ease((z - 61) / 18) * ease((x + 16) / 9)
        # Standardise the whole set to the same 90 mm top plane.
        v[:, 2] *= 90 / v[:, 2].max()
        return v

    def build(self):
        info("start", self.n, self.field.shape)
        self.sculpt()
        self.bridge()
        info("isosurface")
        v, f, _, _ = marching_cubes(self.field, 0, gradient_direction="ascent", allow_degenerate=False)
        self.field = None
        v = self.org + v * self.step
        i, j = f.ravel(), f[:, [1, 2, 0]].ravel()
        M = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
        deg = np.asarray(M.sum(1))
        for k in [0.52, -0.38, 0.52, -0.38, 0.52, -0.38, 0.45]:
            v += k * (M @ v / deg - v)
        del M, deg, i, j
        m = trimesh.Trimesh(v, f, process=False)
        if m.volume < 0:
            f = f[:, ::-1]
        a = md.Manifold(
            md.Mesh64(np.ascontiguousarray(v, dtype="d"), np.ascontiguousarray(f, dtype="uint64"))
        )
        del v, f, m
        info("raw", a.status(), a.num_tri(), a.genus())
        a = a.trim_by_plane((0, 0, 1), -0.09)
        solids = a.decompose()
        info("parts", len(solids), [round(p.volume(), 4) for p in solids][:10])
        a = max(solids, key=lambda p: p.volume()).simplify(float(".0046")).trim_by_plane((0, 0, 1), 0)
        info("final", a.status(), a.num_tri(), a.genus(), a.bounding_box())
        mesh = a.to_mesh64()
        v = mesh.vert_properties[:, :3].copy()
        f = mesh.tri_verts.astype("i")
        del mesh, solids, a
        v[abs(v[:, 2]) < 1e-5, 2] = 0
        labels = trimesh.graph.connected_component_labels(
            trimesh.Trimesh(v, f, process=False).face_adjacency, node_count=len(f)
        )
        if labels.max() > 0:
            ext = trimesh.Trimesh(v, f[labels == np.bincount(labels).argmax()], process=False)
            ext.remove_unreferenced_vertices()
            v, f = ext.vertices.copy(), ext.faces.copy()
        self.colors = True
        self.pts = v[f].mean(1).T.astype("f")
        self.field = np.full(len(f), 8, dtype="f")
        self.paint = np.zeros(len(f), dtype="u1")
        self.sculpt()
        info("materials", np.bincount(self.paint))
        skin = self.tone(v, f)
        v = self.pose(v)
        m = trimesh.Trimesh(v, f, process=False)
        info("mesh", m.is_volume, m.center_mass, m.euler_number, m.extents)
        stem = OUT / ("f" + str(self.n))
        m.export(str(stem) + ".stl")
        np.savez(str(stem) + ".npz", v=v, f=f.astype("i"), m=self.paint, skin_rgb=skin)
