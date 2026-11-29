"""Packed layer properties and frame queries for the basin viewer."""
from bisect import bisect_right

import numpy as np


N_SUB = 3  # sub-bands per cell in Top->Bot mode


def layer_sort_key(name):
    parts = name.replace('Layer_', '').split('_')
    return tuple(int(p) for p in parts)


def upper_bound(x, st, en, v):
    """For every segment [st, en) of ascending x: count of items <= v.
    Vectorised bisection over all segments at once."""
    lo = st.copy()
    hi = en.copy()
    if st.size == 0:
        return lo - st
    steps = int((en - st).max()).bit_length() + 1
    for _ in range(steps):
        act = lo < hi
        if not act.any():
            break
        mid = (lo + hi) >> 1
        right = act & (x[np.where(act, mid, 0)] <= v)
        lo = np.where(right, mid + 1, lo)
        hi = np.where(act & ~right, mid, hi)
    return lo - st


def nearest_rows(x, st, en, v, segments=None):
    """Per segment: nearest node to v (ties go left), left node, next node,
    and whether v lies inside the segment's x range."""
    if segments is None or not np.isfinite(v):
        cnt = upper_bound(x, st, en, v)
    else:
        cnt = np.fromiter((xs.searchsorted(v, side='right') for xs in segments),
                          dtype=np.intp, count=len(segments))
    n = en - st
    left = np.clip(cnt - 1, 0, n - 1)
    nxt = np.minimum(left + 1, n - 1)
    xl = x[st + left]
    xr = x[st + nxt]
    near = np.where((left >= n - 1) | (v - xl <= xr - v), left, left + 1)
    inside = (v >= x[st]) & (v <= x[en - 1])

    return st + near, st + left, st + nxt, inside


class FrameView:
    """Segments (one per layer) of a single time step: views into PropData."""

    def __init__(self, pd, a, b):
        self.pd = pd
        self.st = pd.seg_start[a:b]
        self.en = pd.seg_end[a:b]
        self.layer = pd.seg_layer[a:b]
        self.r0 = int(self.st[0])
        self.r1 = int(self.en[-1])
        self.dict_rank = pd.dict_rank[self.layer]
        self.x_segments = (tuple(pd.x[start:end] for start, end in zip(self.st, self.en))
                           if self.st.size <= 32 else None)

        # Cache buffer views in workbook order for picking the first overlapping layer
        self.pick_layers = []
        if self.x_segments is not None and all(np.isfinite(xs).all() and (xs[:-1] <= xs[1:]).all()
                                               for xs in self.x_segments):
            for i in self.dict_rank.argsort():
                start, end = self.st[i], self.en[i]
                self.pick_layers.append((pd.names[self.layer[i]], memoryview(self.x_segments[i]),
                                         memoryview(pd.zt[start:end]), memoryview(pd.zb[start:end]),
                                         memoryview(pd.va[start:end])))

    def profile_rows(self, x):
        near, _, _, inside = nearest_rows(self.pd.x, self.st, self.en, x, self.x_segments)
        return near[inside]

    def profile(self, rows, interpolate):
        zt = self.pd.zt[rows]
        zb = self.pd.zb[rows]
        if not interpolate:
            v0 = v1 = self.pd.va[rows]
        else:
            v0 = self.pd.vt[rows]
            v1 = self.pd.vb[rows]

        xs = np.empty(2 * rows.size)
        ys = np.empty(2 * rows.size)
        xs[0::2] = v0
        xs[1::2] = v1
        ys[0::2] = zt
        ys[1::2] = zb

        zz = np.concatenate((zt, zb))
        if zz.size:
            _, first = np.unique(np.round(zz, 1), return_index=True)
            zz = zz[first]
        return xs, ys, zz

    def pick(self, x, depth):
        if not self.pick_layers:
            return self._pick_vectorized(x, depth)
        for name, xs, tops, bottoms, values in self.pick_layers:
            if not xs[0] <= x <= xs[-1]:
                continue
            left = max(0, bisect_right(xs, x) - 1)
            right = min(left + 1, len(xs) - 1)
            width = xs[right] - xs[left]
            weight = (x - xs[left]) / width if width else 0.0
            top = tops[left] + weight * (tops[right] - tops[left])
            bottom = bottoms[left] + weight * (bottoms[right] - bottoms[left])
            if top <= depth <= bottom or bottom <= depth <= top:
                nearest = left if x - xs[left] <= xs[right] - x else right
                return name, np.float64(values[nearest])
        return None

    def _pick_vectorized(self, x_value, depth):
        pd_ = self.pd
        x = pd_.x
        st, en = self.st, self.en
        near, left, nxt, inside = nearest_rows(x, st, en, x_value, self.x_segments)

        x0 = x[left]
        dx = x[nxt] - x0
        ok = dx != 0
        frac = np.where(ok, (x_value - x0) / np.where(ok, dx, 1.0), 0.0)
        zt = pd_.zt[left] + frac * (pd_.zt[nxt] - pd_.zt[left])
        zb = pd_.zb[left] + frac * (pd_.zb[nxt] - pd_.zb[left])

        hit = (inside & (np.minimum(zt, zb) <= depth)
               & (depth <= np.maximum(zt, zb)))
        cand = np.flatnonzero(hit)
        if cand.size == 0:
            return None
        j = cand[np.argmin(self.dict_rank[cand])]
        return pd_.names[self.layer[j]], pd_.va[near[j]]


class PropData:
    """All layers of one property packed into flat float64 arrays sorted by
    (time step, layer), so that any frame is a contiguous slice."""

    def __init__(self, layers):
        names = list(layers)
        dict_pos = {n: i for i, n in enumerate(names)}
        self.names = sorted(names, key=layer_sort_key, reverse=True)
        self.dict_rank = np.array([dict_pos[n] for n in self.names],
                                  dtype=np.int64)

        chunks = []
        lens = []
        for n in self.names:
            a = layers[n].iloc[:, [0, 1, 2, 3, 5, 6, 7]].to_numpy(
                dtype=np.float64, na_value=np.nan)
            chunks.append(a)
            lens.append(a.shape[0])
        if chunks:
            allv = np.concatenate(chunks)
            lay = np.repeat(np.arange(len(chunks)), lens)
        else:
            allv = np.empty((0, 7))
            lay = np.empty(0, dtype=np.int64)

        ok = ~np.isnan(allv[:, 1])
        if not ok.all():
            allv = allv[ok]
            lay = lay[ok]

        ts = np.unique(allv[:, 1])
        T = ts.size
        self.n_frames = T
        self.times_desc = ts[::-1].copy()
        self.times = self.times_desc.tolist()
        self.frame_cache = {}

        if T == 0:
            self.x = self.zt = self.zb = self.vt = self.vb = self.va = \
                np.empty(0)
            self.seg_start = self.seg_end = self.seg_time = \
                self.seg_layer = np.empty(0, dtype=np.int64)
            self.pair_ok = np.empty(0, dtype=bool)
            self.ptr = np.zeros(1, dtype=np.int64)
            self.z_min, self.z_max = 0.0, 1.0
            self.v_min, self.v_max = 0.0, 1.0
            return

        frame = (T - 1) - np.searchsorted(ts, allv[:, 1])
        order = frame.argsort(kind="stable")
        lay = lay[order]
        frame = frame[order]
        R = allv.shape[0]

        self.x, self.zt, self.zb, self.vt, self.vb, self.va = (
            allv[:, column][order] for column in (0, 2, 3, 4, 5, 6)
        )

        chg = np.flatnonzero((frame[1:] != frame[:-1])
                             | (lay[1:] != lay[:-1])) + 1
        self.seg_start = np.concatenate(([0], chg)).astype(np.int64)
        self.seg_end = np.concatenate((chg, [R])).astype(np.int64)
        self.seg_time = frame[self.seg_start]
        self.seg_layer = lay[self.seg_start]
        self.ptr = np.searchsorted(self.seg_time, np.arange(T + 1))

        # pair_ok[i]: rows i and i+1 belong to the same layer and time step
        self.pair_ok = np.ones(max(R - 1, 0), dtype=bool)
        self.pair_ok[self.seg_end[:-1] - 1] = False

        z_min = min(np.nanmin(self.zt), np.nanmin(self.zb))
        z_max = max(np.nanmax(self.zt), np.nanmax(self.zb))
        margin = (z_max - z_min) * 0.03
        self.z_min = float(z_min - margin)
        self.z_max = float(z_max + margin)
        self.v_min = float(np.nanmin(self.va))
        self.v_max = float(np.nanmax(self.va))

    @property
    def nbytes(self):
        return sum(array.nbytes for array in vars(self).values() if isinstance(array, np.ndarray))

    def frame(self, k):
        fr = self.frame_cache.get(k)
        if fr is None:
            fr = FrameView(self, self.ptr[k], self.ptr[k + 1])
            self.frame_cache[k] = fr
        return fr


def build_quads(pd, fr, mode, n_sub=N_SUB):
    """All cells of a frame as (M,4) x / z arrays plus one value per quad."""
    i0 = np.flatnonzero(pd.pair_ok[fr.r0:fr.r1 - 1]) + fr.r0
    if i0.size == 0:
        return None
    i1 = i0 + 1
    xl, xr = pd.x[i0], pd.x[i1]
    ztl, ztr = pd.zt[i0], pd.zt[i1]
    zbl, zbr = pd.zb[i0], pd.zb[i1]

    if mode == 'interp' and n_sub > 1:
        f = np.arange(n_sub + 1) / n_sub
        f0 = f[:-1][None, :]
        f1 = f[1:][None, :]
        fm = (f0 + f1) / 2.0
        dl = (zbl - ztl)[:, None]
        dr = (zbr - ztr)[:, None]
        z0l = ztl[:, None] + f0 * dl
        z1l = ztl[:, None] + f1 * dl
        z0r = ztr[:, None] + f0 * dr
        z1r = ztr[:, None] + f1 * dr
        vtl, vbl = pd.vt[i0][:, None], pd.vb[i0][:, None]
        vtr, vbr = pd.vt[i1][:, None], pd.vb[i1][:, None]
        val = (vtl + fm * (vbl - vtl) + vtr + fm * (vbr - vtr)) / 2.0
        pz = np.stack([z0l, z0r, z1r, z1l], axis=-1).reshape(-1, 4)
        px = np.repeat(np.stack([xl, xr, xr, xl], axis=-1), n_sub, axis=0)
        val = val.reshape(-1)
    else:
        px = np.stack([xl, xr, xr, xl], axis=-1)
        pz = np.stack([ztl, ztr, zbr, zbl], axis=-1)
        val = pd.va[i0]
    return px, pz, val


def burial_field(pd, sx, n_z=300):
    """Burial plot data at X = sx, vectorised over all layers and times."""
    if pd.seg_start.size == 0:
        return None
    rows, _, _, inside = nearest_rows(pd.x, pd.seg_start, pd.seg_end, sx)
    sel = np.flatnonzero(inside)
    if sel.size == 0:
        return None
    r = rows[sel]
    seg_t = pd.times_desc[pd.seg_time[sel]]
    seg_l = pd.seg_layer[sel]
    zt, zb, vt, vb = pd.zt[r], pd.zb[r], pd.vt[r], pd.vb[r]

    z_min_g = float(min(np.nanmin(zt), np.nanmin(zb)))
    z_max_g = float(max(np.nanmax(zt), np.nanmax(zb)))
    depth_grid = np.linspace(z_min_g, z_max_g, n_z)

    ages = pd.times_desc[::-1]
    age_fine = np.arange(ages.min(), ages.max() + 0.5, 1.0)
    age_fine = np.unique(np.concatenate([age_fine, ages]))
    field = np.full((age_fine.size, n_z), np.nan)

    order = np.lexsort((seg_t, seg_l))
    cuts = np.flatnonzero(np.diff(seg_l[order])) + 1
    dg = depth_grid[None, :]
    lines = []

    for g in np.split(order, cuts):
        t = seg_t[g]
        ztp, zbp, vtp, vbp = zt[g], zb[g], vt[g], vb[g]

        span = slice(age_fine.searchsorted(t[0]), age_fine.searchsorted(t[-1], side='right'))
        ti = age_fine[span]
        z0 = np.interp(ti, t, ztp)
        z1 = np.interp(ti, t, zbp)
        v0 = np.interp(ti, t, vtp)
        v1 = np.interp(ti, t, vbp)

        ins = (dg >= z0[:, None]) & (dg <= z1[:, None])
        th = (z1 - z0)[:, None]
        with np.errstate(divide='ignore', invalid='ignore'):
            vals = v0[:, None] + (dg - z0[:, None]) / th * (v1 - v0)[:, None]
        vals = np.where(th > 0, vals, v0[:, None])
        np.copyto(field[span], vals, where=ins)

        tf = np.linspace(t[0], t[-1], 200)
        lines.append(np.column_stack([tf, np.interp(tf, t, ztp)]))
        lines.append(np.column_stack([tf, np.interp(tf, t, zbp)]))

    return age_fine, depth_grid, field, lines, z_min_g, z_max_g
