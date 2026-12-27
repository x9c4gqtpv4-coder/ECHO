"""Recolour the contributions to a mixed edge, leaving opaque RGB on the A0 path."""
from dataclasses import replace

import numpy as np
from PIL import Image


class EdgeMix:
    """Reuse the projection grid. Keep only locally supported colour pairs."""

    def capture(self, source, out, fields, step):
        h, w = out.shape
        if (type(step) is not int or not 1 <= step <= 96 or h*w > 32_000_000
                or fields.shape != ((h+step-1)//step+2, (w+step-1)//step+2, 9)):
            raise ValueError("Invalid colour mixture grid")
        self.shape, self.step = out.shape, step
        self.grid_shape = fields.shape[:2]
        # Channels are confidence-weighted B, F-B, foreground/background variances, confidence.
        weight = fields[:, :, 8]
        stable = ((weight > .42) & (fields[:, :, 7] < 220*weight)
                  & (fields[:, :, 6] < 1400*weight))
        self.ids = np.flatnonzero(stable)
        data = fields.reshape(-1, 9)[self.ids]
        if (not np.isfinite(data).all() or np.any(data[:, 6:8] < 0)
                or np.any(data[:, 8] > 1.00001)):
            raise ValueError("Invalid mixed-edge estimates")
        self.trust = np.clip((data[:, 8]-.42)/.48, 0, 1)
        data[:, :6] /= data[:, 8:]
        data[:, 3:6] += data[:, :3]
        self.colors = np.rint(data[:, :6].clip(0, 255)).astype(np.uint8)

    def _grid(self, plans, render):
        # Evaluate the existing bounded transforms on the small endpoint palette.
        # Carry changes rather than replacement RGB to preserve fine detail.
        grid = np.zeros((*self.grid_shape, 13), np.float32)
        rows = np.zeros((self.ids.size, 13), np.float32)
        rows[:, :6] = self.colors
        rows[:, -1] = 1.
        for j, plan in enumerate(plans):
            if not plan.strength:
                continue
            c = 3*j
            colors = self.colors[:, c:c+3]
            swatch = Image.fromarray(colors[None, :, :])
            opaque = replace(plan, mask=Image.new("L", swatch.size, 255))
            result, _ = render(swatch, [opaque])
            rows[:, 6+c:9+c] = np.asarray(result, np.float32)[0] - colors
        grid.reshape(-1, 13)[self.ids] = rows*self.trust[:, None]
        return grid

    def apply(self, source, encoded, plans, render, *, masks=None):
        if (source.shape[:2] != self.shape or [p.name for p in plans] not in
                (["background"], ["background", "person"])):
            raise ValueError("Expected matching two-region edge evidence")
        stats = {"evaluated_pixels": 0, "changed_pixels": 0, "review_reasons": []}
        if not self.ids.size:
            return stats
        from .fast_render import mix_kernel
        h, w = self.shape
        if masks is None:
            masks = [np.asarray(p.mask) for p in plans]
        if (len(masks) != len(plans) or any(m.shape != self.shape or m.dtype != np.uint8 for m in masks)
                or source.shape != encoded.shape or not encoded.flags.c_contiguous
                or source.shape != (h, w, 3) or source.dtype != np.uint8 or encoded.dtype != np.uint8
                or not encoded.flags.writeable or np.shares_memory(encoded, source)):
            raise ValueError("Invalid buffers for mixed edge")
        if len(masks) == 2 and np.bitwise_xor(*masks).min() != 255:
            raise ValueError("Mixed edges require complementary masks")
        matte = masks[0].ravel()
        # Skip both exact endpoints, weak edit weights and near-opaque fibres.
        band = (matte - np.uint8(5)) <= 245
        count = np.count_nonzero(band)
        if count > 1_500_000:
            stats["review_reasons"].append("edge_excessive_mixture")
            return stats
        if not count:
            return stats
        grid = self._grid(plans, render)
        if grid.shape != ((h+self.step-1)//self.step+2, (w+self.step-1)//self.step+2, 13):
            raise ValueError("Unexpected grid geometry")
        fg_strength = plans[1].strength if len(plans) == 2 else 0
        native = mix_kernel()
        if native and source.flags.c_contiguous:
            counts = np.zeros(2, np.uint64)
            args = source, encoded, matte, grid, counts
            native(h, w, self.step, plans[0].strength, fg_strength, *(v.ctypes.data for v in args))
            stats['evaluated_pixels'], stats['changed_pixels'] = map(int, counts)
            return stats
        ids = np.flatnonzero(band)
        out, src = encoded.reshape(-1, 3), source.reshape(-1, 3)
        for start in range(0, ids.size, 32768):
            index = ids[start:start+32768]
            y, x = np.divmod(index, self.shape[1])
            # Same half-pixel coordinates as the projection kernel.
            i, fy = np.divmod((y.astype(np.float32)+.5)/self.step+.5, 1.)
            j, fx = np.divmod((x.astype(np.float32)+.5)/self.step+.5, 1.)
            i, j = i.astype(np.int32), j.astype(np.int32)
            fx, fy = fx[:, None], fy[:, None]
            data = ((grid[i,j]*(1-fx) + grid[i,j+1]*fx)*(1-fy)
                    + (grid[i+1,j]*(1-fx) + grid[i+1,j+1]*fx)*fy)
            w = data[:, 12:]
            data[:, :12] /= np.maximum(w, 1.e-6)
            b = matte[index, None].astype(np.float32)/255
            original, legacy = src[index].astype(np.float32), out[index]
            residual = original - (data[:, :3]*b + data[:, 3:6]*(1-b))
            # Conflicting foreground colours or a moving shadow keep the base result.
            w *= np.clip(1 - np.einsum("ij,ij->i", residual, residual)[:,None]/400, 0, 1)
            candidate = original + data[:, 6:9]*b + data[:, 9:12]*(1-b)
            safe = ((w[:, 0] > 0) & ((b*plans[0].strength+(1-b)*fg_strength)[:, 0] > 1/255)
                    & (np.minimum(legacy, 255-legacy).min(1) > 0)
                    & (np.minimum(candidate, 255-candidate).min(1) >= 0))
            delta = np.rint(w*np.clip(candidate-legacy, -12, 12))
            out[index[safe]] = (legacy[safe]+delta[safe]).astype(np.uint8)
            stats["evaluated_pixels"] += int(safe.sum())
            stats["changed_pixels"] += int(np.count_nonzero(safe & np.any(delta != 0, axis=1)))
        return stats
