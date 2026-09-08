"""Analytic stress fixtures; oracle trimaps are disclosed, never production accuracy."""
from dataclasses import dataclass
import numpy as np

from batch_color.color import linear_to_srgb


@dataclass
class EdgeCase:
    name: str
    rgb: np.ndarray
    alpha: np.ndarray
    trimap: np.ndarray
    mixing_space: str
    ambiguous: bool = False


def _trimap(alpha, margin=3):
    from scipy.ndimage import binary_erosion
    t = np.full(alpha.shape, .5, np.float32)
    t[binary_erosion(alpha == 0, iterations=margin, border_value=1)] = 0
    t[binary_erosion(alpha == 1, iterations=margin, border_value=1)] = 1
    return t


def build_cases():
    y, x = np.mgrid[:192, :320].astype(np.float32)
    yy, xx = y/191, x/319
    base_f = np.stack([.62+.035*yy, .08+.035*xx, .035+.015*yy], -1)
    base_b = np.stack([.045+.02*xx, .25+.035*yy, .55+.04*xx], -1)
    disk = np.clip((63-np.sqrt((x-114)**2+(y-102)**2))/3, 0, 1)
    shapes = {}
    hair = disk.copy()
    for i in range(7):
        center = 28+i*10 + .0009*(x-90)**2 + 3*np.sin(x/34+i)
        strand = (.45+.065*i)*np.exp(-((y-center)/(1.0+i*.12))**2)
        hair = np.maximum(hair, strand*((x>78)&(x<300)))
    shapes["long_fine_hair"] = hair
    lace = np.clip((75-np.sqrt((x-156)**2+(y-96)**2))/2, 0, 1)
    for cx in (114, 150, 186):
        for cy in (62, 98, 134):
            hole = np.sqrt((x-cx)**2+(y-cy)**2)
            lace *= np.clip((hole-9)/2, 0, 1)
    shapes["lace_holes"] = lace
    outer = np.clip((82-np.abs(y-96))/4, 0, 1)*np.clip((120-np.abs(x-160))/4, 0, 1)
    sheet = outer*(.3+.25*(1+np.sin(x/23)*np.cos(y/29)))
    sheet[:, 105:125] = outer[:, 105:125]  # opaque seam provides real foreground evidence
    shapes["translucent_fabric"] = sheet
    shapes["motion_soft_edge"] = np.clip((x-.62*y-60)/34, 0, 1)*np.clip((299-x)/12, 0, 1)
    narrow = np.clip((80-np.abs(y-96))/3, 0, 1)*np.clip((116-np.abs(x-160))/3, 0, 1)
    narrow *= np.clip((np.abs(x-(147+.10*y))-2.2)/1.3, 0, 1)
    shapes["narrow_slit"] = narrow
    shapes["textured_background"] = disk
    cases = []
    for name, alpha in shapes.items():
        alpha = alpha.astype(np.float32)
        alpha[alpha<1e-4], alpha[alpha>1-1e-4] = 0, 1
        f, b = base_f.copy(), base_b.copy()
        if name == "textured_background":
            b += (.045*np.sin(x/3.1)*np.cos(y/4.7))[..., None]*[.4, .7, 1]
            f += (.025*np.sin(x/5.7+y/4.1))[..., None]
        t = _trimap(alpha)
        for space in ("linear", "srgb"):
            mixed = alpha[..., None]*f+(1-alpha[..., None])*b
            rgb = linear_to_srgb(mixed) if space == "linear" else mixed
            # Match the canonical 8-bit source contract; quantization is real evidence loss.
            rgb = np.rint(np.clip(rgb, 0, 1)*255).astype(np.float32)/255
            cases.append(EdgeCase(name+"_"+space, rgb, alpha, t, space))
    # Completely unidentifiable alpha: no solver can infer truth from identical F/B.
    alpha = disk
    cases.append(EdgeCase("identical_colors", np.full((*alpha.shape, 3), .5, np.float32),
                          alpha, _trimap(alpha), "srgb", True))
    # Global median colors differ, but the actual local boundary is identical.
    t = np.zeros((192, 320), np.float32)
    t[:, 148:172], t[:, 172:] = .5, 1
    alpha = np.clip((x-150)/20, 0, 1)
    rgb = np.full((*alpha.shape, 3), .5, np.float32)
    rgb[:, :105] = [.04, .18, .5]
    rgb[:, 215:] = [.6, .15, .03]
    cases.append(EdgeCase("local_same_color_global_different", rgb, alpha, t, "srgb", True))
    # Small nonzero F/B separation plus reproducible sensor/encoding noise.
    # Unlike exact equality this has some evidence, but it is poorly conditioned.
    rng = np.random.default_rng(814)
    alpha = disk
    f = np.array([132, 130, 128], np.float32)/255
    b = np.array([128, 129, 130], np.float32)/255
    rgb = alpha[..., None]*f+(1-alpha[..., None])*b
    rgb += rng.normal(0, .7/255, rgb.shape)
    rgb = np.rint(np.clip(rgb, 0, 1)*255).astype(np.float32)/255
    cases.append(EdgeCase("low_nonzero_contrast_noisy_8bit", rgb, alpha,
                          _trimap(alpha), "srgb", True))
    return cases


def alpha_metrics(prediction, case):
    from scipy.ndimage import label

    def holes(foreground):
        labels, count = label(~foreground)
        border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        return int(count-np.count_nonzero(border))

    u = case.trimap == .5
    error = prediction-case.alpha
    dx = np.diff(prediction, axis=1)-np.diff(case.alpha, axis=1)
    dy = np.diff(prediction, axis=0)-np.diff(case.alpha, axis=0)
    edge_x = u[:, 1:] | u[:, :-1]
    edge_y = u[1:] | u[:-1]
    return {
        "unknown_mae": float(np.abs(error[u]).mean()),
        "unknown_p95": float(np.quantile(np.abs(error[u]), .95)),
        "unknown_max": float(np.abs(error[u]).max()),
        "gradient_mae": float((np.abs(dx[edge_x]).sum()+np.abs(dy[edge_y]).sum())/(edge_x.sum()+edge_y.sum())),
        "binary_threshold_mismatch_pixels": int(np.count_nonzero((prediction>.5)!=(case.alpha>.5))),
        "reference_components_at_0_5": int(label(case.alpha>.5)[1]),
        "predicted_components_at_0_5": int(label(prediction>.5)[1]),
        "reference_enclosed_background_holes_at_0_5": holes(case.alpha>.5),
        "predicted_enclosed_background_holes_at_0_5": holes(prediction>.5),
        "threshold_errors": {str(threshold): {
            "false_foreground_pixels": int(np.count_nonzero((prediction>threshold)&(case.alpha<=threshold))),
            "false_background_pixels": int(np.count_nonzero((prediction<=threshold)&(case.alpha>threshold))),
        } for threshold in (.1, .5, .9)},
        "known_pixels_changed": int(np.count_nonzero(prediction[~u]!=case.trimap[~u])),
        "known_constraints_conflicting_with_truth": int(np.count_nonzero(case.trimap[~u]!=case.alpha[~u])),
    }
