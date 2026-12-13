"""Estimate rigid slice corrections using intersections of independent native stacks.

Both intersecting profiles are low-pass filtered to the common nominal PSF.
Reserve complete intersection lines while estimating a pose for each slice.
Output transforms map registered acquisition coordinates into the fitted frame.
"""

import itertools
import json
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from utils.acquisition import slice_profile_factor, usable_slices


def rotate(v, r):
    """Rotate vectors by axis-angle parameters in radians."""
    # Rodrigues with a smooth limit at zero.
    angle = torch.linalg.vector_norm(r, dim=-1, keepdim=True)
    cross = torch.cross(r, v, dim=-1)
    return (
        v
        + torch.sinc(angle / np.pi) * cross
        + 0.5 * torch.sinc(angle / (2 * np.pi)).square() * torch.cross(r, cross, dim=-1)
    )


class Intersections:
    """Compare signals where slices from different stacks meet in world space."""

    def __init__(self, case, profile_factor, device="cpu"):
        def tensor(a):
            return torch.as_tensor(np.array(a), dtype=torch.float32, device=device)

        cuda = device != "cpu"
        if cuda:
            from .cuda_ops import full_precision, gaussian_filter as cuda_blur, percentile
            full_precision()
        manifest = json.loads((case / "manifest.json").read_text())
        self.stacks = []
        for st in manifest["stacks"]:
            im = nib.load(case / st["path"])
            axis = np.argmax(nib.affines.voxel_sizes(im.affine))
            # Keep the in-plane dimensions first for profile filtering and sampling.
            axes = [i for i in range(3) if i != axis] + [axis]
            vol = im.get_fdata(dtype="f").transpose(axes)
            used = usable_slices(vol, 2, st.get("usable_slices"))
            mask = np.zeros(vol.shape[2], dtype=bool)
            mask[used] = True
            dirs = im.affine[:3, axes]
            spacing = np.linalg.norm(dirs, axis=0)
            mid = (np.array(vol.shape[:2]) - 1) / 2
            centre = im.affine[:3, 3] + dirs[:, :2] @ mid
            pivots = centre + np.arange(vol.shape[2])[:, None] * dirs[:, 2]
            if cuda:
                vol = tensor(vol)
                signal = (vol > 0) & torch.as_tensor(mask, device=device)
                vol /= percentile(vol[signal], 98).clamp_min(1e-6).float()
            else:
                signal = (vol > 0) & mask
                vol /= max(np.percentile(vol[signal], 98), 1e-6)
            self.stacks.append(
                dict(
                    name=st["path"],
                    vol=vol,
                    basis=(dirs / spacing).T.astype(np.float32),
                    sp=spacing,
                    profile_factor=slice_profile_factor(st, profile_factor),
                    used=torch.as_tensor(mask, device=device),
                    mid=tensor(mid),
                    p=tensor(pivots),
                )
            )
        self.params = [
            torch.nn.Parameter(torch.zeros(len(s["p"]), 6, device=device)) for s in self.stacks
        ]
        self.origin = (
            tensor(manifest["grid"]["affine"])[:3, :3]
            @ tensor((np.array(manifest["grid"]["shape"]) - 1) / 2)
            + tensor(manifest["grid"]["affine"])[:3, 3]
        )
        self.profiles = {}
        for i, j in itertools.permutations(range(len(self.stacks)), 2):
            s, t = self.stacks[i], self.stacks[j]
            normal = t["basis"][2]
            sig = (
                abs(s["basis"][:2] @ normal)
                * t["sp"][2]
                * t["profile_factor"]
                / 2.35482
                / s["sp"][:2]
            )
            if cuda:
                img = cuda_blur(s["vol"], [*sig, 0])
                self.profiles[i, j] = img.permute(2, 0, 1).contiguous()[:, None]
            else:
                img = gaussian_filter(s["vol"], [*sig, 0])
                self.profiles[i, j] = tensor(img.transpose(2, 0, 1).copy())[:, None]
        for s in self.stacks:
            s["basis"] = tensor(s["basis"])
            s["scale"] = s["mid"] * tensor(s["sp"][:2])
        self.line_samples = torch.arange(-105, 106, 1.5, device=device)[None, None, :, None]
        self.lines = {}
        rng = np.random.default_rng(12)
        for i, j in itertools.combinations(range(len(self.stacks)), 2):
            si, sj = np.indices((len(self.params[i]), len(self.params[j])))
            # All points on a line go into either the fit or its held-out check.
            hold = rng.random(si.shape) < 0.2
            self.lines[i, j] = tuple(torch.as_tensor(a, device=device) for a in (si, sj, hold))

    def geometry(self, i):
        """Return the corrected world-space centre and basis of each slice."""
        s, p = self.stacks[i], self.params[i]
        rot = p[:, 3:] * 0.01
        basis = rotate(
            s["basis"][None].expand(len(p), 3, 3), rot[:, None].expand(-1, 3, -1)
        )
        return s["p"] + p[:, :3], basis

    def comparisons(self):
        """Yield matched intersection profiles and their validity."""
        for (i, j), (si, sj, hold) in self.lines.items():
            pi, bi = self.geometry(i)
            pj, bj = self.geometry(j)
            n, m = bi[si, 2], bj[sj, 2]
            u = (n * m).sum(-1)
            a = ((pi[si] - self.origin) * n).sum(-1)
            b = ((pj[sj] - self.origin) * m).sum(-1)
            centre = (
                self.origin
                + ((a - u * b) / (1 - u * u))[..., None] * n
                + ((b - u * a) / (1 - u * u))[..., None] * m
            )
            direction = F.normalize(torch.cross(n, m, dim=-1), dim=-1)
            xyz = (
                centre[:, :, None]
                + direction[:, :, None]
                * self.line_samples
            )
            signals = []
            for k, l, piv, basis, sidx in [(i, j, pi, bi, si), (j, i, pj, bj, sj)]:
                s = self.stacks[k]
                pos = xyz - piv[sidx][:, :, None]
                grid = torch.stack(
                    [
                        (pos * basis[sidx, d][:, :, None]).sum(-1)
                        / s["scale"][d]
                        for d in (1, 0)
                    ],
                    -1,
                )
                if k == j:
                    grid = grid.transpose(0, 1)
                v = F.grid_sample(self.profiles[k, l], grid, align_corners=True)[:, 0]
                signals.append(v if k == i else v.transpose(0, 1))
            x, y = signals
            used = self.stacks[i]["used"][si] & self.stacks[j]["used"][sj]
            valid = ((x > 0.06) & (y > 0.06)) & used[:, :, None]
            # Remove the slow bias along a line before comparing structure.
            r = x - y
            smooth = F.avg_pool1d(
                r.reshape(-1, 1, r.shape[-1]), 15, 1, 7, count_include_pad=False
            ).reshape_as(r)
            diff = r - 0.85 * smooth
            yield i, j, hold, torch.sqrt(diff.square() + 0.03**2), valid

    def objective(self, held):
        """Measure intensity agreement along the current intersections."""
        total = 0.0
        for _, _, hold, error, valid in self.comparisons():
            valid = valid & (hold if held else ~hold)[:, :, None]
            total += (error * valid).sum() / valid.sum().clamp_min(1)
        return total

    def held_out_by_slice(self):
        """Summarize held-out disagreement and overlap for each native plane."""
        sums = [p.new_zeros(len(p)) for p in self.params]
        points = [torch.zeros(len(p), dtype=torch.int64, device=p.device) for p in self.params]
        lines = [count.clone() for count in points]
        for i, j, hold, error, valid in self.comparisons():
            valid = valid & hold[:, :, None]
            count = valid.sum(-1)
            total = (error * valid).sum(-1)
            for stack, axis in ((i, 1), (j, 0)):
                sums[stack] += total.sum(axis)
                points[stack] += count.sum(axis)
                lines[stack] += (count > 0).sum(axis)
        result = {}
        for stack, total, count, line_count in zip(self.stacks, sums, points, lines):
            result[stack["name"]] = [
                dict(error=s / n if n >= 32 and l >= 2 else None, samples=n, lines=l)
                for s, n, l in zip(total.tolist(), count.tolist(), line_count.tolist())
            ]
        return result

    def transforms(self):
        """Return one native-world to common-world affine per acquired slice."""
        result = {}
        for i, s in enumerate(self.stacks):
            p, b = self.geometry(i)
            rot = b.transpose(-2, -1) @ s["basis"]
            t = p - (rot @ s["p"][:, :, None]).squeeze(-1)
            mat = torch.eye(4, device=p.device, dtype=p.dtype).repeat(len(p), 1, 1)
            mat[:, :3, :3] = rot
            mat[:, :3, 3] = t
            result[s["name"]] = mat.detach().cpu().tolist()
        return result


def estimate_slice_poses(settings):
    """Fit per-slice rigid corrections and save the transforms as JSON."""
    torch.set_num_threads(4)
    model = Intersections(
        settings.case, settings.profile_factor, getattr(settings, "device", "cpu")
    )
    with torch.no_grad():
        before = float(model.objective(True))
    opt = torch.optim.Adam(model.params, lr=settings.lr)
    for _ in range(settings.steps):
        opt.zero_grad()
        reg = sum(p.square().mean() for p in model.params) * settings.pose_penalty
        loss = model.objective(False) + reg
        loss.backward()
        opt.step()
    with torch.no_grad():
        after = float(model.objective(True))
        quality = model.held_out_by_slice() if getattr(settings, "report_slice_qc", False) else None
        print(
            "held-out intersection discrepancy",
            before,
            after,
            "median translations mm",
            [p[:, :3].norm(dim=1).median().item() for p in model.params],
            flush=True,
        )
    settings.out.parent.mkdir(exist_ok=True, parents=True)
    result = dict(held_before=before, held_after=after, transforms=model.transforms())
    if quality is not None:
        result["held_out_by_slice"] = quality
    settings.out.write_text(json.dumps(result))
