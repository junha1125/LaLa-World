"""Frame references in the JSONL records. A "frames" entry is one of

  <image path>                   a JPEG / PNG file
  <video path>#<i>               frame i of an mp4 (decoded frames counted from 0; constant frame rate from pts 0)
  <tar path>#<offset>+<size>     the bytes of a JPEG stored as a tar member

Relative paths are resolved against the data root, the directory that holds jsonl/ (data_root)."""

import io
import os

import numpy as np
from PIL import Image


def data_root(jsonl_path):
    d = os.path.dirname(os.path.abspath(jsonl_path))
    while os.path.basename(d) not in ("jsonl", ""):
        d = os.path.dirname(d)
    return os.path.dirname(d) if os.path.basename(d) == "jsonl" else os.path.dirname(os.path.abspath(jsonl_path))


def split_ref(ref):
    """-> (path, locator): None for an image file, int for a video frame, (offset, size) for a tar member."""
    path, sep, loc = ref.rpartition("#")
    if not sep:
        return ref, None
    if "+" in loc:
        off, size = loc.split("+")
        return path, (int(off), int(size))
    return path, int(loc)


def resolve(ref, root):
    return ref if os.path.isabs(ref) or not root else os.path.join(root, ref)


def load_frames(refs, root=""):
    """PIL RGB images for the refs of one sample; each video / tar is opened once."""
    groups = {}
    for k, ref in enumerate(refs):
        path, loc = split_ref(ref)
        groups.setdefault(path, []).append((k, loc))
    out = [None] * len(refs)
    for path, items in groups.items():
        full = resolve(path, root)
        locs = [loc for _, loc in items]
        if locs[0] is None:
            imgs = [Image.open(full).convert("RGB")] * len(items)
        elif isinstance(locs[0], tuple):
            imgs = _read_tar_members(full, locs)
        else:
            imgs = _decode_video(full, locs)
        for (k, _), img in zip(items, imgs):
            out[k] = img
    return out


def load_frame(ref, root=""):
    return load_frames([ref], root)[0]


def _read_tar_members(path, locs):
    out = []
    with open(path, "rb") as f:
        for off, size in locs:
            f.seek(off)
            out.append(Image.open(io.BytesIO(f.read(size))).convert("RGB"))
    return out


def _decode_video(path, idxs):
    import av

    want, got = sorted(set(idxs)), {}
    with av.open(path) as c:
        s = c.streams.video[0]
        s.thread_count = 1  # libdav1d otherwise starts a thread per core
        if not s.average_rate:
            raise ValueError(f"{path}: no constant frame rate")
        ticks = round(1 / (s.time_base * s.average_rate))
        c.seek(want[0] * ticks, stream=s, backward=True, any_frame=False)
        for fr in c.decode(s):
            i = fr.pts // ticks
            if i in want and i not in got:
                got[i] = _to_image(fr)
            if i >= want[-1]:
                break
    if len(got) < len(want):
        raise ValueError(f"{path}: frames {[i for i in want if i not in got]} not decoded")
    return [got[i] for i in idxs]


def _to_image(fr):
    """RGB PIL image of a decoded frame. yuv420p (every video here) is converted in numpy with the 16-bit fixed-point
    arithmetic of swscale's x86 path (libswscale/x86/yuv_2_rgb.asm, limited range, ITU-R 601), bit-identical to
    swscale but without its process-wide thread pool, which deadlocks DataLoader workers forked after a conversion
    in the parent process. Other formats go through swscale."""
    if fr.format.name != "yuv420p" or fr.colorspace not in (2, 5, 6) or fr.color_range == 2:
        return fr.to_image()
    y, u, v = (
        np.frombuffer(p, np.uint8).reshape(p.height, p.line_size)[:, : p.width].astype(np.int32) for p in fr.planes
    )
    u, v = (np.repeat(np.repeat(x, 2, axis=0), 2, axis=1)[: fr.height, : fr.width] for x in (u, v))
    yp = (((y << 3) - 128) * 9539) >> 16
    u, v = (u << 3) - 1024, (v << 3) - 1024
    cr, cg, cb = (v * 13075) >> 16, ((u * -3209) >> 16) + ((v * -6660) >> 16), (u * 16525) >> 16
    rgb = np.stack([np.clip(yp + cr, 0, 255), np.clip(yp + cg, 0, 255), np.clip(yp + cb, 0, 255)], axis=-1)
    return Image.fromarray(rgb.astype(np.uint8))
