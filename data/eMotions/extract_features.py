#!/usr/bin/env python
"""
Turn eMotions-style raw data into per-timestep feature vectors for VideoEncoder.

Input layout (either one works):
    flat:    frames_root/<video_id>/000001.jpg 000002.jpg ...        audio_root/<video_id>.mp3
    classed: frames_root/<class>/<video_id>/000001.jpg ...           audio_root/<class>/<video_id>.mp3

Output, one file per video:  out_dir/<video_id>.npz  with
    visual   (T, 768)  float16   Swin-T pooled features, mean over frames_per_step frames inside each step
    audio    (T, 64)   float16   MFCC-32: [mean(32), std(32)] over the step; all-zero row = no audio in that step
    motion   (T,)      float16   1 - cosine(first, last sampled frame feature in the step)   (0 if 1 frame per step)
    fps, n_frames, step, has_audio
plus out_dir/manifest.jsonl (one json line per video) and out_dir/errors.jsonl.

Visual encoder: the 2D ImageNet-22k Swin-T file the eMotions repo passes as --video_pretrained
(swin_tiny_patch4_window7_224_22k.pth), run FROZEN, per frame. That file is a 2D image checkpoint; Video Swin
inflates it into 3D. Used per frame, the spatial weights are the same ones Video Swin starts from, and the
temporal modelling is left to the HOPE block.

Audio: ffmpeg-decoded mono 44.1 kHz (the paper's rate), librosa.feature.mfcc(n_mfcc=32), library defaults otherwise
(the paper only states "32 coefficients"), then mean and std over each step.

Timing: the frame folder does not record the frame rate, so
    1. fps_json[video_id] if you supply one (best: ffprobe of the raw video),
    2. else n_frames / mp3 duration, accepted only if within 3 % of a standard rate (then snapped to it),
    3. else --default_fps, flagged in the manifest as fps_source = "default" (no audio) or
       "default_audio_mismatch" (the mp3 length does not fit any standard rate, e.g. it is shorter than the video).
    Caveat: if the mp3 is exactly half or double the video length the estimate is still a valid standard rate and
    cannot be told apart. If frame timing matters, pass fps_json from ffprobe.

Usage:
    python extract_features.py --frames_root eMotions_imgs --audio_root eMotions_mp3 --out_dir feats \\
        --swin_ckpt pretrained/swin_tiny_patch4_window7_224_22k.pth --device cuda --num_workers 8
    # several GPUs / jobs:  --shard 0/4 ... --shard 3/4      (re-running skips finished videos)
"""
import argparse
import json
import os
import pickle
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

IMG_EXT = (".jpg", ".jpeg", ".png")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VISUAL_DIM = 768            # Swin-T final stage width
STANDARD_FPS = (12, 15, 20, 24, 25, 30, 48, 50, 60)
MIN_AUDIO_FRAMES = 4        # a step with fewer MFCC frames than this counts as "no audio"


def natural_key(name):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


# ---------------------------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------------------------

def _has_images(directory, probe=16):
    with os.scandir(directory) as it:
        for k, entry in enumerate(it):
            if entry.is_file() and entry.name.lower().endswith(IMG_EXT):
                return True
            if k >= probe:
                break
    return False


def discover_videos(frames_root, audio_root):
    # Lists directories only (not the ~23M frame files), so start-up is fast.
    frames_root = Path(frames_root)
    top = sorted((e for e in os.scandir(frames_root) if e.is_dir()), key=lambda e: natural_key(e.name))
    if not top:
        raise FileNotFoundError(f"no video folders under {frames_root}")
    nested = not _has_images(top[0].path)

    videos = []
    if not nested:
        for e in top:
            videos.append({"id": e.name, "cls": None, "frames_dir": e.path})
    else:
        for c in top:
            subdirs = sorted((e for e in os.scandir(c.path) if e.is_dir()), key=lambda e: natural_key(e.name))
            for e in subdirs:
                videos.append({"id": e.name, "cls": c.name, "frames_dir": e.path})

    ids = [v["id"] for v in videos]
    if len(set(ids)) != len(ids):
        raise ValueError("video ids are not unique across class folders; outputs are keyed by id alone")
    for v in videos:
        v["audio_root"] = str(audio_root)
    return videos


def find_audio(video):
    root = Path(video["audio_root"])
    candidates = [root / f"{video['id']}.mp3"]
    if video["cls"] is not None:
        candidates.insert(0, root / video["cls"] / f"{video['id']}.mp3")
    for c in candidates:
        if c.is_file():
            return c
    return None


# ---------------------------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------------------------

def decode_audio(path, sr):
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32)


def audio_step_features(y, sr, num_steps, step, n_mfcc, hop=512):
    # (T, 2 * n_mfcc): mean and std of each MFCC over the frames whose centre falls inside the step.
    import librosa

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=hop)        # (n_mfcc, frames)
    centres = np.arange(mfcc.shape[1]) * hop / sr
    bounds = np.searchsorted(centres, np.arange(num_steps + 1) * step)
    out = np.zeros((num_steps, 2 * n_mfcc), dtype=np.float32)
    for t in range(num_steps):
        seg = mfcc[:, bounds[t]:bounds[t + 1]]
        if seg.shape[1] >= MIN_AUDIO_FRAMES:                                      # else leave zeros = missing
            out[t, :n_mfcc] = seg.mean(axis=1)
            out[t, n_mfcc:] = seg.std(axis=1)
    return out


# ---------------------------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------------------------

def load_frame(path, size, fit):
    mean_colour = tuple(int(round(255 * m)) for m in IMAGENET_MEAN)
    with Image.open(path) as im:
        im.draft("RGB", (size, size))        # JPEG decodes at a reduced scale (never below size in either dimension)
        im = im.convert("RGB")
        w, h = im.size
        if fit == "squash":
            return np.asarray(im.resize((size, size), Image.BICUBIC))
        if fit == "crop":                    # short side -> size, centre crop (loses the top/bottom of portrait video)
            scale = size / min(w, h)
            im = im.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BICUBIC)
            left, top = (im.width - size) // 2, (im.height - size) // 2
            return np.asarray(im.crop((left, top, left + size, top + size)))
        scale = size / max(w, h)             # "pad": long side -> size, letterbox with the ImageNet mean colour
        im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)
        canvas = Image.new("RGB", (size, size), mean_colour)
        canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
        return np.asarray(canvas)


def resolve_fps(n_frames, audio_duration, fps_table, video_id, default_fps):
    # Returns (fps, source, audio_estimate). The audio estimate assumes the mp3 spans the whole video; it is only
    # trusted when it lands within 3 % of a standard frame rate. Anything else (e.g. an mp3 much shorter than the
    # video gives a huge fps) falls back to the default and is flagged, so review fps_source in the manifest.
    estimate = None
    if audio_duration is not None and audio_duration > 0.5:
        estimate = n_frames / audio_duration
    if video_id in fps_table:
        return float(fps_table[video_id]), "json", estimate
    if estimate is not None:
        nearest = min(STANDARD_FPS, key=lambda f: abs(f - estimate))
        if abs(estimate - nearest) / nearest <= 0.03:
            return float(nearest), "audio_snapped", estimate
        return float(default_fps), "default_audio_mismatch", estimate
    return float(default_fps), "default", estimate


class VideoJobs(Dataset):
    # One item per video: the sampled frames (uint8) and the audio step features. Runs in DataLoader workers.
    def __init__(self, videos, cfg, fps_table):
        self.videos, self.cfg, self.fps_table = videos, cfg, fps_table

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, i):
        video = self.videos[i]
        try:
            return self._load(video)
        except Exception as err:   # one bad video must not stop a 28k-video run
            return {"id": video["id"], "error": f"{type(err).__name__}: {err}"}

    def _load(self, video):
        cfg = self.cfg
        names = sorted((n for n in os.listdir(video["frames_dir"]) if n.lower().endswith(IMG_EXT)), key=natural_key)
        n_frames = len(names)
        if n_frames == 0:
            raise ValueError("no frames")

        y, audio_path, audio_error = None, find_audio(video), None
        if audio_path is not None:
            try:
                y = decode_audio(audio_path, cfg.sr)
                if y.size < 2048:
                    y = None
            except subprocess.CalledProcessError as err:
                audio_error = (err.stderr or b"").decode(errors="replace")[:200]
        duration_audio = None if y is None else y.size / cfg.sr

        fps, fps_source, fps_estimate = resolve_fps(n_frames, duration_audio, self.fps_table, video["id"], cfg.default_fps)
        duration = n_frames / fps
        num_steps = max(1, int(round(duration / cfg.step)))

        # K evenly spaced sample times inside each step -> frame indices
        k = cfg.frames_per_step
        t0 = np.arange(num_steps) * cfg.step
        t1 = np.minimum(t0 + cfg.step, duration)
        times = t0[:, None] + (np.arange(k)[None, :] + 0.5) / k * (t1 - t0)[:, None]
        index = np.clip(np.floor(times * fps).astype(np.int64), 0, n_frames - 1)       # (T, K)
        unique, inverse = np.unique(index.ravel(), return_inverse=True)

        frames = np.stack([load_frame(os.path.join(video["frames_dir"], names[j]), cfg.size, cfg.fit) for j in unique])

        if y is not None:
            audio = audio_step_features(y, cfg.sr, num_steps, cfg.step, cfg.n_mfcc)
        else:
            audio = np.zeros((num_steps, 2 * cfg.n_mfcc), dtype=np.float32)

        return {
            "id": video["id"], "cls": video["cls"] or "",
            "frames": torch.from_numpy(frames), "inverse": torch.from_numpy(inverse.reshape(num_steps, k)),
            "audio": torch.from_numpy(audio),
            "fps": fps, "fps_source": fps_source, "fps_estimate": -1.0 if fps_estimate is None else float(fps_estimate),
            "n_frames": n_frames, "duration": duration,
            "has_audio": bool(y is not None), "audio_error": audio_error or "",
        }


# ---------------------------------------------------------------------------------------------
# Visual model
# ---------------------------------------------------------------------------------------------

def load_swin(ckpt, device, unsafe=False):
    import timm
    from timm.models.swin_transformer import checkpoint_filter_fn

    model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=0)
    if ckpt:
        try:
            raw = torch.load(ckpt, map_location="cpu", weights_only=not unsafe)
        except pickle.UnpicklingError as err:
            raise RuntimeError(f"{ckpt} holds more than tensors; if you trust the file, pass --unsafe_load") from err
        state = checkpoint_filter_fn(raw, model)            # maps the original Swin repo key names to timm's
        state = {k: v for k, v in state.items() if not k.startswith("head")}     # drop the 21k-class classifier
        result = model.load_state_dict(state, strict=False)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(f"checkpoint does not match the model: missing={result.missing_keys[:5]} "
                               f"unexpected={result.unexpected_keys[:5]}")
    else:
        print("WARNING: no --swin_ckpt, features come from RANDOM weights", file=sys.stderr)
    return model.eval().to(device)


@torch.no_grad()
def encode_frames(model, frames_u8, device, chunk, amp):
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    outputs = []
    for s in range(0, frames_u8.shape[0], chunk):
        x = frames_u8[s:s + chunk].to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
        x = (x - mean) / std
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            f = model(x)
        outputs.append(f.float().cpu())
    return torch.cat(outputs)


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames_root", required=True)
    p.add_argument("--audio_root", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--swin_ckpt", default=None, help="swin_tiny_patch4_window7_224_22k.pth")
    p.add_argument("--unsafe_load", action="store_true", help="torch.load with weights_only=False (trusted files only)")
    p.add_argument("--step", type=float, default=1.0, help="seconds per timestep")
    p.add_argument("--frames_per_step", type=int, default=3)
    p.add_argument("--fit", choices=["pad", "crop", "squash"], default="pad")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--sr", type=int, default=44100)
    p.add_argument("--n_mfcc", type=int, default=32)
    p.add_argument("--default_fps", type=float, default=30.0)
    p.add_argument("--fps_json", default=None, help='{"video_id": fps, ...}')
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--chunk", type=int, default=128, help="frames per Swin forward pass")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--shard", default="0/1", help="i/n: process every n-th video starting at i")
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args(argv)


def worker_init(_):
    torch.set_num_threads(1)


def run(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    fps_table = json.load(open(args.fps_json)) if args.fps_json else {}

    videos = discover_videos(args.frames_root, args.audio_root)
    shard_i, shard_n = (int(t) for t in args.shard.split("/"))
    videos = videos[shard_i::shard_n]
    if args.limit:
        videos = videos[:args.limit]
    todo = [v for v in videos if not (out_dir / f"{v['id']}.npz").exists()]      # resumable
    print(f"{len(videos)} videos in this shard, {len(todo)} to do", flush=True)
    if not todo:
        return

    model = load_swin(args.swin_ckpt, device, args.unsafe_load)
    amp = device.type == "cuda"
    loader = DataLoader(VideoJobs(todo, args, fps_table), batch_size=None, shuffle=False, num_workers=args.num_workers,
                        worker_init_fn=worker_init, prefetch_factor=2 if args.num_workers > 0 else None)

    tag = f".{shard_i}" if shard_n > 1 else ""
    start, done = time.time(), 0
    with open(out_dir / f"manifest{tag}.jsonl", "a") as manifest, open(out_dir / f"errors{tag}.jsonl", "a") as errors:
        for item in loader:
            if "error" in item:
                errors.write(json.dumps({"id": item["id"], "error": item["error"]}) + "\n"); errors.flush()
                continue
            feats = encode_frames(model, item["frames"], device, args.chunk, amp)        # (U, 768)
            per_frame = feats[item["inverse"]]                                            # (T, K, 768)
            visual = per_frame.mean(dim=1)
            if per_frame.shape[1] >= 2:
                motion = 1.0 - torch.nn.functional.cosine_similarity(per_frame[:, 0], per_frame[:, -1], dim=-1)
            else:
                motion = torch.zeros(visual.shape[0])

            tmp = out_dir / f"{item['id']}.tmp.npz"
            np.savez(tmp, visual=visual.numpy().astype(np.float16), audio=item["audio"].numpy().astype(np.float16),
                     motion=motion.numpy().astype(np.float16), fps=np.float32(item["fps"]),
                     n_frames=np.int64(item["n_frames"]), step=np.float32(args.step), has_audio=np.bool_(item["has_audio"]))
            os.replace(tmp, out_dir / f"{item['id']}.npz")

            manifest.write(json.dumps({
                "id": item["id"], "class": item["cls"] or None, "steps": int(visual.shape[0]), "fps": item["fps"],
                "fps_source": item["fps_source"],
                "fps_audio_estimate": None if item["fps_estimate"] < 0 else round(item["fps_estimate"], 3),
                "n_frames": int(item["n_frames"]), "duration": item["duration"],
                "has_audio": item["has_audio"], "audio_error": item["audio_error"] or None}) + "\n")
            manifest.flush()
            done += 1
            if done % 50 == 0:
                print(f"{done}/{len(todo)}  {done / (time.time() - start):.2f} videos/s", flush=True)
    print(f"done: {done} videos, see {out_dir}/errors{tag}.jsonl for failures", flush=True)


if __name__ == "__main__":
    run(parse_args())
