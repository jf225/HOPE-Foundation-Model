# End-to-end test for extract_features.py + feature_dataset.py on synthetic eMotions-style data.
#   python test_extraction.py [path/to/swin_tiny_patch4_window7_224_22k.pth]
# Without a checkpoint argument the Swin weights are random (shapes and alignment are still tested).
import json
import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch
from PIL import Image


new_path = str(Path(__file__).resolve().parent.parent / "data" / "eMotions")
sys.path.insert(0, new_path)
from extract_features import VISUAL_DIM, discover_videos, parse_args, resolve_fps, run, load_swin
from feature_dataset import EmotionFeatureDataset, compute_standardizer, load_record, make_collate
sys.path.remove(new_path)

new_path = str(Path(__file__).resolve().parent.parent / "model_architecture")
sys.path.insert(0, new_path)
from video_embed import VideoEncoder, token_presence
sys.path.remove(new_path)

AUDIO_DIM = 64
# The checkpoint comes from the SWIN_CKPT environment variable, or the first argument when run as a script
# (under pytest sys.argv holds pytest's own arguments, so it is not read there)
CKPT = os.environ.get("SWIN_CKPT") or (sys.argv[1] if __name__ == "__main__" and len(sys.argv) > 1 else None)
 
 
def make_frames(folder, n_frames, fps, w, h, switch_s, seed):
    # Before switch_s: slowly moving smooth gradient. After: high-contrast random checkerboard.
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    board = rng.integers(0, 256, size=(h // 16 + 1, w // 16 + 1, 3), dtype=np.uint8).repeat(16, 0).repeat(16, 1)[:h, :w]
    yy, xx = np.mgrid[0:h, 0:w]
    for i in range(n_frames):
        t = i / fps
        if t < switch_s:
            img = np.stack([128 + 100 * np.sin(2 * np.pi * (xx / w * 2 + t * 0.1 + k / 3)) for k in range(3)], -1)
            img = img.astype(np.uint8)
        else:
            img = np.roll(board, i, axis=1)
        Image.fromarray(img).save(folder / f"{i + 1:06d}.jpg", quality=90)
 
 
def make_mp3(path, segments, sr=44100, seed=0):
    # segments: [(seconds, freq_hz, amplitude)]
    rng = np.random.default_rng(seed)
    parts = []
    for seconds, freq, amp in segments:
        t = np.arange(int(seconds * sr)) / sr
        parts.append(amp * np.sin(2 * np.pi * freq * t) + 0.01 * rng.standard_normal(t.size))
    y = np.concatenate(parts)
    wav = str(path) + ".wav"
    with wave.open(wav, "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(sr)
        f.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", wav, "-codec:a", "libmp3lame", "-b:a", "128k", str(path)], check=True)
    os.remove(wav)
 
 
def cos_dist(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return 1 - (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
 
 
def build_data(root):
    frames, audio = root / "frames", root / "audio"
    audio.mkdir()
    # 101: 30 fps, 6 s, portrait; picture AND sound change at exactly t = 3 s
    make_frames(frames / "101", 180, 30, 270, 480, 3.0, 1)
    make_mp3(audio / "101.mp3", [(3, 440, 0.5), (3, 1500, 0.05)])
    # 102: 25 fps, 4 s, landscape, NO audio file
    make_frames(frames / "102", 100, 25, 480, 270, 99, 2)
    # 103: 30 fps, 5 s of frames but only 2 s of audio -> estimate 75 fps is not a standard rate
    make_frames(frames / "103", 150, 30, 270, 480, 99, 3)
    make_mp3(audio / "103.mp3", [(2, 880, 0.3)])
    # 104: corrupt frame -> must be reported, not crash the run
    (frames / "104").mkdir(); (frames / "104" / "000001.jpg").write_text("not an image")
    # 105: empty folder with a non-image file
    (frames / "105").mkdir(); (frames / "105" / "n_frames").write_text("0")
    return frames, audio
 
 
def test_fps_resolution():
    assert resolve_fps(180, 6.02, {}, "x", 30)[:2] == (30.0, "audio_snapped")           # mp3 padding tolerated
    assert resolve_fps(100, 4.0, {}, "x", 30)[:2] == (25.0, "audio_snapped")
    assert resolve_fps(150, 2.0, {}, "x", 30)[:2] == (30.0, "default_audio_mismatch")    # 75 fps is not believable
    assert resolve_fps(100, None, {}, "x", 30)[:2] == (30.0, "default")
    assert resolve_fps(100, 4.0, {"x": 24.0}, "x", 30)[:2] == (24.0, "json")
    print("fps resolution ok")
 
 
def check_discovery(root, frames, audio):
    flat = discover_videos(frames, audio)
    assert [v["id"] for v in flat] == ["101", "102", "103", "104", "105"] and flat[0]["cls"] is None
    nested = root / "nested"
    (nested / "frames" / "Fear").mkdir(parents=True); (nested / "audio" / "Fear").mkdir(parents=True)
    os.symlink(frames / "101", nested / "frames" / "Fear" / "101")
    os.symlink(audio / "101.mp3", nested / "audio" / "Fear" / "101.mp3")
    got = discover_videos(nested / "frames", nested / "audio")
    assert [(v["id"], v["cls"]) for v in got] == [("101", "Fear")]
    from extract_features import find_audio
    assert find_audio(got[0]).name == "101.mp3"
    parts = [discover_videos(frames, audio)[i::2] for i in range(2)]
    assert sorted(v["id"] for p in parts for v in p) == [v["id"] for v in flat]
    print("discovery ok (flat, class-nested, sharding)")
 
 
def test_checkpoint_matches_timm_hub():
    if CKPT is None:
        return
    import timm
    from extract_features import load_swin
    ours = load_swin(CKPT, torch.device("cpu"))
    try:
        hub = timm.create_model("swin_tiny_patch4_window7_224.ms_in22k", pretrained=True, num_classes=0).eval()
    except Exception as err:
        print(f"hub comparison skipped ({type(err).__name__})")
        return
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        diff = (ours(x) - hub(x)).abs().max().item()
    assert diff < 1e-4, diff
    print(f"checkpoint loads and matches timm's ms_in22k weights (max abs diff {diff:.2e})")
 
 
def main():
    torch.manual_seed(0)
    test_fps_resolution()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        frames, audio = build_data(root)
        check_discovery(root, frames, audio)
        test_checkpoint_matches_timm_hub()
 
        out = root / "feats"
        args = parse_args(["--frames_root", str(frames), "--audio_root", str(audio), "--out_dir", str(out),
                           "--device", "cpu", "--num_workers", "2", "--chunk", "16"] + (["--swin_ckpt", CKPT] if CKPT else []))
        torch.manual_seed(0)
        run(args)
 
        # ---- failures are reported, the good videos still finish ------------------------------------
        errors = [json.loads(l) for l in open(out / "errors.jsonl")]
        assert sorted(e["id"] for e in errors) == ["104", "105"], errors
        manifest = {m["id"]: m for m in map(json.loads, open(out / "manifest.jsonl"))}
        assert sorted(manifest) == ["101", "102", "103"]
        print("errors reported:", {e["id"]: e["error"][:40] for e in errors})
 
        # ---- shapes and timing -----------------------------------------------------------------------
        r1, r2, r3 = (load_record(out, v) for v in ("101", "102", "103"))
        assert r1["visual"].shape == (6, VISUAL_DIM) and r1["audio"].shape == (6, AUDIO_DIM) and r1["motion"].shape == (6,)
        # 102 is really 25 fps but has no audio to infer that from, so it gets the 30 fps default: 100 / 30 = 3.3 s -> 3 steps
        assert r2["visual"].shape == (3, VISUAL_DIM) and r3["visual"].shape == (5, VISUAL_DIM)
        assert manifest["101"]["fps_source"] == "audio_snapped" and manifest["101"]["fps"] == 30.0
        assert manifest["102"]["fps_source"] == "default" and not manifest["102"]["has_audio"]
        assert manifest["103"]["fps_source"] == "default_audio_mismatch" and manifest["103"]["fps_audio_estimate"] > 60
        assert r1["visual"].dtype == np.float16 and np.isfinite(r1["visual"].astype(np.float32)).all()
        print("shapes/fps ok; 101 fps estimate from mp3:", manifest["101"]["fps_audio_estimate"])
 
        # ---- audio / visual alignment: both streams change at t = 3 s = between step 2 and step 3 -----
        vdist = cos_dist(r1["visual"][:-1], r1["visual"][1:])
        adist = np.linalg.norm(r1["audio"][1:].astype(np.float32) - r1["audio"][:-1].astype(np.float32), axis=1)
        print("visual step-to-step distance:", np.round(vdist, 4), " audio:", np.round(adist, 1))
        assert int(np.argmax(vdist)) == 2, "visual change not at the 2->3 boundary"
        assert int(np.argmax(adist)) == 2, "audio change not at the 2->3 boundary"
        # the features come from random Swin weights here, so the visual margin is arbitrary (it was 2x with this timm); audio is real MFCC
        assert vdist[2] > 1.5 * np.delete(vdist, 2).max() and adist[2] > 5 * np.delete(adist, 2).max()
 
        # ---- missing audio is exactly zero; short audio ends cleanly -----------------------------------
        assert (r2["audio"] == 0).all()
        present3 = np.any(r3["audio"] != 0, axis=1)
        assert present3.tolist() == [True, True, False, False, False], present3
        assert np.any(r1["audio"] != 0, axis=1).all()
 
        # ---- fps_json overrides the guess: 102 at its true 25 fps is 4 s -> 4 steps ---------------------
        fps_file = root / "fps.json"
        fps_file.write_text(json.dumps({"102": 25}))
        out2 = root / "feats_json"
        torch.manual_seed(0)    # without a checkpoint every run would otherwise draw new random Swin weights
        run(parse_args(["--frames_root", str(frames), "--audio_root", str(audio), "--out_dir", str(out2), "--device", "cpu",
                        "--num_workers", "2", "--chunk", "16", "--fps_json", str(fps_file)] + (["--swin_ckpt", CKPT] if CKPT else [])))
        assert load_record(out2, "102")["visual"].shape[0] == 4
        assert {m["id"]: m["fps_source"] for m in map(json.loads, open(out2 / "manifest.jsonl"))}["102"] == "json"
        # same frames, same weights, different pooling window only -> 101's features are reproducible run to run
        assert np.allclose(load_record(out2, "101")["visual"].astype(np.float32), r1["visual"].astype(np.float32), atol=2e-2)
        print("fps_json ok; features reproducible across runs")
 
        # ---- resume: a second run does nothing --------------------------------------------------------
        before = sorted(p.name for p in out.glob("*.npz"))
        run(args)
        assert sorted(p.name for p in out.glob("*.npz")) == before and not list(out.glob("*.tmp.npz"))
        print("resume ok")
 
        # ---- dataset + collate + encoder + pretraining losses ---------------------------------------
        ids = ["101", "102", "103"]
        std = compute_standardizer(out, ids, out / "stats.npz")
        stdz = {"visual": std["visual"], "audio": std["audio"]}
        ds = EmotionFeatureDataset(out, ids, labels={"101": 0, "102": 1, "103": 2}, standardizer=stdz)
        item = ds[1]
        assert item["x"].shape == (3, VISUAL_DIM + AUDIO_DIM) and (item["x"][:, VISUAL_DIM:] == 0).all()   # still zero
        assert np.isfinite(item["x"].numpy()).all()
        v_z = torch.cat([ds[i]["x"][:, :VISUAL_DIM] for i in range(3)])
        assert abs(v_z.mean().item()) < 0.1 and 0.5 < v_z.std().item() < 1.5
        batch = make_collate(128, train=False)([ds[i] for i in range(3)])
        x, vl = batch["x"], batch["valid_length"]
        assert x.shape == (3, 6, VISUAL_DIM + AUDIO_DIM) and vl.tolist() == [6, 3, 5] and batch["stats"].shape == (3, 4)
        has_v, has_a = token_presence(x, VISUAL_DIM)
        assert not has_a[1].any() and has_a[0, -6:].all()
        print("dataset/collate ok; stat features:", np.round(batch["stats"][0].numpy(), 3))
 
        D = 64
        try:
            from hope_training import make_pretraining_optimizers, pretrain_step
            from video_models import VideoConfig, build_video_encoder
            from masked_feature_loss import MaskedFeatureLoss
            from feature_contrastive_loss import FeatureContrastiveLoss
        except Exception as err:
            print(f"HOPE integration skipped ({type(err).__name__}: {err})")
        else:
            config = VideoConfig(dim=D, memory_chunk_size=8, cms_intervals=(1, 2), cms_hidden_dims=(64,),
                                 visual_dim=VISUAL_DIM, audio_dim=AUDIO_DIM, max_tokens=128)
            enc = build_video_encoder(config)
            losses = {"masked": MaskedFeatureLoss(VISUAL_DIM, AUDIO_DIM, D), "contrastive": FeatureContrastiveLoss(VISUAL_DIM, AUDIO_DIM, D)}
            main_opt, cms_opt = make_pretraining_optimizers(enc, losses, lr=1e-3, weight_decay=0.0)
            for _ in range(3):
                values = pretrain_step(enc, losses, x, vl, main_opt, cms_opt)      # no weights= in the current repo
            assert all(np.isfinite(float(v)) for v in values.values())
            print("HOPE block pretrain_step on extracted features ok:", {k: round(float(v), 3) for k, v in values.items()})
 
        # visual-only ablation path
        ds_v = EmotionFeatureDataset(out, ids, standardizer=stdz, modalities=("visual",))
        xv = make_collate(128, train=False)([ds_v[i] for i in range(3)])["x"]
        assert xv.shape[-1] == VISUAL_DIM
        VideoEncoder(__import__("torch").nn.Identity(), VISUAL_DIM, 0, D, 128).embed(xv, vl)
        print("visual-only path ok")
    print("ALL PASSED")
 
 
def test_extraction_end_to_end():
    main()
 
 
if __name__ == "__main__":
    main()