"""Generic character-agnostic RVC v2 song inference pipeline (METHODOLOGY §7 / §11.4).

Reads dry vocal source(s) from a song folder (e.g. cloud-mounted Drive), runs
per-segment checkpoint inference on GPU with local scratch caching, assembles via
median-magnitude STFT ensemble, applies optional phrase-end breath attenuation,
and writes finished vocal track(s) to the song's output folder.

Configuration comes strictly from CLI arguments or a gitignored `.env` file
(see `../local.env.example`); no host-specific paths are hardcoded here.

Examples:
    python tools/infer_song.py --list-voices
    python tools/infer_song.py --song winter_song --input male_dry.wav \\
        --voices otoya_tsukasa_mix,cecil_ai_mix,camus_toya20
    python tools/infer_song.py --input /path/to/src.wav --output-dir /path/to/out \\
        --voices honoka --f0-up-key 0
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import shutil
import sys
import warnings
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import scipy.interpolate
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET_SR = 40000
N_FFT = 2048
HOP = 512
PROTECT = 0.33


@dataclasses.dataclass(frozen=True)
class VoiceSpec:
    name: str
    models_rel: str
    index_rel: str
    exp_name: str
    fallback_filelist_lines: int
    ep_min: int
    ep_max: int
    index_rate: float
    breath_duck_db: Optional[float]  # None = keep breaths; -99.0 = mute


VOICES: dict[str, VoiceSpec] = {
    "honoka": VoiceSpec(
        name="honoka",
        models_rel="characters/honoka/models_v2_titan",
        index_rel="characters/honoka/models_v2/flat_full_src_feat.index",
        exp_name="honoka_v2",
        fallback_filelist_lines=2946,
        ep_min=95,
        ep_max=205,
        index_rate=0.50,
        breath_duck_db=-99.0,
    ),
    "kotori": VoiceSpec(
        name="kotori",
        models_rel="characters/kotori/models_v2",
        index_rel="characters/kotori/models_v2/flat_full_src_feat.index",
        exp_name="kotori_v2",
        fallback_filelist_lines=2963,
        ep_min=95,
        ep_max=185,
        index_rate=0.50,
        breath_duck_db=-99.0,
    ),
    "umi": VoiceSpec(
        name="umi",
        models_rel="characters/umi/models_v2",
        index_rel="characters/umi/models_v2/flat_full_src_feat.index",
        exp_name="umi_v2",
        fallback_filelist_lines=2945,
        ep_min=95,
        ep_max=205,
        index_rate=0.50,
        breath_duck_db=-99.0,
    ),
    "otoya_tsukasa_mix": VoiceSpec(
        name="otoya_tsukasa_mix",
        models_rel="characters/otoya_tsukasa_mix/models_v2",
        index_rel="characters/otoya_tsukasa_mix/models_v2/flat_full_src_feat.index",
        exp_name="otoya_tsukasa_mix_v2",
        fallback_filelist_lines=2086,
        ep_min=95,
        ep_max=205,
        index_rate=0.75,
        breath_duck_db=None,
    ),
    "cecil_ai_mix": VoiceSpec(
        name="cecil_ai_mix",
        models_rel="characters/cecil_ai_mix/models_v2",
        index_rel="characters/cecil_ai_mix/models_v2/flat_full_src_feat.index",
        exp_name="cecil_ai_mix_v2",
        fallback_filelist_lines=1534,
        ep_min=95,
        ep_max=205,
        index_rate=0.75,
        breath_duck_db=None,
    ),
    "camus_toya20": VoiceSpec(
        name="camus_toya20",
        models_rel="characters/camus_toya20/models_v2",
        index_rel="characters/camus_toya20/models_v2/flat_full_src_feat.index",
        exp_name="camus_toya20_v2",
        fallback_filelist_lines=714,
        ep_min=95,
        ep_max=205,
        index_rate=0.75,
        breath_duck_db=None,
    ),
}


def load_repo_env() -> None:
    env_file = REPO_ROOT / ".env"
    if not env_file.is_file():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def steps_per_epoch(rvc_dir: Path, spec: VoiceSpec) -> int:
    fl = rvc_dir / "logs" / spec.exp_name / "filelist.txt"
    lines = len(fl.read_text(encoding="utf-8").splitlines()) if fl.is_file() else spec.fallback_filelist_lines
    return int(np.ceil(lines / 16))


def select_checkpoints(workspace: Path, rvc_dir: Path, spec: VoiceSpec) -> list[tuple[int, Path]]:
    models_dir = workspace / spec.models_rel
    cks = sorted(models_dir.glob("G_*_infer.pth"), key=lambda p: int(p.stem.split("_")[1]))
    if not cks:
        return []
    # Checkpoints are saved every 20 epochs (-se 20), so the smallest snapshot step
    # (or step GCD across snapshots) divided by 20 gives the exact steps-per-epoch
    # including BucketSampler padding, without depending on logs/<exp>/filelist.txt.
    steps = [int(p.stem.split("_")[1]) for p in cks]
    step_gcd = int(np.gcd.reduce(steps))
    spe = (step_gcd // 20) if step_gcd >= 20 else steps_per_epoch(rvc_dir, spec)
    selected: list[tuple[int, Path]] = []
    for ck, step in zip(cks, steps):
        ep = round(step / spe)
        if spec.ep_min <= ep <= spec.ep_max:
            selected.append((ep, ck))
    return selected


def declip_and_headroom(y: np.ndarray, sr: int) -> np.ndarray:
    """Repair short flat-top clipping (<1ms) and ensure -3 dBFS headroom (METHODOLOGY §11.4)."""
    pk = float(np.max(np.abs(y)))
    ceil_thr = max(0.999, 0.999 * pk)
    clipped = np.abs(y) >= ceil_thr
    if pk >= 0.999 and np.any(clipped):
        max_run = max(1, int(0.001 * sr))
        y = y.copy()
        idx = np.flatnonzero(clipped)
        splits = np.where(np.diff(idx) > 1)[0] + 1
        for run in np.split(idx, splits):
            if 0 < len(run) <= max_run and run[0] >= 2 and run[-1] + 2 < len(y):
                ctx = np.r_[run[0] - 2, run[0] - 1, run[-1] + 1, run[-1] + 2]
                cs = scipy.interpolate.CubicSpline(ctx, y[ctx])
                y[run] = cs(run)
        pk = float(np.max(np.abs(y)))
    target_pk = 10 ** (-3.0 / 20.0)
    if pk > target_pk:
        y = y * (target_pk / pk)
    return y


def split_segments(
    y: np.ndarray, sr: int, min_dur: float = 0.5, merge_gap: float = 3.0, edge_margin: float = 0.25
) -> list[tuple[int, int]]:
    """Split on silence (phrases >= min_dur) and expand into adjacent silence by edge_margin.

    Expanding [s, e] by 0.25s into surrounding room silence prevents clipping soft
    unvoiced consonant attacks/decays below -35 dB and ensures RVC's internal
    reflect-padding mirrors silence rather than phrase edges.
    """
    iv = librosa.effects.split(y, top_db=35, frame_length=N_FFT, hop_length=HOP)
    merged: list[tuple[int, int]] = []
    mg = int(merge_gap * sr)
    for s, e in iv:
        if merged and s - merged[-1][1] < mg:
            merged[-1] = (merged[-1][0], int(e))
        else:
            merged.append((int(s), int(e)))
    kept = [(s, e) for s, e in merged if (e - s) / sr >= min_dur]
    margin = int(edge_margin * sr)
    expanded: list[tuple[int, int]] = []
    for i, (s, e) in enumerate(kept):
        lo = 0 if i == 0 else (kept[i - 1][1] + s) // 2
        hi = len(y) if i + 1 == len(kept) else (e + kept[i + 1][0]) // 2
        expanded.append((max(lo, s - margin), min(hi, e + margin)))
    return expanded


def breath_regions(src: np.ndarray, sr: int) -> list[tuple[int, int]]:
    rms = librosa.feature.rms(y=src, frame_length=N_FFT, hop_length=HOP)[0]
    db = 20 * np.log10(rms + 1e-10)
    loud = np.percentile(db, 90)
    f0, _, _ = librosa.pyin(
        src.astype(np.float32), fmin=200, fmax=1100, sr=sr, frame_length=N_FFT, hop_length=HOP
    )
    voiced = np.isfinite(f0)
    n = min(len(db), len(voiced))
    mask = (db[:n] > loud - 45) & (db[:n] < loud - 12) & (~voiced[:n])
    regions: list[tuple[int, int]] = []
    cur: Optional[int] = None
    for i, b in enumerate(mask):
        if b and cur is None:
            cur = i
        elif not b and cur is not None:
            if (i - cur) * HOP / sr >= 0.12:
                regions.append((cur * HOP, i * HOP))
            cur = None
    if cur is not None:
        regions.append((cur * HOP, n * HOP))
    return regions


def apply_breath_duck(y: np.ndarray, src: np.ndarray, sr: int, duck_db: float) -> np.ndarray:
    n = min(len(y), len(src))
    out = y.copy()
    g = 10 ** (duck_db / 20.0)
    fade = int(0.02 * sr)
    for s0, e0 in breath_regions(src[:n], sr):
        e0 = min(e0, n)
        if e0 - s0 <= 2 * fade:
            continue
        env = np.full(e0 - s0, g)
        t = np.linspace(0, np.pi / 2, fade)
        env[:fade] = 1 - (1 - g) * np.sin(t) ** 2
        env[-fade:] = 1 - (1 - g) * np.cos(t) ** 2
        out[s0:e0] *= env
    return out


def init_rvc(rvc_dir: Path):
    sys.path.insert(0, str(rvc_dir))
    os.chdir(str(rvc_dir))
    for k, v in dict(
        weight_root="assets/weights",
        index_root="logs",
        rmvpe_root="assets/rmvpe",
        weight_uvr5_root="assets/uvr5_weights",
    ).items():
        os.environ[k] = str(rvc_dir / v)
    from dotenv import load_dotenv

    load_dotenv(override=True)
    from configs.config import Config
    from infer.modules.vc.modules import VC
    import faiss
    import torch

    # Cache FAISS index in RAM per path so vc_single does not re-read ~1GB from disk
    # on every (checkpoint x segment) call.
    _orig_read_index = faiss.read_index
    _index_cache: dict[str, object] = {}

    def _cached_read_index(path: str):
        if path not in _index_cache:
            _index_cache.clear()
            _index_cache[path] = _orig_read_index(path)
        return _index_cache[path]

    faiss.read_index = _cached_read_index

    warnings.filterwarnings("ignore")
    torch.set_grad_enabled(False)
    saved_argv = sys.argv.copy()
    sys.argv = ["infer_song"]
    cfg = Config()
    cfg.device = "cuda:0"
    cfg.is_half = True
    sys.argv = saved_argv
    return VC(cfg), torch


def run_voice(
    vc,
    torch_mod,
    workspace: Path,
    rvc_dir: Path,
    spec: VoiceSpec,
    src40: np.ndarray,
    segs: list[tuple[int, int]],
    cache_root: Path,
    out_dir: Path,
    stem_tag: str,
    f0_up_key: int,
    ir_override: Optional[float],
    duck_override: Optional[float],
    skip_infer: bool,
) -> Path:
    ckpts = select_checkpoints(workspace, rvc_dir, spec)
    index_path = workspace / spec.index_rel
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing flat index: {index_path}")
    if not ckpts:
        raise RuntimeError(f"No checkpoints matched window for {spec.name}")

    v_cache = cache_root / f"{stem_tag}__{spec.name}__k{f0_up_key}"
    seg_dir = v_cache / "segments"
    ck_cache = v_cache / "ckpts"
    seg_dir.mkdir(parents=True, exist_ok=True)
    ck_cache.mkdir(parents=True, exist_ok=True)

    # Prepare padded segments (<2s gets up to 0.4s context on each side)
    pad_meta: list[tuple[int, int, int, int]] = []  # (s, e, pad_left, pad_right)
    for si, (s, e) in enumerate(segs):
        dur = (e - s) / TARGET_SR
        ctx = int(0.4 * TARGET_SR) if dur < 2.0 else 0
        ps = max(0, s - ctx)
        pe = min(len(src40), e + ctx)
        pad_meta.append((s, e, s - ps, pe - e))
        seg_wav = seg_dir / f"seg_{si:03d}.wav"
        if not seg_wav.exists():
            sf.write(str(seg_wav), src40[ps:pe].astype(np.float32), TARGET_SR)

    ir = spec.index_rate if ir_override is None else ir_override
    ck_names = [ck.stem.replace("_infer", "") for _, ck in ckpts]

    if not skip_infer:
        print(f"=== [{spec.name}] infer {len(ckpts)} ckpts x {len(segs)} segs (ir={ir}, key={f0_up_key:+d}) ===", flush=True)
        for ep, ck in ckpts:
            cn = ck.stem.replace("_infer", "")
            wname = f"_tmp_{spec.name}_{cn}.pth"
            wdst = rvc_dir / "assets/weights" / wname
            copied = False
            if not wdst.exists():
                shutil.copy2(ck, wdst)
                copied = True
            try:
                vc.get_vc(wname)
                for si in range(len(segs)):
                    out_seg = ck_cache / f"s{si:03d}_{cn}.wav"
                    if out_seg.exists():
                        continue
                    _, (sro, ao) = vc.vc_single(
                        sid=0,
                        input_audio_path=str(seg_dir / f"seg_{si:03d}.wav"),
                        f0_up_key=f0_up_key,
                        f0_file=None,
                        f0_method="rmvpe",
                        file_index=str(index_path),
                        file_index2=str(index_path),
                        index_rate=ir,
                        filter_radius=7,
                        resample_sr=0,
                        rms_mix_rate=0.25,
                        protect=PROTECT,
                    )
                    sf.write(str(out_seg), ao, sro)
                torch_mod.cuda.empty_cache()
                print(f"  {cn} (e{ep})", flush=True)
            finally:
                if copied and wdst.exists():
                    wdst.unlink()

    # Median-magnitude STFT assembly
    full = np.zeros(len(src40), dtype=np.float64)
    for si, (s, e, pl, pr) in enumerate(pad_meta):
        wavs = [ck_cache / f"s{si:03d}_{cn}.wav" for cn in ck_names if (ck_cache / f"s{si:03d}_{cn}.wav").exists()]
        if not wavs:
            continue
        mags, L = [], None
        for w in wavs:
            y, _ = librosa.load(str(w), sr=None, mono=True)
            if L is None:
                L = len(y)
            mags.append(np.abs(librosa.stft(y[:L], n_fft=N_FFT, hop_length=HOP)))
        yp, _ = librosa.load(str(wavs[len(wavs) // 2]), sr=None, mono=True)
        phase = np.angle(librosa.stft(yp[:L], n_fft=N_FFT, hop_length=HOP))
        T = min(m.shape[1] for m in mags)
        med = np.median(np.stack([m[:, :T] for m in mags]), axis=0)
        y = librosa.istft(med * np.exp(1j * phase[:, :T]), hop_length=HOP, length=L)
        # Strip short-phrase context padding if applied
        if pl or pr:
            end_idx = len(y) - pr if pr > 0 else len(y)
            y = y[pl:max(pl, end_idx)]
        ref = src40[s:e]
        n = min(len(y), len(ref))
        if n <= 0:
            continue
        y = y[:n] * (float(np.sqrt(np.mean(ref[:n] ** 2))) / (float(np.sqrt(np.mean(y[:n] ** 2))) + 1e-12))
        fade = min(int(0.01 * TARGET_SR), n // 4)
        if fade > 1:
            t = np.linspace(0, np.pi / 2, fade)
            y[:fade] *= np.sin(t)
            y[-fade:] *= np.cos(t)
        m = min(n, len(full) - s)
        full[s : s + m] += y[:m]

    pk = float(np.max(np.abs(full)))
    if pk > 0.99:
        full = full / pk * 0.99

    duck = spec.breath_duck_db if duck_override is None else (None if duck_override >= 0 else duck_override)
    if duck is not None:
        full = apply_breath_duck(full, src40, TARGET_SR, duck)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stem_tag}__{spec.name}.wav"
    sf.write(str(out_path), full.astype(np.float32), TARGET_SR)
    print(f"-> {out_path} ({len(full)/TARGET_SR:.1f}s)", flush=True)
    return out_path


def main() -> int:
    load_repo_env()
    ap = argparse.ArgumentParser(description="Generic RVC v2 median-STFT song inference.")
    ap.add_argument("--workspace", default=os.environ.get("RVC_WORKSPACE"), help="Local RVC workspace path")
    ap.add_argument("--songs-root", default=os.environ.get("CLOUD_SONGS_DIR"), help="Cloud songs root folder")
    ap.add_argument("--cache-dir", default=os.environ.get("RVC_CACHE_DIR", "/tmp/rvc_infer_cache"))
    ap.add_argument("--song", help="Song folder name under --songs-root")
    ap.add_argument("--input", help="Input wav path (absolute, or relative to <songs-root>/<song>/input)")
    ap.add_argument("--output-dir", help="Explicit output directory (defaults to <songs-root>/<song>/output)")
    ap.add_argument("--voices", help="Comma-separated voice names, or 'male' / 'female' / 'all'")
    ap.add_argument("--f0-up-key", type=int, default=0, help="Semitone transpose (default 0)")
    ap.add_argument("--index-rate", type=float, default=None, help="Override voice default index_rate")
    ap.add_argument("--breath-duck-db", type=float, default=None, help="Override breath duck dB (0 = disable)")
    ap.add_argument("--skip-infer", action="store_true", help="Reuse cached per-ckpt wavs")
    ap.add_argument("--list-voices", action="store_true", help="Verify and list available voices")
    ap.add_argument("--dry-run", action="store_true", help="Check paths, checkpoints, and segments without GPU")
    args = ap.parse_args()

    if not args.workspace:
        ap.error("Provide --workspace or set RVC_WORKSPACE in .env")
    workspace = Path(args.workspace).expanduser().resolve()
    rvc_dir = workspace / "Retrieval-based-Voice-Conversion-WebUI"

    if args.list_voices:
        for name, spec in VOICES.items():
            cks = select_checkpoints(workspace, rvc_dir, spec)
            idx = (workspace / spec.index_rel).is_file()
            eps = ",".join(f"e{ep}" for ep, _ in cks)
            print(f"{name:18s} ckpts={len(cks):2d} [{eps}] index={'OK' if idx else 'MISSING'} ir={spec.index_rate} breath={spec.breath_duck_db}")
        return 0

    if not args.input or not args.voices:
        ap.error("--input and --voices are required (or use --list-voices)")

    in_path = Path(args.input)
    if not in_path.is_absolute():
        if args.song and args.songs_root:
            in_path = Path(args.songs_root) / args.song / "input" / in_path
        else:
            in_path = in_path.resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"Input audio not found: {in_path}")

    if args.output_dir:
        out_dir = Path(args.output_dir).expanduser().resolve()
    elif args.song and args.songs_root:
        out_dir = Path(args.songs_root) / args.song / "output"
    else:
        ap.error("Provide --output-dir or (--song with CLOUD_SONGS_DIR)")

    v_arg = args.voices.strip()
    if v_arg == "male":
        v_names = ["otoya_tsukasa_mix", "cecil_ai_mix", "camus_toya20"]
    elif v_arg == "female":
        v_names = ["honoka", "kotori", "umi"]
    elif v_arg == "all":
        v_names = list(VOICES.keys())
    else:
        v_names = [v.strip() for v in v_arg.split(",") if v.strip()]
    for vn in v_names:
        if vn not in VOICES:
            ap.error(f"Unknown voice '{vn}'. Available: {', '.join(VOICES)}")

    raw, sr = librosa.load(str(in_path), sr=None, mono=True)
    raw = declip_and_headroom(raw, sr)
    src40 = librosa.resample(raw, orig_sr=sr, target_sr=TARGET_SR) if sr != TARGET_SR else raw
    segs = split_segments(src40, TARGET_SR)
    print(f"Source: {in_path.name} ({len(src40)/TARGET_SR:.1f}s @ 40kHz, {len(segs)} voiced segments)", flush=True)

    if args.dry_run:
        for vn in v_names:
            cks = select_checkpoints(workspace, rvc_dir, VOICES[vn])
            print(f"  [dry-run] {vn}: {len(cks)} ckpts -> {out_dir / f'{in_path.stem}__{vn}.wav'}")
        return 0

    cache_root = Path(args.cache_dir) / (args.song or in_path.stem)
    vc, torch_mod = init_rvc(rvc_dir)
    for vn in v_names:
        run_voice(
            vc=vc,
            torch_mod=torch_mod,
            workspace=workspace,
            rvc_dir=rvc_dir,
            spec=VOICES[vn],
            src40=src40,
            segs=segs,
            cache_root=cache_root,
            out_dir=out_dir,
            stem_tag=in_path.stem,
            f0_up_key=args.f0_up_key,
            ir_override=args.index_rate,
            duck_override=args.breath_duck_db,
            skip_infer=args.skip_infer,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
