"""One-shot `tela render` (github.com/sfumato-ai/tela, BUSL-1.1) as a ComfyUI output node.

tela itself is not vendored: the official release tarball is staged in models/tela/ (or
downloaded as a fallback) and verified against the release SHA256 before it is run.
"""
import glob
import hashlib
import os
import shutil
import subprocess
import tarfile
import time
import urllib.request

import folder_paths

VERSION = "v0.5.26"
SHA256 = {
    "cu134": "72379e49013b21d967f68a9345c20fce5f6837e4ef264fb8cfe7caaa52f07195",
    "cu128": "45df100348c17cee1694fc9aae578643d15cd3c862dc28ba13f40101ecb194cb",
}
PIKA_KNOTS = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"


def _log(msg):
    print(f"[TelaGlue] {msg}", flush=True)


def _cuda_variant():
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20).stdout
        _log(out.strip().splitlines()[2] if out else "nvidia-smi: empty")
        major = int(out.split("Version:")[-1].strip().split(".")[0])
        return "cu134" if major >= 13 else "cu128"
    except Exception as e:  # driver unknown: cu128 runs on 12.8+ and 13.x
        _log(f"driver detection failed ({e}), using cu128")
        return "cu128"


def _binary():
    variant = _cuda_variant()
    name = f"tela-linux-x86_64-{variant}.tar.gz"
    root = f"/tmp/tela-{VERSION}-{variant}"
    exe = os.path.join(root, "bin", "tela")
    if os.path.isfile(exe):
        return exe
    t = time.time()
    tar = os.path.join(folder_paths.models_dir, "tela", name)
    if not os.path.isfile(tar):
        _log(f"{name} not staged, downloading (this counts against the run-time limit)")
        tar = f"/tmp/{name}"
        urllib.request.urlretrieve(f"https://github.com/sfumato-ai/tela/releases/download/{VERSION}/{name}", tar)
    h = hashlib.sha256()
    with open(tar, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    if h.hexdigest() != SHA256[variant]:
        raise RuntimeError(f"tela tarball hash mismatch: {h.hexdigest()}")
    os.makedirs(root, exist_ok=True)
    with tarfile.open(tar) as tf:
        tf.extractall(root)
    _log(f"verified and extracted {name} in {time.time() - t:.1f}s")
    return exe


def _ffmpeg(env):
    if shutil.which("ffmpeg"):
        return
    import imageio_ffmpeg
    d = "/tmp/tela-ffmpeg"
    os.makedirs(d, exist_ok=True)
    link = os.path.join(d, "ffmpeg")
    if not os.path.exists(link):
        os.symlink(imageio_ffmpeg.get_ffmpeg_exe(), link)
    env["PATH"] = d + os.pathsep + env["PATH"]
    os.environ["PATH"] = env["PATH"]


def _model(folder, name):
    p = os.path.join(folder_paths.models_dir, folder, name)
    if not os.path.isfile(p):
        raise RuntimeError(f"missing model file: {p}")
    return p


def _reference(ref):
    ref = (ref or "").strip()
    if not ref:
        return None
    if ref.startswith(("http://", "https://")):
        path = os.path.join(folder_paths.get_temp_directory(), "tela_ref.png")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        req = urllib.request.Request(ref, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as f:
            shutil.copyfileobj(r, f)
        return path
    path = folder_paths.get_annotated_filepath(ref)
    if not os.path.isfile(path):
        raise RuntimeError(f"reference image not found: {ref}")
    return path


class UE_TelaRender:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            "ref_image": ("STRING", {"default": ""}),
            "width": ("INT", {"default": 0, "min": 0, "max": 2048}),
            "height": ("INT", {"default": 0, "min": 0, "max": 2048}),
            "length": ("INT", {"default": 0, "min": 0, "max": 719}),
            "fps": ("INT", {"default": 24, "min": 12, "max": 60}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 2**32 - 1}),
            "spark": (["on", "off"],),
        }}

    RETURN_TYPES = ()
    FUNCTION = "render"
    OUTPUT_NODE = True
    CATEGORY = "UnlimitedEditing/tela"

    def render(self, prompt, ref_image, width, height, length, fps, seed, spark):
        start = time.time()
        import comfy.model_management as mm
        mm.unload_all_models()
        mm.soft_empty_cache()
        exe = _binary()
        env = dict(os.environ, TELA_CACHE="/tmp/tela-cache", HF_HUB_OFFLINE="1",
                   TELA_MODELS=folder_paths.models_dir)
        _ffmpeg(env)

        prompt_file = "/tmp/tela_prompt.txt"
        with open(prompt_file, "w", encoding="utf-8") as f:
            f.write(prompt)
        out_dir = folder_paths.get_output_directory()
        stem = f"tela_{int(start)}"
        out = os.path.join(out_dir, stem + ".mp4")

        # 0 = auto: the size and length tela's own 8 s benchmark uses
        w = (width // 32) * 32 or 736
        h = (height // 32) * 32 or 1312
        frames = length or 192

        cmd = [exe, "render",
               "--checkpoint", _model("diffusion_models", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
               "--text-encoder", _model("text_encoders", "qwen3vl_32b_minimax_h3_int4.safetensors"),
               "--video-vae", _model("vae", "minimax_h3_video_vae_int8_convrot.safetensors"),
               "--video-vae-decode", _model("vae", "minimax_h3_video_vae_int8_convrot.safetensors"),
               "--audio-vae", _model("vae", "minimax_h3_audio_vae_fp32.safetensors"),
               "--quant", "dit=int8", "--quant", "vae-video-dec=int8",
               "--lora", _model("loras", "pika_h3_flex_ref2va_v1_bf16.safetensors") + ":1.0:fold",
               "--sampler", "lcm", "--knots", PIKA_KNOTS, "--spark", spark,
               "--size", f"{w}x{h}", "--frames", str(frames), "--seed", str(seed or 42),
               "--audio", "generate", "--prompt", "@" + prompt_file, "-o", out]
        ref = _reference(ref_image)
        if ref:
            cmd += ["--ref", ref + ":0.92mp"]

        _log("running: " + " ".join(cmd))
        t = time.time()
        proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        print(proc.stdout[-12000:], flush=True)
        _log(f"tela render exit {proc.returncode} in {time.time() - t:.1f}s")
        if proc.returncode != 0:
            raise RuntimeError("tela render failed: " + proc.stdout[-1500:])
        if not os.path.isfile(out):
            found = sorted(glob.glob(os.path.join(out_dir, stem + "*")))
            raise RuntimeError(f"tela wrote no {out}; found {found}")

        if fps != 24:
            timed = os.path.join(out_dir, f"{stem}_{fps}fps.mp4")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out,
                            "-vf", f"setpts={24 / fps}*PTS", "-af", f"atempo={fps / 24}",
                            "-r", str(fps), timed], check=True)
            out = timed

        _log(f"node total {time.time() - start:.1f}s")
        return {"ui": {"gifs": [{"filename": os.path.basename(out), "subfolder": "", "type": "output",
                                 "format": "video/h264-mp4"}]}}


NODE_CLASS_MAPPINGS = {"UE_TelaRender": UE_TelaRender}
NODE_DISPLAY_NAME_MAPPINGS = {"UE_TelaRender": "Tela Render (one-shot)"}
