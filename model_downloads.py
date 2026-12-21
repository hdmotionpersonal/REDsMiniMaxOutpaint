"""Fixed model catalog and background downloads for the outpaint editor."""
import asyncio
import hashlib
import logging
import os
import shutil
import tempfile
from urllib.parse import urljoin, urlsplit
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, DummyCookieJar, web
import folder_paths

BASE = "Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a"
CATALOG = {
    "model": ("diffusion_models", BASE + "/diffusion_models",
              "minimax_h3_ref2va_pruned_int8_convrot.safetensors", 20970379616,
              "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779"),
    "text_encoder": ("text_encoders", BASE + "/text_encoders",
                     "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", 15687142551,
                     "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6"),
    "video_vae": ("vae", BASE + "/vae", "minimax_h3_video_vae_fp16.safetensors", 5207808496,
                  "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"),
    "lora": ("loras", "VoidEclipseAI/MiniMax-H3-ReFrame-VideoInpainting-LoRA/resolve/a3950a9ca3764a7d378dbcd3a0a002ad16be8a0d",
             "ReFrameVideo-H3-LoRA-v1.safetensors", 596446800,
             "c1e4289af887a106d143264b20c03131c5570b0437a63d42a50eddf3a173377b"),
    "turbo_lora": ("loras", "drbaph/MiniMax-H3-Turbo-Lora-ComfyUI/resolve/bb2bc497cbaca89dadd0bcf1856eed4f8275be20",
                   "minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_resized_avg_rank_20_bf16.safetensors",
                   305237768, "d9292674f53bdd0945d2993cb279d20566aec6fbed89a825d4fe7b7c488f8e0a"),
    "taeh3": ("vae_approx", "Kijai/MiniMax-H3-TAE/resolve/bcec7bc2b0e0a277bd0d5c028605590de711bfb6/vae_approx",
              "taeh3.safetensors", 9791388,
              "f0f60fa072089997f817402098c2fd90777cb2660dd79cf5df42fc1e3e08e527"),
}
_jobs = {}
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reds-models")


def installed(key, files=None):
    group, _, name, _, _ = CATALOG[key]
    if files is None:
        files = folder_paths.get_filename_list(group)
    return next((f for f in files if Path(f).name == name and folder_paths.get_full_path(group, f)), None)


def _trusted_url(url):
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if (parsed.scheme != "https" or parsed.username is not None or
            parsed.port not in (None, 443) or
            not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co")))):
        raise ValueError("Unexpected model download destination")
    return url


async def _fetch(key, out):
    _, repo, name, size, expected = CATALOG[key]
    url = f"https://huggingface.co/{repo}/{name}"
    digest = hashlib.sha256()
    timeout = ClientTimeout(total=None, connect=90, sock_read=90)
    async with ClientSession(timeout=timeout, cookie_jar=DummyCookieJar()) as client:
        for _ in range(6):
            async with client.get(_trusted_url(url), allow_redirects=False) as response:
                if response.status in (301, 302, 303, 307, 308):
                    url = urljoin(url, response.headers["Location"])
                    continue
                if response.status != 200:
                    raise ValueError(f"Model download failed (HTTP {response.status})")
                async for block in response.content.iter_chunked(4 * 1024 * 1024):
                    if out.tell() + len(block) > size:
                        raise ValueError("Unexpected download size")
                    out.write(block)
                    digest.update(block)
                    _jobs[key] = {"progress": out.tell() * 100 // size}
                if out.tell() != size or digest.hexdigest() != expected:
                    raise ValueError("File verification failed")
                return
        raise ValueError("Too many model download redirects")


def download(key):
    group, _, name, size, _ = CATALOG[key]
    temp = None
    try:
        if installed(key):
            _jobs.pop(key, None)
            return
        folder = Path(folder_paths.get_folder_paths(group)[0])
        folder.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(folder).free < size:
            raise OSError("Insufficient disk space")
        _jobs[key] = {"progress": 0}
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as out:
            temp = Path(out.name)
            asyncio.run(_fetch(key, out))
        # Publish only verified weights and never replace an existing file.
        if os.name == "nt":
            temp.rename(folder / name)
        else:
            os.link(temp, folder / name)
        folder_paths.filename_list_cache.pop(group, None)
        _jobs.pop(key, None)
    except Exception as exc:
        logging.exception("Could not install %s", name)
        _jobs[key] = {"error": str(exc)[:180]}
    finally:
        if temp:
            temp.unlink(missing_ok=True)


async def start_download(request):
    key = request.match_info["key"]
    if key not in CATALOG or request.content_type != "application/json":
        raise web.HTTPBadRequest()
    if key not in _jobs or "error" in _jobs[key]:
        _jobs[key] = {"queued": True}
        _pool.submit(download, key)
    return web.json_response({"ok": True})


def catalog_status():
    return [dict(key=key, name=name, folder=group, size=size, path=installed(key), **_jobs.get(key, {}))
            for key, (group, _, name, size, _) in CATALOG.items()]


async def model_status(request):
    return web.json_response(await asyncio.to_thread(catalog_status), headers={"Cache-Control":"no-store"})
