#!/usr/bin/env python3
"""Batch OCR runner -- meant to be run ON the GPU instance itself (after
SSH'ing in) against the local vLLM server, once images have been scp'd
into a folder there. Also works over a local SSH tunnel if you'd rather
run it from your own machine.

Usage (on the instance, after `scp -r images/ ec2-user@<ip>:~/test_images/`):
    python3 batch_ocr.py ~/test_images --output results.json

Usage (from your machine, through a tunnel):
    ssh -i handwritten.pem -L 8000:127.0.0.1:8000 ec2-user@13.49.196.35
    python batch_ocr.py ./images --endpoint http://127.0.0.1:8000 --output results.json
"""

import argparse
import base64
import csv
import io
import json
import mimetypes
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image

PROMPT = "Read and transcribe all text visible in this image exactly."
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
MAX_DIMENSION = 720


def encode_image(path):
    mime, _ = mimetypes.guess_type(str(path))
    if mime not in ("image/jpeg", "image/png"):
        raise ValueError(f"unsupported image type: {mime}")

    with Image.open(path) as im:
        if max(im.size) > MAX_DIMENSION:
            im = im.copy()
            im.thumbnail((MAX_DIMENSION, MAX_DIMENSION), Image.LANCZOS)
        buf = io.BytesIO()
        fmt = "PNG" if mime == "image/png" else "JPEG"
        im.save(buf, format=fmt)
        image_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return image_b64, mime


def run_ocr(path, endpoint, timeout, max_retries):
    image_b64, mime = encode_image(path)
    payload = {
        "model": "ocr-engine",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_b64}"}},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": 1000,
    }
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(f"{endpoint}/v1/chat/completions", json=payload, timeout=timeout)
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]
            return {"file": str(path), "status": "ok", "text": text, "error": None}
        except Exception as e:
            last_error = str(e)
            if attempt < max_retries:
                time.sleep(2 * attempt)
    return {"file": str(path), "status": "failed", "text": None, "error": last_error}


def main():
    parser = argparse.ArgumentParser(description="Batch-run OCR over a folder of images")
    parser.add_argument("images_dir", help="folder containing jpeg/png images")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000", help="base URL of the OCR endpoint")
    parser.add_argument("--concurrency", type=int, default=24, help="concurrent requests (matches server's --max-num-seqs)")
    parser.add_argument("--timeout", type=int, default=60, help="per-request timeout in seconds")
    parser.add_argument("--max-retries", type=int, default=3, help="retries per image on failure")
    parser.add_argument("--output", default="results.json", help="output file (.json or .csv)")
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    images = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        sys.exit(f"No images found in {images_dir}")

    print(f"Found {len(images)} images. Running with concurrency={args.concurrency}...")
    endpoint = args.endpoint.rstrip("/")
    results = []
    start = time.monotonic()

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(run_ocr, p, endpoint, args.timeout, args.max_retries): p for p in images}
        done = 0
        for future in as_completed(futures):
            results.append(future.result())
            done += 1
            if done % 50 == 0 or done == len(images):
                elapsed = time.monotonic() - start
                print(f"  {done}/{len(images)} done ({elapsed:.0f}s elapsed)")

    failed = [r for r in results if r["status"] == "failed"]
    elapsed = time.monotonic() - start
    print(f"Finished {len(images)} images in {elapsed:.0f}s. {len(failed)} failed.")

    out_path = Path(args.output)
    if out_path.suffix.lower() == ".csv":
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["file", "status", "text", "error"])
            writer.writeheader()
            writer.writerows(results)
    else:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Results written to {out_path}")
    if failed:
        print("Failed files:")
        for r in failed:
            print(f"  {r['file']}: {r['error']}")


if __name__ == "__main__":
    main()
