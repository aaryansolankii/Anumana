#!/usr/bin/env python3
"""Build data/train.bin and data/val.bin for train.py --task text.

Downloads TinyStories, trains a byte-level BPE tokeniser on it, and streams the
corpus out as flat uint16 token files in exactly the format TokenCorpus reads.

    # full run: 300M training tokens (the registered budget)
    python prepare_data.py

    # 1 MB sample, no full download -- what the smoke test uses
    python prepare_data.py --sample-bytes 1048576 --out-dir data/sample \\
        --tokenizer-bytes 1048576

Why the plain .txt files and not `datasets`: the .txt variants of TinyStories
are served directly, so the whole job needs `tokenizers` and the standard
library. Pulling in `datasets` would add pyarrow for no benefit, and importing
scipy-adjacent stacks next to torch has already cost this project one OpenMP
abort.

Outputs, all under --out-dir:
    train.bin      uint16 token stream, <= --max-tokens tokens
    val.bin        uint16 token stream from the held-out split
    tokenizer.json the trained tokeniser, for decoding samples later
    meta.json      vocab size, token counts, and the settings used

train.py cross-checks meta.json against its own --vocab, so a tokeniser/model
vocabulary mismatch fails loudly at startup instead of training on garbage.

NOTE ON uint16: the format caps the vocabulary at 65536. 8192 is far inside
that, but the script asserts it rather than silently wrapping.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request
from typing import Iterator, List, Optional

import numpy as np

HF_BASE = "https://huggingface.co/datasets/{repo}/resolve/main/"
VARIANTS = {
    "v2": ("TinyStoriesV2-GPT4-train.txt", "TinyStoriesV2-GPT4-valid.txt"),
    "v1": ("TinyStories-train.txt", "TinyStories-valid.txt"),
}
DOC_SEP = "<|endoftext|>"
UINT16_MAX = 1 << 16


# ---------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------
def _open(url: str, headers: Optional[dict] = None, timeout: int = 120):
    return urllib.request.urlopen(
        urllib.request.Request(url, headers=headers or {}), timeout=timeout)


def remote_size(url: str) -> Optional[int]:
    try:
        with urllib.request.urlopen(
                urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except Exception:
        return None


def download(url: str, dest: pathlib.Path, sample_bytes: Optional[int] = None,
             chunk: int = 1 << 22) -> pathlib.Path:
    """Fetch `url` to `dest`, resuming a partial file; or just the first
    `sample_bytes` bytes via a Range request (HF honours Range, so a sample
    costs a megabyte rather than two gigabytes)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = remote_size(url)

    if sample_bytes:
        if dest.exists() and dest.stat().st_size >= sample_bytes:
            print(f"  [have] {dest.name} ({dest.stat().st_size/2**20:.1f} MiB)")
            return dest
        with _open(url, {"Range": f"bytes=0-{sample_bytes - 1}"}) as r, open(dest, "wb") as fh:
            fh.write(r.read())
        print(f"  [sample] {dest.name} {dest.stat().st_size/2**20:.2f} MiB of "
              f"{'?' if total is None else f'{total/2**20:.0f}'} MiB")
        return dest

    have = dest.stat().st_size if dest.exists() else 0
    if total is not None and have == total:
        print(f"  [have] {dest.name} ({have/2**20:.0f} MiB)")
        return dest
    if have and total is not None and have > total:
        have = 0                                   # corrupt; start over

    mode = "ab" if have else "wb"
    headers = {"Range": f"bytes={have}-"} if have else {}
    t0, done = time.time(), have
    with _open(url, headers) as r, open(dest, mode) as fh:
        while True:
            buf = r.read(chunk)
            if not buf:
                break
            fh.write(buf)
            done += len(buf)
            if total:
                pct = 100.0 * done / total
                print(f"\r  [get] {dest.name} {done/2**20:>7.0f}/{total/2**20:.0f} MiB "
                      f"({pct:5.1f}%) {done/2**20/max(1e-6, time.time()-t0):.1f} MiB/s",
                      end="", flush=True)
    print()
    return dest


# ---------------------------------------------------------------------------
# tokeniser
# ---------------------------------------------------------------------------
def doc_iter(path: pathlib.Path, max_bytes: Optional[int] = None,
             block: int = 1 << 22) -> Iterator[str]:
    """Yield documents, splitting on the corpus separator and never holding
    more than `block` bytes plus one straddling document in memory."""
    read = 0
    tail = ""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        while True:
            buf = fh.read(block)
            if not buf:
                break
            read += len(buf)
            parts = (tail + buf).split(DOC_SEP)
            tail = parts.pop()
            for p in parts:
                p = p.strip()
                if p:
                    yield p
            if max_bytes and read >= max_bytes:
                break
    if tail.strip():
        yield tail.strip()


def train_tokenizer(corpus: pathlib.Path, vocab_size: int, out: pathlib.Path,
                    train_bytes: int, seed: int = 0):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[DOC_SEP],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    print(f"  training BPE: target vocab {vocab_size}, "
          f"on <= {train_bytes/2**20:.0f} MiB of text")
    tok.train_from_iterator(doc_iter(corpus, max_bytes=train_bytes), trainer=trainer)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))
    print(f"  tokeniser vocab {tok.get_vocab_size()} -> {out}")
    return tok


# ---------------------------------------------------------------------------
# encode
# ---------------------------------------------------------------------------
def encode_to_bin(tok, corpus: pathlib.Path, dest: pathlib.Path,
                  max_tokens: Optional[int], sep_id: int,
                  batch_docs: int = 2000) -> dict:
    """Stream documents -> uint16 tokens -> dest, stopping at max_tokens.

    A separator token is emitted after every document so the model sees
    boundaries; train.py reads the file as one flat stream.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    written, n_docs, t0 = 0, 0, time.time()
    batch: List[str] = []

    with open(dest, "wb") as fh:
        def flush(batch: List[str]) -> bool:
            nonlocal written, n_docs
            if not batch:
                return True
            encs = tok.encode_batch(batch)
            ids: List[int] = []
            for e in encs:
                ids.extend(e.ids)
                ids.append(sep_id)
            n_docs += len(batch)
            arr = np.asarray(ids, dtype=np.uint16)
            if max_tokens is not None and written + len(arr) > max_tokens:
                arr = arr[: max_tokens - written]
            arr.tofile(fh)
            written += len(arr)
            return not (max_tokens is not None and written >= max_tokens)

        for doc in doc_iter(corpus):
            batch.append(doc)
            if len(batch) >= batch_docs:
                keep_going = flush(batch)
                batch = []
                print(f"\r  [enc] {dest.name} {written:>12,} tokens  "
                      f"{written/max(1e-6, time.time()-t0)/1e3:.0f}k tok/s", end="", flush=True)
                if not keep_going:
                    break
        else:
            flush(batch)
    print()
    return {"tokens": written, "docs": n_docs,
            "seconds": round(time.time() - t0, 1),
            "bytes": dest.stat().st_size}


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="roneneldan/TinyStories")
    p.add_argument("--variant", choices=list(VARIANTS), default="v2")
    p.add_argument("--vocab", type=int, default=8192)
    p.add_argument("--max-tokens", type=int, default=300_000_000,
                   help="cap on train.bin; val.bin is written in full")
    p.add_argument("--max-val-tokens", type=int, default=10_000_000)
    p.add_argument("--tokenizer-bytes", type=int, default=200 * 2**20,
                   help="text used to FIT the tokeniser (not the encoding budget)")
    p.add_argument("--sample-bytes", type=int, default=0,
                   help="fetch only this many bytes of each split (smoke test)")
    p.add_argument("--out-dir", default="data")
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true", help="retrain/re-encode even if present")
    args = p.parse_args(argv)

    if args.vocab > UINT16_MAX:
        sys.exit(f"--vocab {args.vocab} exceeds the uint16 limit of {UINT16_MAX}")

    try:
        import tokenizers  # noqa: F401
    except ImportError:
        sys.exit("the `tokenizers` package is required: pip install -r requirements.txt")

    out = pathlib.Path(args.out_dir)
    raw = pathlib.Path(args.raw_dir)
    base = HF_BASE.format(repo=args.repo)
    train_name, val_name = VARIANTS[args.variant]

    print(f"[1/4] download {args.repo} ({args.variant})"
          + (f" -- {args.sample_bytes/2**20:.2f} MiB sample" if args.sample_bytes else ""))
    try:
        train_txt = download(base + train_name, raw / train_name, args.sample_bytes or None)
        val_txt = download(base + val_name, raw / val_name, args.sample_bytes or None)
    except urllib.error.URLError as e:
        sys.exit(f"download failed: {e}\nIf this is a sandbox, huggingface.co and its CDN "
                 f"(us.aws.cdn.hf.co) both need to be reachable.")

    print("[2/4] tokeniser")
    tok_path = out / "tokenizer.json"
    if tok_path.exists() and not args.force:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tok_path))
        print(f"  [have] {tok_path} (vocab {tok.get_vocab_size()})")
    else:
        tok = train_tokenizer(train_txt, args.vocab, tok_path,
                              min(args.tokenizer_bytes,
                                  args.sample_bytes or args.tokenizer_bytes), args.seed)
    vs = tok.get_vocab_size()
    assert vs <= UINT16_MAX, f"vocab {vs} does not fit uint16"
    sep_id = tok.token_to_id(DOC_SEP)
    if sep_id is None:
        sys.exit(f"separator {DOC_SEP!r} missing from the tokeniser vocabulary")

    print("[3/4] encode")
    stats = {}
    for split, src, cap in (("train", train_txt, args.max_tokens),
                            ("val", val_txt, args.max_val_tokens)):
        dest = out / f"{split}.bin"
        if dest.exists() and not args.force:
            n = dest.stat().st_size // 2
            print(f"  [have] {dest.name} ({n:,} tokens)")
            stats[split] = {"tokens": n, "bytes": dest.stat().st_size, "reused": True}
            continue
        stats[split] = encode_to_bin(tok, src, dest, cap, sep_id)

    print("[4/4] verify")
    meta = {"repo": args.repo, "variant": args.variant, "vocab_size": vs,
            "separator": DOC_SEP, "separator_id": sep_id, "dtype": "uint16",
            "max_tokens": args.max_tokens, "sample_bytes": args.sample_bytes,
            "tokenizer_bytes": args.tokenizer_bytes, "seed": args.seed,
            "splits": stats, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    for split in ("train", "val"):
        f = out / f"{split}.bin"
        a = np.memmap(f, dtype=np.uint16, mode="r")
        assert len(a) * 2 == f.stat().st_size
        hi = int(np.asarray(a[: min(len(a), 1 << 20)]).max())
        assert hi < vs, f"{f.name} holds token id {hi} >= vocab {vs}"
        print(f"  {f.name}: {len(a):,} tokens, max id {hi} < {vs}")
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    sample = np.memmap(out / "train.bin", dtype=np.uint16, mode="r")[:64]
    print("  decoded head:", repr(tok.decode([int(t) for t in sample]))[:170])
    print(f"\nwrote {out}/train.bin, {out}/val.bin, {out}/tokenizer.json, {out}/meta.json")
    print(f"launch with:  python train.py --task text --data {out}/train.bin --vocab {vs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
