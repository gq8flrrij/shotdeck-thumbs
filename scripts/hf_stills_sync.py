#!/usr/bin/env python3
"""HF Stills Sync v2 — partitioned, parallel HTTP materialization, chunked upload.

Mirrors thumbs/*.webp (400px) + full/*.webp (1920px) from THIS repo to the
public HF dataset hzw682fwp5/visual-reference-stills, so the client has a
CDN fallback independent of GitHub/Vercel:
  https://huggingface.co/datasets/<ds>/resolve/main/thumbs/{ID}.webp
  https://huggingface.co/datasets/<ds>/resolve/main/full/{ID}.webp

v2 (2026-12-05) — full post-mortem of v1 + peer-review hardening:
  * Materialization via raw.githubusercontent.com with 20 parallel workers
    (v1's `git checkout` lazy blob fetch was ~0.63s/blob SEQUENTIAL =
    42 min per 4000 files — the single bottleneck). Honors Retry-After,
    jittered backoff, authenticated fallback (works when repo is private
    again, using the workflow's GITHUB_TOKEN).
  * Manifests via plain HTTPS GET (NOT hf_hub_download), 3x retry, and a
    cache-busting query param (HF resolve reads can be CDN-stale).
    A failed (non-404) manifest read ABORTS the run — never clobber.
  * Per-partition manifest-p{i}.json, written INCREMENTALLY after every
    verified chunk (a crash loses at most one chunk of manifest credit;
    uploads themselves are deduped server-side, so no bandwidth is lost).
  * Uploads via staging dir + upload_folder WITHOUT allow_patterns (the
    zero-match hazard is structural: staging contains exactly the chunk).
    Arrival is VERIFIED by anonymous HEADs on the resolve URLs — the exact
    client path — before a chunk is marked done.
  * Dead-letter failed-p{i}.json for paths that keep failing (retried
    after 7 days); "remaining" excludes them.
  * HF upload calls retried 3x with backoff + jitter (hf_hub 1.9.2 has no
    retry on the commit POST).
  * batch_size clamped to 30000 (runner disk ~14GB).
  * --reconcile: compare HF repo contents vs manifests (final convergence
    check — would have caught the v1 manifest-format bug).

Resumable by construction: manifests only record verified uploads; HF
dedupes identical content; anything not recorded stays "missing" and is
re-processed next run.

Usage (see .github/workflows/hf-stills-sync.yml):
  python scripts/hf_stills_sync.py --partition-index 0 --partition-count 4 \
       --batch-size 25000
  python scripts/hf_stills_sync.py --dry-run
  python scripts/hf_stills_sync.py --reconcile
"""

import argparse
import concurrent.futures
import json
import os
import random
import shutil
import subprocess
import sys
import time

import requests

REPO_OWNER = os.environ.get("THUMBS_OWNER", "gq8flrrij")
REPO_NAME = os.environ.get("THUMBS_REPO", "shotdeck-thumbs")
DATASET = os.environ.get("HF_DATASET", "hzw682fwp5/visual-reference-stills")
RAW_BASE = f"https://raw.githubusercontent.com/{REPO_OWNER}/{REPO_NAME}/main"
HF_RESOLVE = f"https://huggingface.co/datasets/{DATASET}/resolve/main"
GH_PAT = os.environ.get("GH_REPO_TOKEN") or os.environ.get("GITHUB_TOKEN")

DOWNLOAD_WORKERS = 20
DOWNLOAD_RETRIES = 4
UPLOAD_CHUNK = 2000
MAX_BATCH = 30000
HF_CALL_RETRIES = 3
MANIFEST_PROBE_MAX = 16  # partitions 0..15
DEAD_LETTER_RETRY_SECS = 7 * 86400
VERIFY_SAMPLE = 5


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jitter(base):
    return base + random.uniform(0, base * 0.25)


def sleep_backoff(attempt):
    time.sleep(jitter(min(2 ** attempt, 30)))


# ---------------------------------------------------------------- manifests

def http_get_json(url, token, tries=3, required=False):
    """GET JSON with retries + cache-bust. Returns None on 404.

    required=True -> any non-404 failure after retries raises (callers use
    this to guarantee we NEVER proceed on an unreadable manifest).
    """
    last = None
    for attempt in range(1, tries + 1):
        try:
            headers = {}
            if token:
                headers["Authorization"] = f"Bearer {token}"
            r = requests.get(
                f"{url}?v={int(time.time() * 1000) & 0x7FFFFFFF}",
                headers=headers, timeout=60,
            )
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            last = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
        if attempt < tries:
            time.sleep(jitter(2 * attempt))
    if required:
        raise RuntimeError(f"manifest fetch failed after {tries} tries: {url} ({last})")
    log(f"WARN: GET failed ({last}) after {tries} tries: {url}")
    return None


def load_all_manifests(token):
    """Done-set from all manifest-p*.json + legacy manifest.json (normalized)."""
    done = set()
    for i in range(MANIFEST_PROBE_MAX):
        m = http_get_json(f"{HF_RESOLVE}/manifest-p{i}.json", token, required=True)
        if m is None:
            continue
        keys = set(m.get("uploaded", {}).keys())
        log(f"manifest-p{i}.json: {len(keys)} entries")
        done |= keys

    legacy = http_get_json(f"{HF_RESOLVE}/manifest.json", token, required=True)
    if legacy:
        for k in legacy.get("uploaded", {}):
            # v1 stored bare basenames; those files live in full/
            done.add(k if "/" in k else f"full/{k}")
        log(f"legacy manifest.json: {len(legacy.get('uploaded', {}))} entries (normalized)")
    return done


def load_dead_letter(token, idx):
    d = http_get_json(f"{HF_RESOLVE}/failed-p{idx}.json", token, required=True)
    out = {}
    if d:
        now = time.time()
        for path, info in d.get("failed", {}).items():
            ts = info.get("ts", 0) if isinstance(info, dict) else 0
            if now - ts > DEAD_LETTER_RETRY_SECS:
                continue  # aged out -> retry this run
            out[path] = info
    return out


# ------------------------------------------------------------- materialize

def materialize(todo, work_dir):
    """Parallel CDN downloads. Returns (ok, failed[(path, reason)])."""
    sess = requests.Session()
    sess.headers.update({"User-Agent": "hf-stills-sync/2.0"})
    sess.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=DOWNLOAD_WORKERS + 4))
    ok, failed = [], []
    rate_limited = [False]

    def fetch_one(path):
        dest = os.path.join(work_dir, path)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        last = "unknown"
        for attempt in range(1, DOWNLOAD_RETRIES + 1):
            url = f"{RAW_BASE}/{path}"
            if attempt > 1 and GH_PAT:
                # private-repo fallback: authenticated raw fetch
                url = f"https://x-access-token:{GH_PAT}@raw.githubusercontent.com/{REPO_OWNER}/{REPO_NAME}/main/{path}"
            try:
                r = sess.get(url, timeout=120, stream=True)
                if r.status_code == 200:
                    expected = r.headers.get("Content-Length")
                    tmp = dest + ".part"
                    size = 0
                    with open(tmp, "wb") as f:
                        for block in r.iter_content(65536):
                            f.write(block)
                            size += len(block)
                    if size == 0:
                        os.remove(tmp)
                        return path, "zero-byte download"
                    if expected and int(expected) != size:
                        os.remove(tmp)
                        last = f"truncated ({size}/{expected})"
                    else:
                        os.replace(tmp, dest)
                        return path, None
                elif r.status_code == 429:
                    rate_limited[0] = True
                    wait = r.headers.get("Retry-After")
                    time.sleep(min(int(wait), 60) if wait and wait.isdigit() else 30)
                    last = "HTTP 429"
                elif r.status_code == 404:
                    return path, "HTTP 404 (file moved since ls-files?)"
                else:
                    last = f"HTTP {r.status_code}"
            except requests.RequestException as e:
                last = f"{type(e).__name__}: {e}"
            except OSError as e:
                last = f"OSError: {e}"
            time.sleep(jitter(min(2 ** attempt, 10)))
        return path, last

    done_ct = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as ex:
        for path, err in ex.map(fetch_one, todo):
            done_ct += 1
            if err is None:
                ok.append(path)
            else:
                failed.append((path, err))
            if done_ct % 2000 == 0:
                log(f"  downloaded {done_ct}/{len(todo)} (failures so far: {len(failed)})")
    if rate_limited[0]:
        log("NOTE: hit 429s from raw.githubusercontent — consider fewer partitions")
    return ok, failed


# ------------------------------------------------------------------ upload

def hf_retry(fn, what):
    """hf_hub 1.9.2 has no retry on commit POSTs — wrap them."""
    last = None
    for attempt in range(1, HF_CALL_RETRIES + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 — hf_hub raises assorted types
            last = e
            log(f"WARN: {what} failed (attempt {attempt}): {e}")
            if attempt < HF_CALL_RETRIES:
                sleep_backoff(2 * attempt)
    raise RuntimeError(f"{what} failed after {HF_CALL_RETRIES} tries: {last}")


def verify_arrival(sample_paths):
    """Anonymous HEAD on resolve URLs — the exact client path. True if all 200."""
    sess = requests.Session()
    for p in sample_paths:
        for attempt in range(3):
            try:
                r = sess.head(f"{HF_RESOLVE}/{p}", allow_redirects=True, timeout=30)
                if r.status_code == 200:
                    break
                if r.status_code == 405:  # HEAD-unfriendly CDN -> GET probe
                    g = sess.get(f"{HF_RESOLVE}/{p}", timeout=30, stream=True)
                    g.close()
                    if g.status_code == 200:
                        break
                last = r.status_code
            except requests.RequestException as e:
                last = e
            time.sleep(jitter(3))
        else:
            log(f"VERIFY FAIL: {p} (last={last})")
            return False
    return True


# -------------------------------------------------------------------- main

def git_ls_files(repo_dir):
    out = subprocess.run(
        ["git", "-C", repo_dir, "ls-files", "--", "thumbs/", "full/"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    return [p for p in out if p.endswith(".webp")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition-index", type=int, default=0)
    ap.add_argument("--partition-count", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=25000)
    ap.add_argument("--repo-dir", default="/tmp/thumbs")
    ap.add_argument("--work-dir", default="/tmp/hfbatch")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--reconcile", action="store_true",
                    help="compare HF repo contents vs manifests; no uploads")
    args = ap.parse_args()

    if not (0 <= args.partition_index < args.partition_count):
        sys.exit("partition-index must be in [0, partition-count)")
    if args.partition_count > MANIFEST_PROBE_MAX:
        sys.exit(f"partition-count <= {MANIFEST_PROBE_MAX}")
    args.batch_size = min(args.batch_size, MAX_BATCH)

    token = os.environ.get("HF_TOKEN")
    if not token and not (args.dry_run or args.reconcile):
        sys.exit("HF_TOKEN env var required")

    if args.reconcile:
        return reconcile(token)

    t0 = time.time()
    all_files = git_ls_files(args.repo_dir)
    log(f"thumbs repo webp (thumbs/ + full/): {len(all_files)}")

    done = load_all_manifests(token)  # required=True inside: abort on failure
    dead = load_dead_letter(token, args.partition_index)
    missing = [p for p in all_files if p not in done]
    log(f"done (all manifests): {len(done)}; dead-lettered: {len(dead)}; missing: {len(missing)}")

    mine = [p for p in missing[args.partition_index :: args.partition_count] if p not in dead]
    todo = mine[: args.batch_size]
    log(
        f"partition {args.partition_index}/{args.partition_count}: "
        f"{len(mine)} in slice, uploading {len(todo)} this run"
    )
    if args.dry_run:
        for p in todo[:10]:
            print("  ", p)
        log("dry-run: stopping before materialization")
        return
    if not todo:
        log("NOTHING TO DO — partition fully synced")
        return

    # ---- materialize (parallel CDN downloads) ----
    os.makedirs(args.work_dir, exist_ok=True)
    ok_files, failed = materialize(todo, args.work_dir)
    log(f"materialized {len(ok_files)}/{len(todo)} ({len(failed)} failed)")
    if len(ok_files) < len(todo) * 0.5:
        sys.exit(f"download failure rate too high ({len(failed)}/{len(todo)}) — aborting")

    # ---- upload + verify, chunk by chunk ----
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    staging = os.path.join(args.work_dir, ".staging")
    manifest_set = set()  # this run's verified uploads

    total_chunks = (len(ok_files) + UPLOAD_CHUNK - 1) // UPLOAD_CHUNK
    for ci, i in enumerate(range(0, len(ok_files), UPLOAD_CHUNK), start=1):
        chunk = ok_files[i : i + UPLOAD_CHUNK]

        # stage exactly the chunk (structurally eliminates zero-match hazard)
        if os.path.isdir(staging):
            shutil.rmtree(staging)
        for p in chunk:
            src = os.path.join(args.work_dir, p)
            dst = os.path.join(staging, p)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(src, dst)

        def _up():
            api.upload_folder(
                folder_path=staging,
                path_in_repo="",
                repo_id=DATASET,
                repo_type="dataset",
                commit_message=f"stills p{args.partition_index} chunk {ci}/{total_chunks}: {len(chunk)} files",
            )

        try:
            hf_retry(_up, f"upload chunk {ci}")
            sample = random.sample(chunk, min(VERIFY_SAMPLE, len(chunk)))
            if not verify_arrival(sample):
                raise RuntimeError(f"arrival verification failed for chunk {ci}")
        except Exception as e:  # noqa: BLE001
            log(f"ABORT: chunk {ci} not confirmed ({e}) — manifest keeps only "
                f"prior chunks; staged files lost (re-download next run)")
            failed.extend((p, f"chunk {ci} unconfirmed") for p in chunk)
            break

        manifest_set |= set(chunk)
        shutil.rmtree(staging, ignore_errors=True)

        # incremental manifest write (crash loses at most one chunk of credit)
        mf = f"manifest-p{args.partition_index}.json"
        mpath = os.path.join(args.work_dir, mf)
        prev = http_get_json(f"{HF_RESOLVE}/{mf}", token, required=True) or {}
        prev_set = set(prev.get("uploaded", {}).keys()) | manifest_set
        with open(mpath, "w") as f:
            json.dump({"uploaded": {k: True for k in sorted(prev_set)}}, f)

        def _upm():
            api.upload_file(
                path_or_fileobj=mpath, path_in_repo=mf, repo_id=DATASET,
                repo_type="dataset",
                commit_message=f"manifest p{args.partition_index}: {len(prev_set)} files",
            )

        hf_retry(_upm, "manifest upload")
        log(f"chunk {ci}/{total_chunks} verified+committed ({len(manifest_set)} files this run)")

    # ---- dead-letter update ----
    if failed:
        dl_path = os.path.join(args.work_dir, f"failed-p{args.partition_index}.json")
        old = http_get_json(f"{HF_RESOLVE}/failed-p{args.partition_index}.json",
                            token, required=True) or {}
        merged = old.get("failed", {})
        now = time.time()
        for p, reason in failed:
            merged[p] = {"reason": reason, "ts": now}

        def _upd():
            api.upload_file(
                path_or_fileobj=dl_path, path_in_repo=f"failed-p{args.partition_index}.json",
                repo_id=DATASET, repo_type="dataset",
                commit_message=f"dead-letter p{args.partition_index}: {len(merged)} files",
            )

        with open(dl_path, "w") as f:
            json.dump({"failed": merged}, f)
        hf_retry(_upd, "dead-letter upload")

    remaining = len(missing) - len(manifest_set)
    log(
        f"DONE p{args.partition_index}: verified-uploaded {len(manifest_set)} "
        f"in {(time.time() - t0) / 60:.1f} min | this-partition failures: {len(failed)} "
        f"| GLOBAL REMAINING ~ {remaining}"
    )
    if failed:
        log(f"failed (dead-lettered, retried after 7d): {failed[:10]}")


def reconcile(token):
    """Final convergence check: HF repo contents vs manifest union."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    log("listing HF dataset files (slow at 246k files — several minutes)...")
    t0 = time.time()
    hf_files = set(
        f for f in api.list_repo_files(DATASET, repo_type="dataset")
        if f.endswith(".webp")
    )
    log(f"HF has {len(hf_files)} webp files ({time.time() - t0:.0f}s)")

    done = load_all_manifests(token)
    on_hf_not_tracked = hf_files - done
    tracked_not_on_hf = done - hf_files
    log(f"in manifests but NOT on HF (manifest lies — these break the client): "
        f"{len(tracked_not_on_hf)}")
    for p in list(tracked_not_on_hf)[:20]:
        print("  MISSING:", p)
    log(f"on HF but not in manifests (harmless — will be 'missing' forever): "
        f"{len(on_hf_not_tracked)}")
    ok_status = 0 if not tracked_not_on_hf else 1
    log(f"RECONCILE {'OK' if ok_status == 0 else 'FAILED'}")
    return ok_status


if __name__ == "__main__":
    sys.exit(main() or 0)
