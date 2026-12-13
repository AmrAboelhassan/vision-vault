"""Compare image processing, sampling, prompts and the v1 pipeline on local video."""

import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import pickle
import shutil
import sqlite3
import time

import cv2
import numpy as np
from PIL import Image
import torch

from vision_vault.models.adapters import HFClipEncoder
from vision_vault.models.base import l2_normalize
from vision_vault.models.registry import build_encoder, get_spec
from vision_vault.video.decode import iter_frames
from vision_vault.video.sampling import FrameSampler, TemporalDeduplicator, phash
from vision_vault.indexing.pipeline import ENCODE_SIDE
from dataclasses import replace

SIGLIP = 'siglip2-base-p16-224'
CLIP_REVISION = 'eaee4c876b93e66f7fac584b529025a96d71ad66'
LABELS = json.loads(Path(os.environ.get('VV_REGRESSION_LABELS', Path(__file__).with_name('labels.json'))).read_text(encoding='utf-8'))
QUERIES = list(LABELS['queries'])
EXTRA_LONG_STAMPS = (1999, 2004, 2039, 2066)


def collect(source, out):
    frames, meta, keep, half, legacy_grid = [], [], [], [], []
    collection_s = time.perf_counter()
    for path in sorted(source.glob('*.mp4')):
        sampler = FrameSampler('fixed', 0.5)
        dedup = TemporalDeduplicator()
        long = not path.name.startswith('mall')
        for fr in iter_frames(path):
            second = round(fr.t, 3)
            if not sampler.offer(fr.t):
                continue
            if long and round(second * 2) % 180 != 0 and round(second * 2) not in {t * 2 for t in EXTRA_LONG_STAMPS}:
                continue
            idx = len(meta)
            half.append(idx)
            raw, pre = fr.rgb(), fr.rgb(max_side=ENCODE_SIDE)
            if round(second * 2) % 2 == 0:
                if not dedup.is_duplicate(fr.t, phash(pre)):
                    keep.append(idx)
                if round(second * 2) % 4 == 0:
                    legacy_grid.append(idx)
            frames.append((raw, pre))
            thumb = Image.fromarray(raw)
            thumb.thumbnail((420, 240))
            thumb.save(out / f'frame-{idx}.jpg', quality=92)
            meta.append({'video': path.name, 't': second, 'frame': f'frame-{idx}.jpg',
                         'one_second': round(second * 2) % 2 == 0})
    print('collected', Counter(m['video'] for m in meta), 'seconds', round(time.perf_counter()-collection_s, 2),
          flush=True)
    return frames, meta, keep, legacy_grid


def encode(model, frames, *, fast=False):
    model.fast_preprocess = fast
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    vectors = model.encode_arrays(frames, batch_size=16)
    return vectors, {'seconds': round(time.perf_counter()-t0, 3), 'frames': len(frames),
                     'peak_allocated_mib': round(torch.cuda.max_memory_allocated() / 2**20, 1)}


def crop_views(rgb):
    h, w = rgb.shape[:2]
    if w >= h:
        return [rgb[:, x:x+h] for x in (0, (w-h)//2, w-h)]
    return [rgb[y:y+w, :] for y in (0, (h-w)//2, h-w)]


def score_model(model, frames, *, siglip):
    variants = {'raw': QUERIES, 'photo': [f'a photo of {q}' for q in QUERIES],
                'sentence': [f'this is a photo of {q}.' for q in QUERIES]}
    text, times = {}, {}
    for key, prompts in variants.items():
        t0 = time.perf_counter()
        text[key] = model.encode_texts(prompts)
        times[key] = (time.perf_counter() - t0) * 1000 / len(prompts)
    text['blend'] = l2_normalize(text['raw'] + text['sentence'])
    inputs = [pre for _, pre in frames]
    originals = [raw for raw, _ in frames]
    native, native_cost = encode(model, inputs if siglip else originals)
    result = {'A-native' if siglip else 'D-clip-native': (native, native_cost)}
    if siglip:
        result['B-gpu'] = encode(model, inputs, fast=True)
        result['full-native'] = encode(model, originals)
        result['full-gpu'] = encode(model, originals, fast=True)
        views = [v for raw in originals for v in crop_views(raw)]
        cropped, cost = encode(model, views, fast=True)
        result['region-gpu'] = (cropped.reshape(len(originals), 3, -1), cost)
    else:
        result['clip-resized'] = encode(model, inputs)
    scores = {}
    for name, (vectors, cost) in result.items():
        item = scores[name] = {'cost': cost, 'text_batch_ms_per_query': times, 'scores': {}}
        for key, q in text.items():
            s = vectors @ q.T
            if vectors.ndim == 3:
                # Same parent timestamp for all views. Keep the strongest response.
                s = np.maximum(s.max(axis=1), result['full-gpu'][0] @ q.T)
            item['scores'][key] = s.T.tolist()
    if siglip:
        cos = np.sum(native * result['B-gpu'][0], axis=1)
        scores['B-gpu']['agreement'] = {'mean': float(cos.mean()), 'min': float(cos.min())}
    return scores


class LegacyPaths:
    def __init__(self, col, frames, camera=None):
        self.col, self.frames, self.camera = col, frames, camera

    def count(self):
        if self.camera:
            return len(self.col.get(where={'camera': self.camera}, include=[])['ids'])
        return self.col.count()

    def query(self, **kwargs):
        if self.camera:
            kwargs['where'] = {'camera': self.camera}
        result = self.col.query(**kwargs, include=['metadatas', 'distances'])
        for row in result['metadatas'][0]:
            filename = row['path'].replace('\\', '/').rsplit('/', 1)[-1]
            row['path'] = str(self.frames / filename)
        self.last = {row['path']: float(dist) for row, dist in zip(result['metadatas'][0], result['distances'][0])}
        return result


def legacy_run(source, out, model, selected=None):
    import chromadb
    from chromadb.config import Settings
    from chromadb.segment.impl.vector.local_persistent_hnsw import PersistentData

    spec = importlib.util.spec_from_file_location('frozen_v1_search', source / 'searcher.py')
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    legacy.load_runtime_dependencies()
    copied = out / 'v1-db-copy'
    if not copied.exists():
        shutil.copytree(source / 'security_db', copied)
    # The migrated legacy DB was written by a newer Chroma. In the scratch copy,
    # regenerate the equivalent default L2 HNSW configuration understood by 0.6.
    with sqlite3.connect(copied / 'chroma.sqlite3') as conn:
        conn.execute("UPDATE collections SET config_json_str=NULL WHERE config_json_str='{}'")
        dimension = conn.execute("SELECT dimension FROM collections WHERE name='video_vault'").fetchone()[0]
    for metadata in copied.glob('*/index_metadata.pickle'):
        state = pickle.loads(metadata.read_bytes())
        if isinstance(state, dict):
            data = PersistentData(dimension, state['total_elements_added'], state['id_to_label'],
                                  state['label_to_id'], state['id_to_seq_id'])
            metadata.write_bytes(pickle.dumps(data))
    col = chromadb.PersistentClient(path=str(copied), settings=Settings(anonymized_telemetry=False)).get_collection('video_vault')
    catalog = Counter(m['camera'] for m in col.get(include=['metadatas'])['metadatas'])
    item = {'camera_counts': dict(catalog), 'collection_metadata': col.metadata, 'queries': {}}
    for camera in [None, *sorted(k for k in catalog if k.startswith('mall'))]:
        scope = item['queries'][camera or 'all'] = {}
        wrapped = LegacyPaths(col, source / 'db_images', camera)
        for query in selected or QUERIES:
            began = time.perf_counter()
            matches = legacy.search_matches(query, collection=wrapped, model=model.model, processor=model.processor,
                                            device=torch.device('cuda'), output_path=out / 'v1-matches' / (camera or 'all'),
                                            top_k=100, threshold=0.80)
            scope[query] = {'latency_ms': 1000 * (time.perf_counter() - began), 'matches': [
                {'video': m['source'], 'timestamp': m['timestamp'], 'verification': m['score'],
                 'distance': wrapped.last[str(m['source_frame_path'])],
                 'frame': (m['result_path']).relative_to(out).as_posix()} for m in matches]}
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--legacy-only', action='store_true')
    parser.add_argument('--skip-legacy', action='store_true')
    parser.add_argument('--fp32', action='store_true')
    args = parser.parse_args()
    args.source = args.source.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    if not args.legacy_only:
        frames, meta, keep, legacy_grid = collect(args.source, args.out)
        siglip = build_encoder(SIGLIP, 'cuda', fp16=not args.fp32)
        sig = score_model(siglip, frames, siglip=True)
        raw = args.out / ('siglip-fp32.json' if args.fp32 else 'siglip.json')
        raw.write_text(json.dumps({'queries': QUERIES, 'meta': meta, 'dedup_keep': keep, 'legacy_grid': legacy_grid,
                                  'arms': sig, 'encoder': siglip.describe()}, indent=2), encoding='utf-8')
        del siglip
        torch.cuda.empty_cache()
        if args.fp32:
            return
    clip = HFClipEncoder(replace(get_spec('clip-vit-b32'), revision=CLIP_REVISION), 'cuda')
    if not args.legacy_only:
        clip_results = score_model(clip, frames, siglip=False)
        (args.out / 'clip.json').write_text(json.dumps({'arms': clip_results, 'encoder': clip.describe()}, indent=2),
                                          encoding='utf-8')
    if not args.skip_legacy:
        legacy = legacy_run(args.source, args.out, clip)
        (args.out / 'v1.json').write_text(json.dumps(legacy, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
