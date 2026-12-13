"""Record the installed-index baseline or corrected-index evidence, without re-embedding it."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from vision_vault.config import Settings
from vision_vault.models.registry import ModelRuntime
from vision_vault.retrieval.search import SearchRequest, search
from vision_vault.storage.db import MetaDB
from vision_vault.storage.vectors import VectorStore

QUERIES = ('red', 'green', 'blue', 'green shirt', 'red shirt', 'a person wearing a green shirt',
           'a person wearing a red shirt', 'monitor', 'computer monitor', 'a computer monitor',
           'a computer screen', 'people walking', 'a crowded shopping mall', 'escalator',
           'a person on a blue escalator', 'computer keyboard', 'an elephant in a forest',
           'a passenger airplane', 'a snow-covered ski slope', 'a sailboat on the ocean')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--model', default='siglip2-base-p16-224')
    parser.add_argument('--corrected', action='store_true')
    parser.add_argument('--staged-manifest', type=Path)
    args = parser.parse_args()
    cfg = Settings(data_dir=args.data)
    db, store = MetaDB(cfg.db_path), VectorStore(cfg.chroma_path)
    model = ModelRuntime('cuda', cfg.preprocess).get(args.model)
    col = store.collection(args.model)
    gens = db.active_generations(args.model)
    vids = {v['id']: v['filename'] for v in db.list_videos()}
    lookup = db
    if args.staged_manifest:
        manifest = json.loads(args.staged_manifest.read_text(encoding='utf-8'))
        gens = [dict(next(row for row in db.generations_for_video(g['video_id'])
                          if row['id'] == manifest[vids[g['video_id']]]['staged']),
                     filename=g['filename'], duration_s=g['duration_s']) for g in gens]

        class StagedView:
            def active_generations(self, model_key, video_ids):
                return [g for g in gens if not video_ids or g['video_id'] in video_ids]

        lookup = StagedView()
    out = {'generations': gens, 'collection': col.metadata, 'encoder': model.describe(), 'queries': {}}
    scopes = {'all': list(vids), 'mall': [i for i, v in vids.items() if v.startswith('mall')]}
    scopes.update({v: [i] for i, v in vids.items()})
    for scope, video_ids in scopes.items():
        result = out['queries'][scope] = {}
        ids = [g['id'] for g in gens if g['video_id'] in video_ids]
        if not ids:
            continue
        records = col.get(where={'generation_id': {'$in': ids}}, include=['embeddings', 'metadatas'])
        vecs = np.asarray(records['embeddings'], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1)
        out.setdefault('norms', {})[scope] = [float(norms.min()), float(norms.max())]
        for phrase in QUERIES:
            t0 = time.perf_counter()
            query = model.encode_texts([phrase])[0]
            ann = store.query(args.model, query, generation_ids=ids, n=300)
            ann_ms = (time.perf_counter() - t0) * 1000
            exact_scores = (vecs @ query) / norms / np.linalg.norm(query)
            order = np.argsort(-exact_scores, kind='stable')
            closest = {h['id']: h['score'] for h in ann}
            cutoff = model.spec.default_threshold
            request = SearchRequest(text=phrase, model_key=args.model, video_ids=video_ids)
            opts = dict(encoder=model, store=store, db=lookup, cfg=cfg.retrieval,
                        default_threshold=cutoff, extend_margin=model.spec.extend_margin)
            strict = search(request, **opts)
            ranked = None
            if args.corrected:
                request.policy = 'ranked'
                ranked = vars(search(request, **opts))
            result[phrase] = {
                'strict': vars(strict), 'ranked': ranked, 'ann_ms': ann_ms,
                'ann_top': ann[:5], 'exact_top': [dict(records['metadatas'][i], score=float(exact_scores[i]))
                                                for i in order[:5]],
                'top5_overlap': sum(records['ids'][i] in {h['id'] for h in ann[:5]} for i in order[:5]),
                'ann_exact_max_score_error': max(abs(closest[vid] - float(exact_scores[i]))
                                                  for i, vid in enumerate(records['ids']) if vid in closest),
                'ann_counts': {v: sum(h['video_id'] == i for h in ann) for i, v in vids.items()},
                'exact_best_rank_by_video': {v: next((rank for rank, row in enumerate(order, 1)
                                                      if records['metadatas'][row]['video_id'] == i), None)
                                             for i, v in vids.items()},
            }
        print(scope, [(q, result[q]['strict']['best_score'], result[q]['strict']['n_accepted_frames'])
                      for q in QUERIES], flush=True)
    args.out.write_text(json.dumps(out, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
