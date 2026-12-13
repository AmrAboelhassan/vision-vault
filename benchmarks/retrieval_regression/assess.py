"""Score reviewed footage and build an offline, image-backed report."""

import argparse
from collections import defaultdict
from html import escape
import json
from pathlib import Path

import cv2
import numpy as np

from compare import EXTRA_LONG_STAMPS, LABELS, QUERIES
from vision_vault.retrieval.grouping import group_hits


def relevant(query, video, stamp):
    feature = LABELS['queries'][query][0]
    values = LABELS[video].get(feature, [])
    if video.startswith('mall'):
        # Use only confirmed spans. Values just outside a labeled clothing interval can
        # include distant, ambiguous tops. Marking those unknown avoids inventing negatives.
        if any(a - 0.06 <= stamp <= b + 0.06 for a, b in values):
            return True
        if feature in ('green shirt', 'red shirt', 'red', 'green', 'blue', 'blue escalator'):
            return None
        return False
    nearest_grid = round(stamp)
    if abs(stamp - nearest_grid) > 0.07 or (nearest_grid % 90 and nearest_grid not in EXTRA_LONG_STAMPS):
        return None
    if feature in ('green shirt', 'red shirt', 'red', 'green', 'blue', 'blue escalator') and nearest_grid not in values:
        return None
    return nearest_grid in values


def label_text(value):
    return {True: 'verified relevant', False: 'reviewed negative', None: 'unjudged'}[value]


def metrics(query, rows, order, accepted):
    labels = [relevant(query, r['video'], r['t']) for r in rows]
    known = {i for i, label in enumerate(labels) if label is True}
    judged_top = [labels[i] for i in order[:5] if labels[i] is not None]
    covered = set(accepted) & known
    # Physical runs of verified frames sharing an event. Long samples are separated by 90s.
    runs = []
    for i in sorted(known, key=lambda j: (rows[j]['video'], rows[j]['t'])):
        if runs and rows[runs[-1][-1]]['video'] == rows[i]['video'] and rows[i]['t'] - rows[runs[-1][-1]]['t'] < 1.1:
            runs[-1].append(i)
        else:
            runs.append([i])
    return {
        'hit1': int(bool(order) and order[0] in known) if known else None,
        'hit5': int(any(i in known for i in order[:5])) if known else None,
        'p5_judged': sum(judged_top) / len(judged_top) if judged_top else None,
        'n_judged_top5': len(judged_top),
        'frame_recall': len(covered) / len(known) if known else None,
        'segment_recall': sum(bool(set(r) & covered) for r in runs) / len(runs) if runs else None,
        'false_match': int(bool(accepted)) if labels and all(label is False for label in labels) else None,
        'verified_frames': len(known), 'accepted': len(accepted),
    }


def ordering(meta, scores, pool, cutoff, segment_ranking):
    frames = sorted(pool, key=lambda i: (-scores[i], meta[i]['video'], meta[i]['t']))
    accepted = [i for i in frames if cutoff is None or scores[i] >= cutoff]
    if not segment_ranking:
        return frames, accepted
    hits = [dict(row=i, video_id=meta[i]['video'], t=meta[i]['t'], t_start=meta[i]['t'], t_end=meta[i]['t'],
                 score=scores[i]) for i in accepted]
    segments = group_hits(hits, gap_s=3, pad_s=0.5)
    return [max(s.hits, key=lambda x: (x['score'], -x['t']))['row'] for s in segments], accepted


def hsv_trial(meta, out, html):
    """Whole-frame chromatic pixel coverage; no claim about the containing object."""
    scores = {color: [] for color in ('red', 'green', 'blue')}
    for i, row in enumerate(meta):
        if not row['one_second']:
            continue
        hsv = cv2.cvtColor(cv2.imread(str(out / row['frame'])), cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        visible = (s >= 95) & (v >= 60)
        masks = ((h <= 10) | (h >= 170), (h >= 37) & (h <= 90), (h >= 92) & (h <= 133))
        for color, mask in zip(scores, masks):
            scores[color].append((float((visible & mask).mean()), i))
    html.append('<h2>Whole-frame HSV trial</h2><p>Scores here are fractions of chromatic pixels.</p>')
    results = {}
    for query, values in scores.items():
        results[query] = []
        html.append(f'<p>{query}</p><div class="row">')
        for score, i in sorted(values, reverse=True)[:5]:
            row = meta[i]
            rel = relevant(query, row['video'], row['t'])
            results[query].append(dict(row, pixel_fraction=round(score, 5), relevant=rel))
            html.append(f'<figure><img loading="lazy" src="{row["frame"]}"><figcaption>{escape(row["video"])} '
                        f'{row["t"]:.2f}s<br><small>{score:.3f} · {label_text(rel)}</small></figcaption></figure>')
        html.append('</div>')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--copy-summary', type=Path)
    args = parser.parse_args()
    data = json.loads((args.out / 'siglip.json').read_text(encoding='utf-8'))
    arms = data['arms']
    for optional in ['clip.json', 'siglip-fp32.json']:
        path = args.out / optional
        if path.exists():
            for k, v in json.loads(path.read_text(encoding='utf-8'))['arms'].items():
                arms[k if optional == 'clip.json' else f'{k}-fp32'] = v
    arms['C-gpu-dedup'] = arms['B-gpu']
    arms['B-gpu-half-second'] = arms['B-gpu']
    arms['B-gpu-two-second'] = arms['B-gpu']
    meta = data['meta']
    groups = {'all': set(m['video'] for m in meta), 'mall': set(m['video'] for m in meta if m['video'].startswith('mall'))}
    groups.update({v: {v} for v in groups['all']})
    summary = defaultdict(dict)
    html = ['<!DOCTYPE html><meta charset=utf-8><title>Vision Vault local regression</title>',
            '<style>body{background:#171a20;color:#eee;font:15px system-ui;margin:28px}',
            'details{padding:7px;border-bottom:1px solid #414855}figure{margin:0}img{width:200px}',
            '.row{display:flex;gap:10px;flex-wrap:wrap;margin:8px 0 18px}small{color:#c9d0dd}</style>',
            '<h1>Vision Vault retrieval regression</h1>',
            '<p>All frames are local. Model scores are raw cosines within each arm. Unjudged results are excluded from judged precision.</p>']
    for scope, videos in groups.items():
        for arm, item in arms.items():
            pool = [i for i, r in enumerate(meta) if r['video'] in videos and r['one_second']]
            if arm == 'C-gpu-dedup':
                pool = [i for i in pool if i in data['dedup_keep']]
            if arm == 'B-gpu-half-second':
                pool = [i for i, r in enumerate(meta) if r['video'] in videos]
            if arm == 'B-gpu-two-second':
                pool = [i for i in pool if i in data['legacy_grid']]
            for prompt in item['scores']:
                key = f'{arm}/{prompt}'
                summary[scope][key] = {}
                for query, scores in zip(QUERIES, item['scores'][prompt]):
                    rank, _ = ordering(meta, scores, pool, None, False)
                    cutoff = 0.2919 if arm.startswith(('D-clip', 'clip-')) else 0.1266
                    strict, accepted = ordering(meta, scores, pool, cutoff, True)
                    # Denominator remains the original one-second reviewed pool even in dedup arms.
                    valid = {i for i, r in enumerate(meta) if r['video'] in videos and r['one_second']} | set(pool)
                    frame_set = [meta[i] for i in sorted(valid)]
                    mapping = {i: j for j, i in enumerate(sorted(valid))}
                    measure = lambda order, sel: metrics(query, frame_set, [mapping[i] for i in order], [mapping[i] for i in sel])
                    summary[scope][key][query] = {'top5': [dict(meta[i], score=round(scores[i], 5),
                                                               relevant=relevant(query, meta[i]['video'], meta[i]['t'])) for i in rank[:5]],
                                                  'rank': measure(rank, rank[:5]), 'strict': measure(strict, accepted),
                                                  'max_score': max(scores[i] for i in pool)}
    for scope, arm_rows in summary.items():
        if scope not in ('all', 'mall'):
            continue
        html.append(f'<h2>{escape(scope)}</h2>')
        for query in QUERIES:
            html.append(f'<details><summary>{escape(query)}</summary>')
            for arm in ('A-native/raw', 'B-gpu/raw', 'C-gpu-dedup/raw', 'D-clip-native/raw',
                        'D-clip-native/sentence', 'full-gpu/raw', 'full-gpu/sentence', 'region-gpu/raw', 'region-gpu/sentence'):
                if arm not in arm_rows:
                    continue
                html.append(f'<p>{escape(arm)}</p><div class="row">')
                for row in arm_rows[arm][query]['top5']:
                    html.append(f'<figure><img loading="lazy" src="{row["frame"]}"><figcaption>{escape(row["video"])} '
                                f'{row["t"]:.2f}s<br><small>{row["score"]:.5f} · {label_text(row["relevant"])}</small></figcaption></figure>')
                html.append('</div>')
            html.append('</details>')
    legacy_path = args.out / 'v1.json'
    hsv = hsv_trial(meta, args.out, html)
    if legacy_path.exists():
        legacy = json.loads(legacy_path.read_text(encoding='utf-8'))
        html.append('<h2>Original v1 exports from the frozen database</h2>')
        html.append(f'<p>Catalog {escape(str(legacy["camera_counts"]))}</p>')
        for query, record in legacy['queries']['all'].items():
            html.append(f'<details><summary>{escape(query)} · {len(record["matches"])} accepted</summary><div class="row">')
            for row in record['matches'][:5]:
                html.append(f'<figure><img loading="lazy" src="{escape(row["frame"])}"><figcaption>{escape(row["video"])} '
                            f'{escape(row["timestamp"])}<br><small>L2 distance {row["distance"]:.5f} · '
                            f'verification {row["verification"]:.3f}</small></figcaption></figure>')
            html.append('</div></details>')
    (args.out / 'index.html').write_text('\n'.join(html), encoding='utf-8')
    out = {'costs': {a: item['cost'] for a, item in arms.items()}, 'raw': summary}
    (args.out / 'metrics.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    brief = {'costs': out['costs'], 'agreement': arms['B-gpu']['agreement'], 'hsv_trial': hsv, 'summary': {}}
    for scope, xs in summary.items():
        brief['summary'][scope] = {}
        for key, rows in xs.items():
            arms_brief = brief['summary'][scope][key] = {}
            for split in ('dev', 'verify'):
                res = [v for q, v in rows.items() if LABELS['queries'][q][1] == split]
                bucket = arms_brief[split] = {}
                for behavior in ('rank', 'strict'):
                    bucket[behavior] = {}
                    for metric in ('hit1', 'hit5', 'p5_judged', 'frame_recall', 'segment_recall', 'false_match'):
                        vals = [m[behavior][metric] for m in res if m[behavior][metric] is not None]
                        if vals:
                            bucket[behavior][metric] = [round(float(np.mean(vals)), 3), len(vals)]
    if args.copy_summary:
        args.copy_summary.write_text(json.dumps(brief, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
