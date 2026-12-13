"""Make contact sheets of the actual installed-index and original v1 results."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from PIL import Image, ImageDraw

REVIEW = ('red', 'green', 'blue', 'green shirt', 'red shirt', 'a person wearing a green shirt',
          'a person wearing a red shirt', 'monitor', 'computer monitor', 'a computer screen',
          'people walking', 'a crowded shopping mall', 'escalator', 'an elephant in a forest',
          'a passenger airplane', 'a snow-covered ski slope', 'a sailboat on the ocean')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('controlled', type=Path)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    args = parser.parse_args()
    before = json.loads(args.before.read_text(encoding='utf-8'))
    after = json.loads(args.after.read_text(encoding='utf-8'))
    legacy = json.loads((args.controlled / 'v1.json').read_text(encoding='utf-8'))
    names = {g['video_id']: g['filename'] for g in before['generations']}
    groups = defaultdict(list)
    for query in REVIEW:
        old = before['queries']['all'][query]
        ranked = after['queries']['all'][query]['ranked']
        filtered = after['queries']['mall'][query]['ranked']
        v1 = legacy['queries']['all'][query]['matches']
        rows = [('Original v1 accepted', [(args.controlled / r['frame'], r['video'], r['timestamp'],
                                           f'L2 {r["distance"]:.4f} · verification {r["verification"]:.3f}') for r in v1[:5]]),
                ('Old v2 raw candidates', [(args.data / 'thumbs' / r['thumb'], names[r['video_id']],
                                             f'{r["t"]:.2f}', f'cosine {r["score"]:.5f}') for r in old['ann_top']]),
                ('New v2 Ranked, all four videos', []), ('New v2 Ranked, mall filter', [])]
        for (label, frames), v2 in zip(rows[2:], (ranked, filtered)):
            frames.extend((args.data / 'thumbs' / r['thumb'], names[r['video_id']], f'{r["peak_t"]:.2f}',
                           f'cosine {r["score"]:.5f}') for r in v2['segments'][:5])
        title = f'{query} · old strict {len(old["strict"]["segments"])} · new strict {len(after["queries"]["all"][query]["strict"]["segments"])}'
        groups[query] = rows
        w, image_h, row_h = 250, 141, 198
        canvas = Image.new('RGB', (5 * w, 38 + row_h * len(rows)), '#171a20')
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 8), title, fill='white', font_size=18)
        for j, (label, frames) in enumerate(rows):
            y = 38 + j * row_h
            draw.text((8, y), label, fill='white', font_size=15)
            if not frames:
                draw.text((8, y + 36), 'No exports.', fill='#aeb4c0', font_size=14)
            for i, (path, video, stamp, score) in enumerate(frames):
                with Image.open(path) as im:
                    im.thumbnail((w - 6, image_h))
                    canvas.paste(im.convert('RGB'), (i * w + 3, y + 21))
                draw.text((i * w + 6, y + image_h + 23), f'{video}   {stamp}s', fill='white', font_size=13)
                draw.text((i * w + 6, y + image_h + 39), score, fill='#aeb4c0', font_size=13)
        canvas.save(args.controlled / f'live-{REVIEW.index(query):02d}.jpg', quality=93)
    html = ['<!DOCTYPE html><meta charset=utf-8><title>Installed retrieval results</title>',
            '<style>body{background:#171a20;color:white;font:16px system-ui;margin:30px}img{max-width:100%}details{margin:12px}</style>',
            '<h1>Visually review original v1, old v2 and corrected v2</h1>']
    for i, query in enumerate(groups):
        html.append(f'<details><summary>{query}</summary><img loading="lazy" src="live-{i:02d}.jpg" alt="{query} comparisons"></details>')
    (args.controlled / 'installed.html').write_text('\n'.join(html), encoding='utf-8')


if __name__ == '__main__':
    main()
