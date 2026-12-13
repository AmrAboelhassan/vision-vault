"""Create private, local inspection sheets from the authorized source videos."""

import argparse
from pathlib import Path

import cv2
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for source in sorted(args.source.glob('*.mp4')):
        cap = cv2.VideoCapture(str(source))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        print(source.name, duration, fps, flush=True)
        interval = 1 if duration < 90 else 90
        stamps = list(range(0, int(duration) + 1, interval))
        for page in range(0, len(stamps), 24):
            chunk = stamps[page:page + 24]
            sheet = Image.new('RGB', (4 * 320, ((len(chunk) + 3) // 4) * 202), '#16181d')
            draw = ImageDraw.Draw(sheet)
            for i, stamp in enumerate(chunk):
                cap.set(cv2.CAP_PROP_POS_MSEC, stamp * 1000)
                ok, frame = cap.read()
                if not ok:
                    continue
                im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                im.thumbnail((320, 178), Image.Resampling.LANCZOS)
                x, y = i % 4 * 320, i // 4 * 202
                sheet.paste(im, (x, y))
                draw.text((x + 6, y + 182), f'{source.name}  {stamp}s', fill='white')
            sheet.save(args.out / f'{source.stem}-{page // 24}.jpg', quality=92)
        cap.release()


if __name__ == '__main__':
    main()
