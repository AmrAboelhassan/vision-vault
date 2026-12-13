"""`python -m vision_vault [serve|index|search]` entry point."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vision_vault")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="Run the API + UI server (loopback by default)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    i = sub.add_parser("index", help="Register and index local video files")
    i.add_argument("videos", nargs="+", type=Path)
    i.add_argument("--model", default=None)
    q = sub.add_parser("search", help="Text search from the command line")
    q.add_argument("query")
    q.add_argument("--model", default=None)
    q.add_argument("--threshold", type=float, default=None)
    q.add_argument("--policy", choices=["strict", "ranked"], default="strict")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.cmd == "serve":
        import uvicorn

        # Inside a container the server must bind 0.0.0.0; docker-compose publishes the port on the
        # host's 127.0.0.1 only. VV_IN_CONTAINER is set by the Dockerfile, not intended for native use.
        in_container = os.environ.get("VV_IN_CONTAINER") == "1" and args.host == "0.0.0.0"
        if args.host not in {"127.0.0.1", "localhost", "::1"} and not in_container:
            print("Refusing to bind a non-loopback address; LAN access is not authorised.", file=sys.stderr)
            return 2
        from .api.app import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")
        return 0

    from .retrieval.search import SearchRequest
    from .service import VaultService

    svc = VaultService()
    try:
        if args.cmd == "index":
            for v in args.videos:
                video, created = svc.register_file(v, v.name, move=False, source="cli")
                job = svc.enqueue_index(video["id"], args.model)
                print(f"{'registered' if created else 'existing'} {video['id']} {video['filename']} -> {job['id']}")
            svc.wait_idle(timeout=24 * 3600)
            for j in svc.db.list_jobs(len(args.videos)):
                print(j["id"], j["status"], j["message"])
        else:
            res = svc.search(SearchRequest(text=args.query, model_key=args.model or svc.settings.model_key,
                                           threshold=args.threshold, policy=args.policy))
            print(json.dumps({k: v for k, v in res.__dict__.items()}, indent=2, default=str))
    finally:
        svc.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
