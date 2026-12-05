"""Command line.

    translatent info FRAME                  list the models in a frame file
    translatent list                        list the released artifacts (frames, dictionaries, cached states)
    translatent fetch NAME [NAME ...]       download artifacts by path or group into ./artifacts, checking each file

Artifacts are files in a Hugging Face dataset repository (see release.json). While that repository is private, log in
first with `hf auth login` or set HF_TOKEN.
"""
import argparse
import hashlib
import json
import os
from importlib import resources


def release_index():
    with resources.files("translatent").joinpath("release.json").open() as f:
        return json.load(f)


def info(args):
    from .frame import Frame
    frame = Frame.load(args.frame)
    print(f"frame width {frame.width}, {len(frame.models)} models")
    for m in frame.models:
        hf = frame.model_info(m).get("hf", "")
        print(f"  {m:24s} width {frame.read_maps[m].shape[0]:5d}  block {frame.layers.get(m, '?'):>3}  {hf}")
    for k, v in frame.info.items():
        if k != "models":
            print(f"  {k}: {v}")


def list_artifacts(args):
    index = release_index()
    files = index["files"]
    print(f"from https://huggingface.co/datasets/{index['repo']}")
    for group in sorted({e["group"] for e in files.values()}):
        members = {k: e for k, e in files.items() if e["group"] == group}
        print(f"{group} ({len(members)} files, {sum(e['bytes'] for e in members.values()) / 1e9:.1f} GB)")
        for name, e in members.items():
            print(f"  {name:45s} {e['bytes'] / 1e6:10.1f} MB  {e['description']}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(args):
    from huggingface_hub import hf_hub_download
    index = release_index()
    files = index["files"]
    groups = {e["group"] for e in files.values()}
    unknown = [n for n in args.names if n not in files and n not in groups]
    if unknown:
        raise SystemExit(f"unknown artifact or group: {', '.join(unknown)} (see `translatent list`)")
    for name in [k for k, e in files.items() if k in args.names or e["group"] in args.names]:
        e = files[name]
        dst = os.path.join(args.to, name)
        if os.path.exists(dst) and sha256(dst) == e["sha256"]:
            print(f"have {name}")
            continue
        print(f"fetching {name} ({e['bytes'] / 1e6:.0f} MB)")
        got = hf_hub_download(index["repo"], name, repo_type=index["repo_type"], revision=index["revision"], local_dir=args.to)
        if sha256(got) != e["sha256"]:
            os.remove(got)
            raise SystemExit(f"{name}: checksum does not match, file removed")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="translatent")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("info", help="list the models in a frame file")
    p.add_argument("frame")
    p.set_defaults(run=info)
    p = sub.add_parser("list", help="list the released artifacts")
    p.set_defaults(run=list_artifacts)
    p = sub.add_parser("fetch", help="download artifacts by path or group")
    p.add_argument("names", nargs="+")
    p.add_argument("--to", default="artifacts", help="folder to download into (default: ./artifacts)")
    p.set_defaults(run=fetch)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
