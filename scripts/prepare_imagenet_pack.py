#!/usr/bin/env python3
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Pack ImageNetV2 webdataset shards into uint8 224x224x3 crops plus labels.

The pack is what both the x86 reference run and the RISC-V run consume, so
JPEG decoding and resizing happen exactly once, here.  Any Top-1 difference
between the two runs then comes from the kernels rather than from the two
machines decoding the same JPEG slightly differently.

Pre-processing is the standard ImageNet evaluation transform used by the
MobileNet and EfficientNet-Lite graphs: resize the shorter side to 256 with
bilinear filtering, then take the central 224x224 crop.  Per-model
normalisation is NOT applied here; imagenet_topk_eval applies it from each
model's own input tensor type and quantisation parameters.
"""
import argparse
import io
import pathlib
import tarfile

import numpy as np
from PIL import Image

SIDE = 224
RESIZE_SHORT = 256


def center_crop(image):
    image = image.convert("RGB")
    width, height = image.size
    scale = RESIZE_SHORT / min(width, height)
    resized = image.resize(
        (round(width * scale), round(height * scale)), Image.BILINEAR)
    left = (resized.width - SIDE) // 2
    top = (resized.height - SIDE) // 2
    return np.asarray(resized.crop((left, top, left + SIDE, top + SIDE)),
                      dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", nargs="+", required=True)
    parser.add_argument("--out_pack", required=True)
    parser.add_argument("--out_labels", required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    pack = open(args.out_pack, "wb")
    labels = []
    for shard in args.shards:
        with tarfile.open(shard) as archive:
            members = {}
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                stem, _, ext = member.name.rpartition(".")
                members.setdefault(stem, {})[ext] = member
            for stem in sorted(members):
                entry = members[stem]
                image_ext = next((e for e in ("jpg", "jpeg", "png", "webp")
                                  if e in entry), None)
                if image_ext is None or "cls" not in entry:
                    continue
                label = int(archive.extractfile(entry["cls"]).read().strip())
                blob = archive.extractfile(entry[image_ext]).read()
                crop = center_crop(Image.open(io.BytesIO(blob)))
                if crop.shape != (SIDE, SIDE, 3):
                    continue
                pack.write(crop.tobytes())
                labels.append(label)
                if args.limit and len(labels) >= args.limit:
                    break
        if args.limit and len(labels) >= args.limit:
            break
    pack.close()
    pathlib.Path(args.out_labels).write_text(
        "\n".join(str(v) for v in labels) + "\n")
    print(f"images={len(labels)} pack={args.out_pack} "
          f"bytes={len(labels) * SIDE * SIDE * 3}")


if __name__ == "__main__":
    main()
