"""
Removes near duplicate images from the output of 01_process_images.py using pHash.
HyperKvasir is not preprocessed by the authors so there are many similar frames.

How it works:
  - compute a 64 bit pHash for every image
  - images with Hamming distance <= threshold go to the same group (union-find)
  - from each group we keep one image (labeled first, then brighter, then by
    image_id so the result is always the same)

No images are deleted, we only write a new list.

Output:
  dedup_log.csv       image_id, phash, group id, if it was kept
  train_deduped.txt   the final list for the DINOv2 dataloader
"""
import argparse
import csv
import time
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


POPCOUNT_TABLE = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint8)


def popcount64(arr_uint64):
    return POPCOUNT_TABLE[arr_uint64.view(np.uint8).reshape(-1, 8)].sum(axis=1)


def find_near_duplicate_pairs(hash_ints, threshold, num_bands=8):
    """
    Finds all pairs (i, j) with Hamming distance <= threshold.

    Comparing all pairs (n x n) is too slow for 100k images, so we split the hash
    in 8 bytes (bands) and only compare images that have the same value in a band.
    If two hashes differ in <= threshold bits and threshold < num_bands, at least
    one band is the same, so we dont miss any pair.
    """
    assert num_bands > threshold, "num_bands must exceed threshold for guaranteed recall"
    n = len(hash_ints)
    band_bytes = hash_ints.view(np.uint8).reshape(n, 8)  # one byte per band

    found_pairs = set()
    for band in range(num_bands):
        band_values = band_bytes[:, band]
        order = np.argsort(band_values, kind="stable")
        sorted_values = band_values[order]
        # images with the same value are next to each other after sorting
        boundaries = np.nonzero(np.diff(sorted_values))[0] + 1
        buckets = np.split(order, boundaries)
        for bucket in buckets:
            if len(bucket) < 2:
                continue
            bucket_hashes = hash_ints[bucket]
            # hamming distance between all images in the bucket
            xor = bucket_hashes[:, None] ^ bucket_hashes[None, :]
            dist = popcount64(xor.ravel()).reshape(xor.shape)
            ii, jj = np.nonzero((dist <= threshold) & (dist >= 0))
            for a, b in zip(ii, jj):
                if bucket[a] < bucket[b]:
                    found_pairs.add((int(bucket[a]), int(bucket[b])))
    return found_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--preprocessing-log", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--threshold", type=int, default=3, help="max Hamming distance for duplicates. 6 gave false positives when I checked visually, 3 looked fine")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    with open(args.preprocessing_log) as f:
        rows = [r for r in csv.DictReader(f) if r["kept"] == "True"]
    if args.limit:
        rows = rows[: args.limit]

    t0 = time.time()
    print(f"Computing pHash for {len(rows)} images...")
    hashes = []
    for i, row in enumerate(rows):
        path = args.images_dir / f"{row['image_id']}.jpg"
        with Image.open(path) as im:
            h = imagehash.phash(im, hash_size=8)  # 64-bit
        hashes.append(int(str(h), 16))
        if (i + 1) % 20000 == 0:
            print(f"  hashed {i + 1}/{len(rows)}")

    t_hash_done = time.time()
    print(f"  hashing done in {t_hash_done - t0:.1f}s")

    hash_ints = np.array(hashes, dtype=np.uint64)

    print("Finding near-duplicate candidate pairs via LSH banding...")
    pairs = find_near_duplicate_pairs(hash_ints, args.threshold, num_bands=8)
    print(f"  found {len(pairs)} pairs within Hamming distance {args.threshold} "
          f"in {time.time() - t_hash_done:.1f}s")

    uf = UnionFind(len(rows))
    for i, j in pairs:
        uf.union(i, j)

    groups = {}
    for i in range(len(rows)):
        root = uf.find(i)
        groups.setdefault(root, []).append(i)

    def rep_key(idx):
        row = rows[idx]
        source_rank = 0 if row["source"] == "labeled" else 1
        lum = float(row["mean_luminance"]) if row["mean_luminance"] else 0.0
        return (source_rank, -lum, row["image_id"])

    dedup_rows = []
    kept_ids = []
    for group_id, indices in groups.items():
        indices_sorted = sorted(indices, key=rep_key)
        representative_idx = indices_sorted[0]
        for idx in indices:
            is_rep = idx == representative_idx
            dedup_rows.append(
                {
                    "image_id": rows[idx]["image_id"],
                    "phash": format(hashes[idx], "016x"),
                    "dup_group_id": group_id,
                    "group_size": len(indices),
                    "is_representative": is_rep,
                }
            )
            if is_rep:
                kept_ids.append(rows[idx]["image_id"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "dedup_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "phash", "dup_group_id", "group_size", "is_representative"])
        writer.writeheader()
        writer.writerows(dedup_rows)

    with open(args.output_dir / "train_deduped.txt", "w") as f:
        for image_id in sorted(kept_ids):
            f.write(f"images/{image_id}.jpg\n")

    dup_groups = [g for g in groups.values() if len(g) > 1]
    removed = len(rows) - len(kept_ids)
    print("\n" + "=" * 60)
    print("DEDUP SUMMARY")
    print("=" * 60)
    print(f"Input images:        {len(rows)}")
    print(f"Duplicate groups (size > 1): {len(dup_groups)}")
    print(f"Images removed:      {removed} ({100 * removed / len(rows):.2f}%)")
    print(f"Final corpus size:   {len(kept_ids)}")
    print(f"Output: {args.output_dir}")


if __name__ == "__main__":
    main()
