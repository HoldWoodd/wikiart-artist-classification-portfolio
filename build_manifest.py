"""Reconstruct the notebook split from the original subset's filenames."""
import argparse
import csv
from pathlib import PurePosixPath
from zipfile import ZipFile

from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--output", default="samples.csv")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        paths = sorted({
            p.relative_to("WikiArt_128")
            for name in archive.namelist()
            if (p := PurePosixPath(name)).parts[:1] == ("WikiArt_128",)
            and len(p.parts) == 3
            and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            and not p.name.startswith(".")
        })
    artists = [p.parts[0] for p in paths]
    labels = {name: i for i, name in enumerate(sorted(set(artists)))}
    train, holdout = train_test_split(
        range(len(paths)), test_size=0.36, stratify=artists, random_state=42
    )
    validation, test = train_test_split(
        holdout, test_size=0.20 / 0.36,
        stratify=[artists[i] for i in holdout], random_state=42
    )
    partitions = {
        i: name
        for name, indices in (("train", train), ("validation", validation), ("test", test))
        for i in indices
    }
    with open(args.output, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("subset_path", "artist", "class_id", "split"))
        for i, path in enumerate(paths):
            artist = artists[i]
            writer.writerow((path.as_posix(), artist, labels[artist], partitions[i]))


if __name__ == "__main__":
    main()
