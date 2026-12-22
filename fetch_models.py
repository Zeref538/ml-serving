"""Download the model files named in models.lock and check every one.

The release is a fixed copy of one Hangin' training run. Hangin' retrains each
month and overwrites its own files, so building from there would change this API
without a commit. A pickle can run code when it loads, so a file whose
fingerprint does not match is refused.
"""
import concurrent.futures as cf
import hashlib
import pathlib
import urllib.request

HERE = pathlib.Path(__file__).parent


def fetch(line, folder, base):
    want, name = line.split()
    path = folder / name
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != want:
        with urllib.request.urlopen(f"{base}/{name}", timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != want:
            raise SystemExit(f"{name} does not match models.lock, not saving it")
        path.write_bytes(data)
    return name


def main(folder=HERE / "models", lock=HERE / "models.lock"):
    base, *lines = lock.read_text().split("\n")
    lines = [x for x in lines if x.strip()]
    folder.mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(6) as pool:
        names = list(pool.map(lambda x: fetch(x, folder, base.strip()), lines))
    print(f"{len(names)} model files match models.lock")


if __name__ == "__main__":
    main()
