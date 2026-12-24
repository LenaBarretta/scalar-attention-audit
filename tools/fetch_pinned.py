"""Fetch pinned model revisions and check all eight hashes from paper/fetch.py.

Use python3 -IBS tools/fetch_pinned.py in a checkout. The default destination
is paper/test/. Project Gutenberg's URLs are mutable. If a text changes,
restore a matching local copy before regenerating the empirical tables.
"""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

PINS = {
    "google/bert_uncased_L-2_H-128_A-2": "30b0a37ccaaa32f332884b96992754e246e48c5f",
    "gaunernst/bert-mini-uncased": "0772d26477d98b5896774fa570b581100fb60dcc",
}


def pinned(url):
    if url.startswith("https://www.gutenberg.org/"):
        return url
    for repo, revision in PINS.items():
        prefix = f"https://huggingface.co/{repo}/resolve/"
        if url.startswith(prefix + "main/"):
            return prefix + revision + "/" + url.removeprefix(prefix + "main/")
    raise ValueError(f"Unexpected source in paper/fetch.py: {url}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, help="Custom input directory")
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1] / "paper" / "fetch.py"
    spec = spec_from_file_location("paper_fetch", source)
    snapshot = module_from_spec(spec)
    spec.loader.exec_module(snapshot)
    if args.inputs is not None:
        snapshot.root = args.inputs
    snapshot.items = {name: (pinned(url), digest)
                      for name, (url, digest) in snapshot.items.items()}
    try:
        snapshot.fetch()
    except ValueError as err:
        parser.error(f"{err} Restore the original input with the recorded SHA-256.")


if __name__ == "__main__":
    main()
