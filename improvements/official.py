"""Evaluate the validation-selected fusion with the original official-test scorer."""

import argparse

from tsgr.evaluate import evaluate
from tsgr.exp import read_config
from tsgr.io import file_hash, read_json
from tsgr.retrieve import result_path

from .fusion import RRF_K, VARIANTS
from .run import GR_MODE, OUTPUT, SEED, SOURCE, emit, generate, labeled_requests, link_inputs


def run():
    selection_path = OUTPUT / "selection.json"
    selection = read_json(selection_path)
    weights = tuple(selection["weights"])
    chosen = next((name for name, value in VARIANTS.items() if weights == value), None)
    if not chosen or selection["chosen"] != f"{chosen}-{SEED}":
        raise ValueError("No fusion configuration was frozen by the validation experiment.")
    root = OUTPUT / "official-test"
    link_inputs(SOURCE, root, "test")
    cfg = read_config("configs/lite_ablations_seed42.yaml")
    cfg["output"] = str(root)
    rows = labeled_requests(root, "test")
    for baseline in ("bge", "bm25"):
        dest = result_path(root, baseline, SEED, "test")
        source = result_path(SOURCE, baseline, SEED, "test").resolve(strict=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink() and dest.resolve() == source:
            continue
        dest.symlink_to(source, target_is_directory=True)
    dense = result_path(root, "bge", SEED, "test") / "candidates.parquet"
    gr = result_path(SOURCE, GR_MODE, SEED, "test") / "candidates.parquet"
    history_path = OUTPUT / "history/index.json"
    history = read_json(history_path)
    provenance = {"frozen_validation_selection": file_hash(selection_path),
                  "dense_input": file_hash(dense), "gr_input": file_hash(gr),
                  "training_history": file_hash(history_path), "rrf_k": RRF_K, "weights": weights}
    emit(result_path(root, chosen, SEED, "test"), provenance, generate(rows, dense, gr, history, weights))
    evaluate(cfg, ["bm25", "bge", chosen], [SEED], "test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True,
                        help="Run the frozen configuration once on the official split.")
    parser.parse_args()
    run()
