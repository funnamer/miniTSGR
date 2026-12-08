import argparse
from pathlib import Path

import yaml

from .data import prepare
from .evaluate import evaluate
from .index import build_index
from .product import prepare_v3
from .retrieve import BASELINES, retrieve
from .rqvae import build_rqvae_index
from .train import DPO_MODES, MODES, V3, V3_DPO, V3_DPO_LISTWISE, fit


def read_config(path, *overrides):
    cfg = yaml.safe_load(Path(path).read_text())
    for override in overrides:
        cfg.update(yaml.safe_load(Path(override).read_text()))
    if cfg["profile"] not in ("smoke", "lite"):
        raise ValueError("Unknown experiment profile.")
    if (len(cfg["beams"]) != 3 or min(cfg["beams"]) <= 0 or cfg["cluster_capacity"] < 2
            or min(cfg["microbatch"], cfg["effective_batch"], cfg["epochs"], cfg["retrieval_batch"]) <= 0):
        raise ValueError("Invalid beam, cluster or training configuration.")
    for key in ("checkpoint_steps", "v3_validation_steps", "v3_presft_validation_requests"):
        if key in cfg and (type(cfg[key]) is not int or cfg[key] <= 0):
            raise ValueError(f"{key} must be a positive integer.")
    return cfg


def main():
    parser = argparse.ArgumentParser(description="TSGR reproduction on KuaiSearch-Lite")
    available_modes = MODES + BASELINES + ("rrf",)
    parser.add_argument("stage", choices=("prepare", "index", "rqvae-index", "dpo-pairs",
                                          "train", "retrieve", "evaluate"))
    parser.add_argument("--config", action="append", required=True,
                        help="Configuration file. Repeat to override earlier settings.")
    parser.add_argument("--mode", choices=available_modes, help="Mode for train or retrieve")
    parser.add_argument("--modes", nargs="+", choices=available_modes,
                        default=["a", "b", "c", *BASELINES], help="Runs to include in a report")
    parser.add_argument("--seed", type=int, help="Train/retrieve one seed or evaluate only that seed")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    if args.stage in ("train", "retrieve") and args.mode is None:
        parser.error("--mode is required for train and retrieve")
    if args.stage == "train" and args.mode not in MODES:
        parser.error("BM25, BGE and RRF require only the retrieve stage")
    if args.stage == "dpo-pairs" and args.mode is not None and args.mode not in DPO_MODES:
        parser.error("dpo-pairs requires a DPO mode")
    cfg = read_config(*args.config)
    uses_v3_mode = (args.stage == "dpo-pairs" or args.mode in V3
                    or (args.stage == "evaluate" and any(mode in V3 for mode in args.modes)))
    if uses_v3_mode and "v3_index" not in cfg:
        parser.error("V3 modes require the V3 experiment configuration.")
    if "v3_index" in cfg and (cfg["seed"] != 42 or cfg["seeds"] != [42] or args.seed not in (None, 42)):
        parser.error("The V3 experiment uses seed 42 only.")
    if args.stage == "prepare":
        (prepare_v3 if "v3_index" in cfg else prepare)(cfg)
    elif args.stage == "index":
        build_index(cfg)
    elif args.stage == "rqvae-index":
        build_rqvae_index(cfg, args.seed if args.seed is not None else cfg["seed"])
    elif args.stage == "dpo-pairs":
        seed = args.seed if args.seed is not None else cfg["seed"]
        if args.mode == V3_DPO_LISTWISE:
            from .listwise_dpo import prepare_training_lists

            prepare_training_lists(cfg, seed)
        else:
            from .dpo import prepare_pairs

            prepare_pairs(cfg, seed, args.mode or V3_DPO)
    elif args.stage == "train":
        fit(cfg, args.mode, args.seed if args.seed is not None else cfg["seed"])
    elif args.stage == "retrieve":
        retrieve(cfg, args.mode, args.seed if args.seed is not None else cfg["seed"], args.split)
    else:
        evaluate(cfg, args.modes, [args.seed] if args.seed is not None else cfg["seeds"], args.split)


if __name__ == "__main__":
    main()
