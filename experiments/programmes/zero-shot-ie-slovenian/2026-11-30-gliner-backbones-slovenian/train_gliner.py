r"""Train and score GLiNER models per backbone for gliner-backbones-slovenian.

One subcommand per step of the pipeline, each run by `slm4ie/evaluation/gliner_training.py`:

- `smoke`: train each decoder briefly on GLiNER's streaming span head and
  report whether the training loss falls and the model predicts spans (D6, M1).
- `search`: one Optuna study per backbone over its training settings, each
  trial scored on the pooled ssj500k and SUK validation windows (D7, M2).
- `train`: train each backbone at its study's best settings once per seed,
  save the model and its predictions on every validation and test split
  (D5, M3, M4).
- `score-released`: score the public multilingual GLiNER as released (D10, M5).

Validation splits are scored inside the runs; test predictions are saved as
MLflow artifacts and scored only by `analysis.py`, after the pick (D3).

Every setting comes from `configs/train-backbone.yaml` beside this script. Each
run sits on one GPU, so its batch is the same on any machine (D12). With `--gpus`
naming several GPUs the script starts one worker per GPU: workers share a
study's trials, and split the backbones and seeds of `smoke` and `train`.

Args:
    smoke --backbones KEY ...           backbones to smoke-test; the config's smoke list when omitted
    search --backbones KEY ...          backbones to tune; every backbone when omitted
    train --backbones KEY ...           backbones to train; every backbone when omitted
    train --seed-set NAME               default (3 seeds) or compared (5 seeds, the pick's pair);
                                        seeds with a finished run of the tier are skipped
    train --training-data NAME          pile-ner, or pile-ner+suk for the second comparison (M4)
    --config PATH                       the experiment config
    --data-dir PATH                     the experiment's data folder
    --gpus IDS                          comma-separated GPU ids, e.g. 2,3; one worker per GPU
    --tier NAME                         scratch for a test run, tracked for a run a conclusion cites

Run it with:

    ~/.claude/skills/exp/scripts/tracking-env.sh --study gliner-backbones-slovenian -- uv run --group evaluation \
        python experiments/programmes/zero-shot-ie-slovenian/2026-11-30-gliner-backbones-slovenian/train_gliner.py \
        --gpus 0 search --backbones xlm-r-base

and on the two-GPU host, with the MLflow server reachable and a journal file for the shared study:

    MLFLOW_TRACKING_URI=http://<server>:5555 OPTUNA_STORAGE=/abs/path/optuna.journal uv run --group evaluation \
        python experiments/programmes/zero-shot-ie-slovenian/2026-11-30-gliner-backbones-slovenian/train_gliner.py \
        --gpus 2,3 --tier tracked search --backbones gams-1b
"""

import argparse
import logging
import sys
from pathlib import Path

from slm4ie.evaluation.gliner_training import PILE_NER, TRAINING_DATA, GlinerExperiment, run

# ===============================
# Logging
# ===============================

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# ===============================
# Defaults
# ===============================

EXPERIMENT = GlinerExperiment.from_script(__file__)

# ===============================
# Main function
# ===============================


def get_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--config", type=Path, default=EXPERIMENT.config_path, help="the experiment config")
    parser.add_argument("--data-dir", type=Path, default=EXPERIMENT.data_dir, help="the experiment's data folder")
    parser.add_argument("--gpus", help="comma-separated GPU ids, e.g. 2,3; one worker per GPU")
    parser.add_argument("--tier", choices=["scratch", "tracked"], default="scratch", help="the run tier tag")
    commands = parser.add_subparsers(dest="command", required=True)
    smoke_parser = commands.add_parser("smoke", help="smoke-test decoders on the streaming span head")
    smoke_parser.add_argument("--backbones", nargs="+", help="backbone keys; the config's smoke list when omitted")
    search_parser = commands.add_parser("search", help="tune each backbone's training settings")
    search_parser.add_argument("--backbones", nargs="+", help="backbone keys; every backbone when omitted")
    train_parser = commands.add_parser("train", help="train each backbone at its tuned settings over seeds")
    train_parser.add_argument("--backbones", nargs="+", help="backbone keys; every backbone when omitted")
    train_parser.add_argument(
        "--seed-set", choices=["default", "compared"], help="the config's seed list; compared for pile-ner+suk"
    )
    train_parser.add_argument("--training-data", choices=TRAINING_DATA, default=PILE_NER, help="training records")
    commands.add_parser("score-released", help="score the public multilingual GLiNER as released")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Run the subcommand for this experiment.

    Args:
        args: Parsed command-line arguments.
    """
    exit_code = run(
        EXPERIMENT,
        args.command,
        config_path=args.config,
        data_dir=args.data_dir,
        backbones=getattr(args, "backbones", None),
        gpus=args.gpus,
        worker_command=[sys.executable, *sys.argv],
        tier=args.tier,
        seed_set=getattr(args, "seed_set", None),
        training_data=getattr(args, "training_data", PILE_NER),
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main(get_args())
