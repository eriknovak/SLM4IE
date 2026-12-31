r"""Train and score GLiNER models on each ModernBERT checkpoint for modernbert-corpus-length-slovenian.

The subcommands are run by `slm4ie/evaluation/gliner_training.py`, the code
modernbert-gliner-slovenian trained the pilot with (D3, M4):

- `smoke`: train the pilot briefly on GLiNER's span head and check that the
  training loss falls and the model predicts spans.
- `sweep`: rank five encoder learning rates per checkpoint on pooled validation in Round 2.
- `repredict --set NAME`: apply one Round 3 prompt to the saved Round 2 models. Scratch checks the first pilot seed.
- `train`: train each checkpoint at its selected settings once per seed;
  save each model and its predictions on every validation and test split, each
  span with its score down to the prediction floor, so the analysis picks each
  run's threshold on validation (D7).

Every setting comes from `configs/train-backbone.yaml` beside this script. Each
run sits on one GPU; with `--gpus` naming several, one worker per GPU splits the
backbones and seeds.

Args:
    smoke --backbones KEY ...    backbones to smoke-test; the config's smoke list when omitted
    sweep --backbones KEY ...    backbones to sweep encoder learning rates on Slovene validation
    train --backbones KEY ...    backbones to train; every backbone when omitted
    repredict --set NAME         Round 3 prompt set from repredictions (`--backbones` defaults to pilot on scratch)
    --training-data NAME         `pile-ner` (R1) or `suk` (R2) for smoke, sweep, and train
    --seed-set NAME              `default` (R1) or `r2` (R2) for train
    --round NAME                 experiment round tag: `R1`, `R2`, or `R3`
    --gpus IDS                   comma-separated GPU ids, e.g. 0,1; one worker per GPU
    --tier NAME                  scratch for a test run, tracked for a run a conclusion cites

Example, the margin's calibration runs on the local GPU (D6):

    MLFLOW_TRACKING_URI=http://localhost:5555 uv run --group evaluation \
        python experiments/programmes/slovene-encoders/2026-12-11-modernbert-corpus-length-slovenian/train_gliner.py \
        --gpus 0 --tier scratch train --backbones pilot pilot-half
"""

import argparse
import logging
import sys

from slm4ie.evaluation.gliner_training import GlinerExperiment, run

# ===============================
# Logging
# ===============================

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# ===============================
# Main function
# ===============================


def get_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--gpus", help="comma-separated GPU ids, e.g. 0,1; one worker per GPU")
    parser.add_argument("--tier", choices=["scratch", "tracked"], default="scratch", help="the run tier tag")
    commands = parser.add_subparsers(dest="command", required=True)
    parser.add_argument("--round", choices=["R1", "R2", "R3"])
    predict = commands.add_parser("repredict", help="predict test splits using saved Round 2 models")
    predict.add_argument("--set", dest="prediction_set", required=True, help="prompt set from repredictions")
    predict.add_argument("--backbones", nargs="+", help="saved checkpoints, defaulting to the pilot for scratch")
    smoke = commands.add_parser("smoke", help="smoke-test a backbone on the span head")
    smoke.add_argument("--backbones", nargs="+", help="backbones to smoke-test; the config's smoke list when omitted")
    train = commands.add_parser("train", help="train each checkpoint over seeds")
    train.add_argument("--backbones", nargs="+", help="backbones to train; every backbone when omitted")
    train.add_argument("--seed-set", choices=["default", "r2"])
    sweep = commands.add_parser("sweep", help="rank encoder learning rates on Slovene validation")
    sweep.add_argument("--backbones", nargs="+", help="default to all four Round 2 checkpoints")
    for command in (train, smoke, sweep):
        command.add_argument("--training-data", choices=["pile-ner", "suk"])
    args = parser.parse_args()
    if args.command == "repredict":
        if args.round != "R3":
            parser.error("repredict requires --round R3")
        if args.tier == "scratch":
            args.backbones = args.backbones or ["pilot"]
        args.training_data = "suk"
        args.seed_set = None
        return args
    if args.round == "R3":
        parser.error("Round 3 only supports repredict")
    slovene = (
        args.command == "sweep"
        or args.round == "R2"
        or args.training_data == "suk"
        or getattr(args, "seed_set", None) == "r2"
    )
    args.round = args.round or ("R2" if slovene else "R1")
    args.training_data = args.training_data or ("suk" if slovene else "pile-ner")
    args.seed_set = getattr(args, "seed_set", None) or ("r2" if slovene else "default")
    if slovene and (args.round, args.training_data, args.seed_set) != ("R2", "suk", "r2"):
        parser.error("Round 2 requires SUK training and the r2 seed set")
    return args


def main(args: argparse.Namespace) -> None:
    """Run the subcommand for this experiment.

    Args:
        args: Parsed command-line arguments.

    Raises:
        SystemExit: With the exit code of the runs.
    """
    sys.exit(
        run(
            GlinerExperiment.from_script(__file__, round=args.round),
            args.command,
            training_data=args.training_data,
            prediction_set=getattr(args, "prediction_set", None),
            seed_set=args.seed_set,
            backbones=args.backbones,
            gpus=args.gpus,
            worker_command=[sys.executable, *sys.argv],
            tier=args.tier,
        )
    )


if __name__ == "__main__":
    main(get_args())
