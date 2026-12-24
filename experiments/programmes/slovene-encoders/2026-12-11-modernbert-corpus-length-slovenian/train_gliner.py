r"""Train and score GLiNER models on each ModernBERT checkpoint for modernbert-corpus-length-slovenian.

Both subcommands are run by `slm4ie/evaluation/gliner_training.py`, the code
modernbert-gliner-slovenian trained the pilot with (D3, M4):

- `smoke`: train the pilot briefly on GLiNER's span head and check that the
  training loss falls and the model predicts spans.
- `train`: train each checkpoint at the pilot's picked settings once per seed;
  save each model and its predictions on every validation and test split, each
  span with its score down to the prediction floor, so the analysis picks each
  run's threshold on validation (D7).

Every setting comes from `configs/train-backbone.yaml` beside this script. Each
run sits on one GPU; with `--gpus` naming several, one worker per GPU splits the
backbones and seeds.

Args:
    smoke --backbones KEY ...    backbones to smoke-test; the config's smoke list when omitted
    train --backbones KEY ...    backbones to train; every backbone when omitted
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
# Defaults
# ===============================

EXPERIMENT = GlinerExperiment.from_script(__file__, round="R1")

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
    smoke = commands.add_parser("smoke", help="smoke-test a backbone on the span head")
    smoke.add_argument("--backbones", nargs="+", help="backbones to smoke-test; the config's smoke list when omitted")
    train = commands.add_parser("train", help="train each checkpoint over seeds")
    train.add_argument("--backbones", nargs="+", help="backbones to train; every backbone when omitted")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Run the subcommand for this experiment.

    Args:
        args: Parsed command-line arguments.

    Raises:
        SystemExit: With the exit code of the runs.
    """
    sys.exit(
        run(
            EXPERIMENT,
            args.command,
            backbones=args.backbones,
            gpus=args.gpus,
            worker_command=[sys.executable, *sys.argv],
            tier=args.tier,
        )
    )


if __name__ == "__main__":
    main(get_args())
