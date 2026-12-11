r"""Train and score GLiNER models on the ModernBERT pilot for modernbert-gliner-slovenian.

One subcommand per step, each run by `slm4ie/evaluation/gliner_training.py`, the
code gliner-backbones-slovenian trained its encoders with (D1):

- `smoke`: train the pilot briefly on GLiNER's span head and check that the
  training loss falls and the model predicts spans (M1).
- `search`: the pilot's Optuna study over its training settings, each trial
  scored on the pooled ssj500k and SUK validation windows (M2).
- `train`: train the pilot at its study's best settings, and SloBERTa at the
  fixed settings of its earlier runs, once per seed; save each model and its
  predictions on every validation and test split (M3, D3).

Every setting comes from `configs/train-backbone.yaml` beside this script. Each
run sits on one GPU. With `--gpus` naming several GPUs the script starts one
worker per GPU, which split the backbones and seeds of `train`; the study runs
on one GPU, as every earlier study did.

Args:
    smoke --backbones KEY ...           backbones to smoke-test; the config's smoke list when omitted
    search --backbones KEY ...          backbones to tune; modernbert-pilot
    train --backbones KEY ...           backbones to train; every backbone when omitted
    train --training-data NAME          pile-ner, or pile-ner+suk for the round an undecided C1 opens (D5)
    --gpus IDS                          comma-separated GPU ids, e.g. 0,3; one worker per GPU
    --tier NAME                         scratch for a test run, tracked for a run a conclusion cites

Run it on ijs-black with the MLflow server reachable and a journal file for the study:

    MLFLOW_TRACKING_URI=http://burger:5555 OPTUNA_STORAGE=/abs/path/optuna.journal uv run --group evaluation \
        python experiments/programmes/slovene-encoders/modernbert-gliner-slovenian/train_gliner.py \
        --gpus 0 --tier tracked search --backbones modernbert-pilot
"""

import argparse
import logging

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
    parser.add_argument("--gpus", help="comma-separated GPU ids, e.g. 0,3; one worker per GPU")
    parser.add_argument("--tier", choices=["scratch", "tracked"], default="scratch", help="the run tier tag")
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in [
        ("smoke", "smoke-test a backbone on the span head"),
        ("search", "tune a backbone's training settings"),
        ("train", "train each backbone over seeds"),
    ]:
        command_parser = commands.add_parser(command, help=help_text)
        command_parser.add_argument("--backbones", nargs="+", help="backbone keys of the config")
    commands.choices["train"].add_argument(
        "--training-data", choices=TRAINING_DATA, default=PILE_NER, help="training records"
    )
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Run the subcommand for this experiment.

    Args:
        args: Parsed command-line arguments.
    """
    run(
        EXPERIMENT,
        args.command,
        backbones=args.backbones,
        gpus=args.gpus,
        tier=args.tier,
        training_data=getattr(args, "training_data", PILE_NER),
    )


if __name__ == "__main__":
    main(get_args())
