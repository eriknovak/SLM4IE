r"""Train and score GLiNER models on the ModernBERT pilot for modernbert-gliner-slovenian.

One subcommand per step; all but the first are run by
`slm4ie/evaluation/gliner_training.py`, the code gliner-backbones-slovenian
trained its encoders with (D1):

- `check-tokenizer`: check that the pilot's tokenizer, as GLiNER loads it, gives
  each word of a Slovene sentence the tokens it had in pretraining (M1).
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
    check-tokenizer                     writes interim/checks/tokenizer.json in the data folder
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
import json
import logging

from slm4ie.evaluation.gliner_training import PILE_NER, TRAINING_DATA, GlinerExperiment, build_model, run
from slm4ie.utils.config import load_yaml

# ===============================
# Logging
# ===============================

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

EXPERIMENT = GlinerExperiment.from_script(__file__)
PILOT = "modernbert-pilot"
# a Slovene sentence with names, split into words as GLiNER splits it
PROBE_WORDS = ["Ana", "Novak", "živi", "v", "Ljubljani", "in", "dela", "za", "Univerzo", "v", "Mariboru", "."]

# ===============================
# Helpers
# ===============================


def check_tokenizer() -> bool:
    """Check that GLiNER's tokenizer for the pilot gives each word its pretraining tokens (M1).

    Builds the GLiNER model on the pilot as training does, then tokenizes the
    probe sentence twice: split into words, as GLiNER reads it, and whole, as
    pretraining read it. The pilot's tokenizer marks a word's leading space, so
    the two must give the same tokens. Writes both and the verdict to
    `interim/checks/tokenizer.json` in the experiment's data folder.

    Returns:
        Whether the two tokenizations agree.
    """
    config = load_yaml(EXPERIMENT.config_path)
    tokenizer = build_model(config, PILOT, EXPERIMENT.data_dir, seed=0).data_processor.transformer_tokenizer
    split = tokenizer(PROBE_WORDS, is_split_into_words=True, add_special_tokens=False)["input_ids"]
    whole = tokenizer(" ".join(PROBE_WORDS), add_special_tokens=False)["input_ids"]
    result = {
        "passed": split == whole,
        "add_prefix_space": getattr(tokenizer, "add_prefix_space", None),
        "split_tokens": tokenizer.convert_ids_to_tokens(split),
        "whole_tokens": tokenizer.convert_ids_to_tokens(whole),
    }
    path = EXPERIMENT.data_dir / "interim" / "checks" / "tokenizer.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("tokenizer check passed=%s written to %s", result["passed"], path)
    return result["passed"]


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
    commands.add_parser("check-tokenizer", help="check the pilot's tokenizer as GLiNER loads it")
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

    Raises:
        SystemExit: If the tokenizer check fails.
    """
    if args.command == "check-tokenizer":
        if not check_tokenizer():
            raise SystemExit("the pilot's tokenizer splits words differently from pretraining")
        return
    run(
        EXPERIMENT,
        args.command,
        backbones=getattr(args, "backbones", None),
        gpus=args.gpus,
        tier=args.tier,
        training_data=getattr(args, "training_data", PILE_NER),
    )


if __name__ == "__main__":
    main(get_args())
