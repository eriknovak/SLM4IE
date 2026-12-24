r"""Train and score GLiNER models on the ModernBERT pilot for modernbert-gliner-slovenian.

One subcommand per step; all but the first are run by
`slm4ie/evaluation/gliner_training.py`, the code gliner-backbones-slovenian
trained its encoders with (D1):

- `check-tokenizer`: check that every encoder weight of the pilot loads, and
  that the pilot's tokenizer, as GLiNER loads it, marks each word of a Slovene
  sentence with its leading space (M1).
- `smoke`: train the pilot briefly on GLiNER's span head and check that the
  training loss falls and the model predicts spans (M1).
- `search`: the pilot's Optuna study over its training settings, each trial
  scored on the pooled ssj500k and SUK validation windows (M2).
- `train`: train the pilot at its study's best settings, and SloBERTa at the
  fixed settings of its earlier runs, once per seed; save each model and its
  predictions on every validation and test split (M3, D3). With
  `--training-data pile-ner+suk` it adds the SUK training split, as round R2
  does (M5, D5).
- `repredict`: load an earlier round's saved models and predict every split
  again, with each span's score down to the prediction floor, as a set of the
  config's `repredictions` names: `val-threshold` re-predicts round 1's models
  so a threshold is picked on validation (M6, D8); `suk-prompt` re-predicts
  round 2's SUK-trained models with SlavicNER prompted by SUK's labels (M7, D9).

Every setting comes from `configs/train-backbone.yaml` beside this script. Each
run sits on one GPU. With `--gpus` naming several GPUs the script starts one
worker per GPU, which split the backbones and seeds of `train`; `search` takes
one GPU, as every earlier study did.

Args:
    check-tokenizer                     writes interim/checks/tokenizer.json in the data folder
    smoke --backbones KEY ...           backbones to smoke-test; the config's smoke list when omitted
    search --backbones KEY ...          backbones to tune; every backbone without fixed settings when omitted
    train --backbones KEY ...           backbones to train; every backbone when omitted
    train --training-data NAME          pile-ner, or pile-ner+suk to add the SUK training split
    train --seed-set NAME               default, compared or pilot_suk; compared with SUK, default otherwise
    repredict --set NAME                the config's re-prediction set: val-threshold or suk-prompt
    repredict --backbones KEY ...       backbones whose runs are re-predicted; every one when omitted
    --gpus IDS                          comma-separated GPU ids, e.g. 0,3; one worker per GPU
    --tier NAME                         scratch for a test run, tracked for a run a conclusion cites

Run it on ijs-black with the MLflow server reachable and a journal file for the study:

    MLFLOW_TRACKING_URI=http://<server>:5555 OPTUNA_STORAGE=/abs/path/optuna.journal uv run --group evaluation \
        python experiments/programmes/slovene-encoders/2026-12-11-modernbert-gliner-slovenian/train_gliner.py \
        --gpus 0 --tier tracked search --backbones modernbert-pilot
"""

import argparse
import json
import logging
import sys

from transformers import AutoModel

from slm4ie.evaluation.gliner_training import (
    PILE_NER,
    TRAINING_DATA,
    GlinerExperiment,
    build_model,
    prepare_backbone,
    run,
)
from slm4ie.utils.config import load_yaml

# ===============================
# Logging
# ===============================

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

EXPERIMENT = GlinerExperiment.from_script(__file__, round="R3")
PILOT = "modernbert-pilot"
# a Slovene sentence with names, split into words as GLiNER splits it
PROBE_WORDS = ["Ana", "Novak", "živi", "v", "Ljubljani", "in", "dela", "za", "Univerzo", "v", "Mariboru", "."]
PROBE_SENTENCE = "Ana Novak živi v Ljubljani in dela za Univerzo v Mariboru."
# the masked-language-model head's weights, the only ones the encoder may leave unused
HEAD_PREFIXES = ("head.", "decoder.", "lm_head.")

# ===============================
# Helpers
# ===============================


def check_tokenizer() -> bool:
    """Check that every encoder weight of the pilot loads and that each word keeps its leading space (M1).

    Loads the pilot's encoder alone and reads which weights went unused or
    missing: only the masked-language-model head may go unused. Then builds the
    GLiNER model on the pilot as training does and tokenizes the probe sentence
    split into words, as GLiNER reads it, and joined by single spaces; the two
    must give the same tokens. The natural sentence, with its full stop attached,
    is tokenized too and recorded beside them: GLiNER's word split gives every
    punctuation mark a leading space that pretraining saw only after a real
    space. Writes the result to `interim/checks/tokenizer.json` in the
    experiment's data folder.

    Returns:
        Whether every encoder weight loaded and the two tokenizations agree.
    """
    # load the encoder alone and read which weights it left out
    config = load_yaml(EXPERIMENT.config_path)
    folder = prepare_backbone(config, PILOT, EXPERIMENT.data_dir)
    _, loading = AutoModel.from_pretrained(folder, output_loading_info=True)
    unused = sorted(key for key in loading["unexpected_keys"] if not key.startswith(HEAD_PREFIXES))
    missing = sorted(loading["missing_keys"]) + sorted(key for key, *_ in loading["mismatched_keys"])

    # tokenize the probe sentence as GLiNER reads it and as plain text
    tokenizer = build_model(config, PILOT, EXPERIMENT.data_dir, seed=0).data_processor.transformer_tokenizer
    split = tokenizer(PROBE_WORDS, is_split_into_words=True, add_special_tokens=False)["input_ids"]
    spaced = tokenizer(" ".join(PROBE_WORDS), add_special_tokens=False)["input_ids"]
    natural = tokenizer(PROBE_SENTENCE, add_special_tokens=False)["input_ids"]

    # write the result
    result = {
        "passed": not unused and not missing and split == spaced,
        "missing_encoder_weights": missing,
        "unused_weights_outside_the_head": unused,
        "add_prefix_space": getattr(tokenizer, "add_prefix_space", None),
        "split_tokens": tokenizer.convert_ids_to_tokens(split),
        "spaced_tokens": tokenizer.convert_ids_to_tokens(spaced),
        "natural_tokens": tokenizer.convert_ids_to_tokens(natural),
    }
    path = EXPERIMENT.data_dir / "interim" / "checks" / "tokenizer.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("pilot check passed=%s written to %s", result["passed"], path)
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
    commands.add_parser("check-tokenizer", help="check the pilot's weights and tokenizer as GLiNER loads them")
    smoke = commands.add_parser("smoke", help="smoke-test a backbone on the span head")
    smoke.add_argument("--backbones", nargs="+", help="backbones to smoke-test; the config's smoke list when omitted")
    search = commands.add_parser("search", help="tune a backbone's training settings")
    search.add_argument("--backbones", nargs="+", help="backbones to tune; those without fixed settings when omitted")
    train = commands.add_parser("train", help="train each backbone over seeds")
    train.add_argument("--backbones", nargs="+", help="backbones to train; every backbone when omitted")
    train.add_argument("--training-data", choices=TRAINING_DATA, default=PILE_NER, help="the training records")
    train.add_argument(
        "--seed-set",
        choices=["default", "compared", "pilot_suk"],
        help="a seed list of the config; compared with SUK, default otherwise",
    )
    repredict = commands.add_parser("repredict", help="re-predict an earlier round's saved models at the floor")
    repredict.add_argument("--set", dest="prediction_set", required=True, help="a set of the config's repredictions")
    repredict.add_argument("--backbones", nargs="+", help="backbones whose runs are re-predicted; every one if omitted")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Run the subcommand for this experiment.

    Args:
        args: Parsed command-line arguments.

    Raises:
        SystemExit: If the pilot check fails, or with the exit code of the runs.
    """
    if args.command == "check-tokenizer":
        if not check_tokenizer():
            raise SystemExit("the pilot's weights or tokenizer fail the check; see interim/checks/tokenizer.json")
        return
    if args.command == "search" and args.gpus and "," in args.gpus:
        raise SystemExit(f"a study runs on one GPU, as every earlier study did; got --gpus {args.gpus}")
    sys.exit(
        run(
            EXPERIMENT,
            args.command,
            backbones=args.backbones,
            gpus=args.gpus,
            worker_command=[sys.executable, *sys.argv],
            tier=args.tier,
            seed_set=getattr(args, "seed_set", None),
            training_data=getattr(args, "training_data", PILE_NER),
            prediction_set=getattr(args, "prediction_set", None),
        )
    )


if __name__ == "__main__":
    main(get_args())
