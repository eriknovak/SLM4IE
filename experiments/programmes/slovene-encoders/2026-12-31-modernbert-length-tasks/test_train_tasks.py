"""Hand-scored examples for the evaluation pipeline."""

from train_tasks import score_documents


def test_entity_counts_keep_nested_reference_and_require_matching_type():
    rows = [dict(document="doc", spans=[dict(start=1, end=4, label="PER"), dict(start=6, end=9, label="LOC")])]
    predictions = [[dict(start=0, end=4, label="PER"), dict(start=6, end=9, label="PER")]]
    assert score_documents("ner", rows, predictions, None, []) == {
        "doc": {"strict_f1": [0, 4], "relaxed_f1": [2, 4], "partial_f1": [2, 4]}
    }


def test_attachment_requires_head_before_label_credit():
    rows = [dict(document="doc", relations=["root", "obj", "punct"], heads=[0, 1, 1])]
    result = score_documents("parse", rows, [["root", "obl", "punct"]], [[0, 1, 2]], [])
    assert result == {"doc": {"las": [1, 3], "uas": [2, 3]}}


def test_tag_counts_pool_sentences_and_keep_absent_tags():
    rows = [dict(document="doc", tags=["NOUN"]), dict(document="doc", tags=["NOUN", "ADJ"])]
    result = score_documents("pos", rows, [["NOUN"], ["ADJ", "ADJ"]], None, ["NOUN", "ADJ", "X"])
    assert result == {
        "doc": {"accuracy": [2, 3], "accuracy_NOUN": [1, 2], "accuracy_ADJ": [1, 1], "accuracy_X": [0, 0]}
    }


def test_training_selects_earliest_tied_epoch_and_reloads(tmp_path):
    from train_tasks import Split, train, Model
    from transformers import ModernBertConfig, ModernBertModel
    import torch

    # a one-label dataset has perfect accuracy on every epoch
    config = ModernBertConfig(
        vocab_size=16,
        hidden_size=8,
        num_attention_heads=2,
        num_hidden_layers=2,
        intermediate_size=16,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
        cls_token_id=2,
        sep_token_id=3,
        max_position_embeddings=32,
        local_attention=8,
    )
    ModernBertModel(config).save_pretrained(tmp_path)
    model = Model(tmp_path, "pos", ["NOUN"])
    sample = Split(
        "ssj_ud", [dict(document="doc", tags=["NOUN"])], [dict(input_ids=[2, 5, 3], groups=[0, 1, 0], labels=[0])]
    )
    log = []
    counts = train(model, sample, sample, tmp_path, 1, log=lambda values, **kwargs: log.append(values))
    assert log[-1]["best_epoch"] == 1 and len(log) == 5
    assert counts["doc"]["accuracy"] == [1, 1]
    assert (tmp_path / "best.pt").is_file()
    assert all(torch.isfinite(p).all() for p in model.parameters())
