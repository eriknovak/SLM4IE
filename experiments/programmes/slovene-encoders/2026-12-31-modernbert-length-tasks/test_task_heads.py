"""Check word pooling, token tagging and single-root dependency parsing."""

import pytest
import torch

from task_heads import TaskHead

# ===============================
# Tagging
# ===============================


def test_word_tagger_averages_pieces_and_ignores_specials():
    head = TaskHead("pos", 2, ["ADJ", "NOUN"]).eval()
    hidden = torch.tensor([[[9.0, 9.0], [1.0, 0.0], [3.0, 2.0], [0.0, 4.0]]])
    labels = torch.tensor([[0, 1, -100]])
    loss, outputs = head(hidden, torch.tensor([[0, 1, 1, 2]]), labels)

    # replace the two pieces by their known mean
    pooled = torch.tensor([[[2.0, 1.0], [0.0, 4.0]]])
    direct_loss, direct = head(pooled, torch.tensor([[1, 2]]), labels[:, :2])
    torch.testing.assert_close(outputs.logits[:, :2], direct.logits)
    torch.testing.assert_close(loss, direct_loss)
    predicted, heads = head.decode(outputs)
    assert heads is None
    assert predicted.tolist()[0][-1] == -100


def test_entity_tagger_preserves_token_positions():
    head = TaskHead("ner", 4, ["O", "B-PER", "I-PER"])
    hidden = torch.randn(1, 4, 4, requires_grad=True)
    labels = torch.tensor([[-100, 1, 2, 0]])
    loss, outputs = head(hidden, None, labels)
    loss.backward()
    predicted, heads = head.decode(outputs)
    assert heads is None
    assert predicted.shape == labels.shape
    assert predicted[0, 0] == -100
    assert torch.all(hidden.grad[0, 0] == 0)


# ===============================
# Parsing
# ===============================


def test_parser_never_attaches_to_padding_or_itself():
    head = TaskHead("parse", 4, ["nsubj", "root", "obj"])
    hidden = torch.randn(2, 4, 4, requires_grad=True)
    groups = torch.tensor([[1, 1, 2, 3], [0, 1, 0, 0]])
    labels = torch.tensor([[0, 1, 2], [1, -100, -100]])
    heads = torch.tensor([[2, 0, 2], [0, -100, -100]])
    loss, outputs = head(hidden, groups, labels, heads)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(hidden.grad).all()

    predicted, parents = head.decode(outputs)
    assert parents[1].tolist() == [0, -100, -100]
    assert predicted[1].tolist() == [1, -100, -100]
    assert torch.equal(predicted == 1, parents == 0)
    assert (parents[0] != torch.arange(1, 4)).all()
    assert (parents[0] == 0).sum() == 1


def test_parser_decodes_mixed_precision_outputs_after_leaving_autocast():
    head = TaskHead("parse", 4, ["root", "dep"]).eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, outputs = head(torch.zeros(1, 1, 4), torch.tensor([[1]]), torch.tensor([[0]]), torch.tensor([[0]]))
    labels, parents = head.decode(outputs)
    assert labels.tolist() == parents.tolist() == [[0]]


@pytest.mark.parametrize(
    "scores,expected",
    [
        # the two best root attachments compete with each other
        ([[10, 0, 9], [8, 1, 0]], [2, 0]),
        # the best incoming edges between words form a cycle
        ([[8, 0, 9, 0], [1, 12, 0, 0], [0, 1, 10, 0]], [0, 1, 2]),
        # crossing edges remain valid
        ([[0, 0, 0, 8, 0], [0, 0, 0, 0, 9], [9, 0, 0, 0, 0], [0, 0, 0, 9, 0]], [3, 4, 0, 3]),
    ],
)
def test_parser_maximizes_total_arc_score_with_one_root(scores, expected):
    head = TaskHead("parse", 4, ["dep", "root"])
    groups = torch.arange(1, len(expected) + 1).unsqueeze(0)
    gold = torch.tensor([expected])
    hidden = torch.randn(1, len(expected), 4)
    _, outputs = head(hidden, groups, (gold == 0).long(), gold)
    outputs.logits = torch.tensor([scores], dtype=torch.float)
    _, parents = head.decode(outputs)
    assert parents.tolist() == [expected]
