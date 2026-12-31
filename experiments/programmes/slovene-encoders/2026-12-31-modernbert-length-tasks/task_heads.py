"""Token and word predictions from a batch of contextual subword vectors."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

# ===============================
# Constants
# ===============================

IGNORE_INDEX = -100
ARC_SIZE = 256
RELATION_SIZE = 64

# ===============================
# Task Heads
# ===============================


@dataclass
class _Scores:
    logits: Tensor
    padding: Tensor
    relations: tuple[Tensor, Tensor] | None = None


class TaskHead(nn.Module):
    """Classify words or subwords, or predict a labeled dependency tree.

    Args:
        task: One of ner, pos or parse.
        hidden_size: Encoder feature width.
        labels: Class names in target index order, including root for parsing.
    """

    def __init__(self, task: str, hidden_size: int, labels: list[str]):
        if task not in ("ner", "pos", "parse"):
            raise ValueError(f"Unknown task: {task}")

        super().__init__()
        self.task = task
        self.dropout = nn.Dropout(0.1)
        if task != "parse":
            self.classifier = nn.Linear(hidden_size, len(labels))
            return

        # separate head and dependent projections for arc and relation scoring
        self.root_id = labels.index("root")
        self.root = nn.Parameter(torch.randn(1, 1, hidden_size))
        self.project = nn.Linear(hidden_size, 2 * (ARC_SIZE + RELATION_SIZE))
        self.arc = nn.Linear(ARC_SIZE, ARC_SIZE)
        self.relation = nn.Linear(RELATION_SIZE, len(labels) * (RELATION_SIZE + 1))

    def forward(
        self, hidden: Tensor, groups: Tensor | None, labels: Tensor, heads: Tensor | None = None
    ) -> tuple[Tensor, _Scores]:
        """Return mean cross entropy and scores for decoding.

        Args:
            hidden: Batch of subword vectors.
            groups: One-based word indices, zero for special tokens, or None for entity tagging.
            labels: Target indices with -100 at ignored positions.
            heads: Gold parent indices for parsing, zero for root, -100 for padding.
        """
        if self.task != "ner":
            if groups is None:
                raise ValueError(f"{self.task} requires word indices")
            hidden = _mean_words(hidden, groups, labels.shape[1])

        if self.task == "parse":
            if heads is None:
                raise ValueError("Parsing requires head indices")
            return self._parse(hidden, labels, heads)

        logits = self.classifier(self.dropout(hidden))
        loss = F.cross_entropy(logits.transpose(1, 2), labels)
        return loss, _Scores(logits, labels == IGNORE_INDEX)

    @torch.no_grad()
    def decode(self, outputs: _Scores) -> tuple[Tensor, Tensor | None]:
        """Return predicted classes and optional heads, preserving target padding.

        Parsing first decodes a maximum-scoring single-root tree from arc scores.
        Relation scores then use those parents, independently of gold attachments.
        """
        if outputs.relations is None:
            predicted = outputs.logits.argmax(-1)
            return predicted.masked_fill(outputs.padding, IGNORE_INDEX), None

        # decode only the unpadded words of each sentence
        scores = outputs.logits.float().cpu().numpy()
        lengths = (~outputs.padding).sum(1).tolist()
        parents = np.full(scores.shape[:2], IGNORE_INDEX, dtype=np.int64)
        for row, length in enumerate(lengths):
            parents[row, :length] = _single_root(scores[row, :length, : length + 1])

        # reserve the root relation for the one root edge
        heads = torch.as_tensor(parents, device=outputs.logits.device)
        relations = self._relations(*outputs.relations, heads)
        relations[..., self.root_id] = -torch.inf
        predicted = relations.argmax(-1).masked_fill(heads == 0, self.root_id)
        return predicted.masked_fill(outputs.padding, IGNORE_INDEX), heads

    # ===============================
    # Dependency Parsing
    # ===============================

    def _parse(self, words: Tensor, labels: Tensor, heads: Tensor) -> tuple[Tensor, _Scores]:
        # prepend the artificial parent and project each position once
        inputs = torch.cat((self.root.expand(len(words), -1, -1), words), dim=1)
        vectors = self.dropout(F.gelu(self.project(inputs)))
        child, parent, dependent, governor = vectors.split([ARC_SIZE, ARC_SIZE, RELATION_SIZE, RELATION_SIZE], dim=-1)

        # forbid self-loops and attachments to padding
        scores = self.arc(child[:, 1:]) @ parent.transpose(1, 2)
        padding = labels == IGNORE_INDEX
        forbidden = F.pad(padding, (1, 0), value=False).unsqueeze(1)
        positions = torch.arange(inputs.shape[1], device=words.device)
        self_loops = positions[1:, None] == positions
        scores = scores.masked_fill(forbidden | self_loops, -torch.inf)

        # train relation classification on gold arcs
        weights = self.relation(dependent[:, 1:]).unflatten(-1, (-1, RELATION_SIZE + 1))
        features = (weights, governor)
        relations = self._relations(*features, heads)
        loss = F.cross_entropy(scores.transpose(1, 2), heads) + F.cross_entropy(relations.transpose(1, 2), labels)
        return loss, _Scores(scores, padding, features)

    @staticmethod
    def _relations(weights: Tensor, governor: Tensor, heads: Tensor) -> Tensor:
        # evaluate only the chosen edges, with an affine term for both ends
        indices = heads.clamp_min(0).unsqueeze(-1).expand(-1, -1, RELATION_SIZE)
        parents = governor.gather(1, indices)
        return (weights @ F.pad(parents, (0, 1), value=1).unsqueeze(-1)).squeeze(-1)


# ===============================
# Helpers
# ===============================


def _mean_words(hidden: Tensor, groups: Tensor, width: int) -> Tensor:
    # discard group zero after summing pieces
    batch, _, size = hidden.shape
    totals = hidden.new_zeros(batch, width + 1, size)
    totals.scatter_add_(1, groups.unsqueeze(-1).expand_as(hidden), hidden)
    counts = groups.new_zeros(batch, width + 1)
    counts.scatter_add_(1, groups, torch.ones_like(groups))
    return totals[:, 1:] / counts[:, 1:].clamp_min(1).unsqueeze(-1)


def _single_root(scores: np.ndarray) -> np.ndarray:
    # every extra root must cost more than any possible gain on all edges
    size = len(scores)
    graph = np.zeros((size + 1, size + 1), dtype=np.float64)
    graph[1:] = scores
    np.fill_diagonal(graph, -np.inf)
    finite = graph[np.isfinite(graph)]
    graph[1:, 0] -= (size + 1) * (np.ptp(finite) + 1)
    return _arborescence(graph)[1:]


def _cycle(parents: np.ndarray) -> list[int]:
    # walk each pointer once, stopping on reaching the artificial root
    visited = {0}
    for start in range(1, len(parents)):
        path = {}
        node = start
        while node not in visited:
            path[node] = len(path)
            visited.add(node)
            node = parents[node]
        if node in path:
            return list(path)[path[node] :]
    return []


def _arborescence(scores: np.ndarray) -> np.ndarray:
    """Chu–Liu/Edmonds with scores[dependent, parent] and artificial root zero."""
    parents = scores.argmax(axis=1)
    parents[0] = 0
    cycle = _cycle(parents)
    if not cycle:
        return parents

    # collapse the cycle, pricing each entering arc against the one it breaks
    outside = np.delete(np.arange(len(parents)), cycle)
    incoming = scores[np.ix_(cycle, outside)] - scores[cycle, parents[cycle]][:, None]
    outgoing = scores[np.ix_(outside, cycle)]
    reduced = np.empty((len(outside) + 1, len(outside) + 1))
    reduced[:-1, :-1] = scores[np.ix_(outside, outside)]
    reduced[-1, :-1] = incoming.max(axis=0)
    reduced[:-1, -1] = outgoing.max(axis=1)
    reduced[-1, -1] = -np.inf

    # reconnect children of the cycle and replace one internal edge
    tree = _arborescence(reduced)
    for index, parent in enumerate(tree[:-1]):
        parents[outside[index]] = cycle[outgoing[index].argmax()] if parent == len(outside) else outside[parent]
    entry = tree[-1]
    parents[cycle[incoming[:, entry].argmax()]] = outside[entry]
    return parents
