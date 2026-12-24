---
title: Type-safe encoder models
kind: component
status: from-paper
summary: The decoders behind GLiNER2.5 that take every score of the encoder and return only an assignment the declared schema allows, an exact search with pruning for label rules and a beam search over typed entity and relation candidates, so a returned output is well-typed by construction.
variant_of:
part_of: information-extraction/gliner2-5
couples_to: []
---

## Facts

- **Tasks**: constrained classification and extraction — constrained text classification; joint entity and relation extraction with typed endpoints
- **Prompt tokens**: none of its own — it reads the scores GLiNER2.5 produces
- **Span candidates**: entity spans with probability at least 0.05 — at most 32 per type; relation pairs from the 12 best head and tail role spans per count slot, at most 128 pairs per slot and 256 edges per type
- **Longest span**: inherited from GLiNER2.5
- **Scoring**: logit centred on the decision threshold — a candidate's utility, so a probability of 0.5 scores zero; a solution's score is the sum of its chosen utilities
- **Decoding**: depth-first search and beams — classification by exact depth-first search with a utility bound, 200,000 nodes at most, falling back to a beam of 16; joint extraction by a beam of 32 over edges in score order, checked against the greedy solution; an infeasible schema raises an error or, when asked, widens retention and minimises violations
- **Backbone**: none — pure Python over scores
- **Context length**: inherited — long texts are chunked and the chunk results merged
- **Training data**: none — the rules are declared, not learned
- **Constraints, classification**: label references, and, or, not, implies, iff, excludes, exactly one of, at least, at most, exactly, at level, min level, max level, between levels, any selected, any other selected, is default
- **Constraints, joint**: typed endpoints, no self loops, unique pair, unique slot, at most so many per head or per tail, overlap policy for entities, symmetric, inverse, acyclic

## Sources

- **Paper**: none; the vendor describes the guarantee in its release notes for GLiNER2.5 and GLiNER2.5-Decide, Fastino, 2026
- **Paper**: Type-Safe Is Not Error-Free: Typed Decision Models Follow the Option Name, Not the Definition Bound to It, Sun, Xu, Shi and Yang, 2026, arXiv:2609.26758, which measures what the guarantee does not cover
- **Code**: none in this repository; the reference implementation is the gliner2 package of the fastino-ai/GLiNER2 repository, version 2.1.0 read for this entry: classification/schema.py and classification/constraints.py declare the tasks and rules, classification/compiler.py checks them, classification/candidates.py enumerates a task's label sets, classification/decoding/exact.py and classification/decoding/beam.py search; joint_ie/schema.py and joint_ie/constraints.py declare the typed schema, joint_ie/candidates.py builds nodes and edges, joint_ie/optimizers/beam.py and joint_ie/optimizers/greedy.py search
- **Paper vs code**: no paper. Against the release note, the code adds a rescue rule: a label a constraint names is kept as a candidate even below the retention floor, so a rule can force a low-scoring label, and an entity span a relation needs is rescued into the node set even when its own score fell below the entity threshold. The note says invalid assignments raise an error; the code also offers a relaxed mode that returns the assignment with the fewest violations.

## Algorithm

```algorithm
\caption{Constrained classification: exact search over feasible label sets}
\Require tasks $t_1, \dots, t_T$ with labels and cardinality bounds, rules $\mathcal{C}$, logits $z_{t,l}$, retention floor $0.5$, cap $64$
\Ensure the feasible assignment with the highest utility, or none
\State compile: every rule names declared tasks and labels; the rules are satisfiable on the declared label sets; a task with a default label gets the rule that the default holds iff no other label does
\ForAll{tasks $t$}
  \State $u_{t,l} \gets z_{t,l} - \mathrm{logit}(\tau_t)$; keep labels with $\sigma(z_{t,l}) \ge 0.5$, at most $64$, plus every label a rule names
  \State $L_t \gets$ the feasible label sets of $t$: one per label for a single-label task, every subset within the bounds when a rule reads the whole selection, else subsets of the rule-named labels completed with the positive free labels; each with utility $\sum u$, sorted descending
\EndFor
\State order tasks by the number of rules touching them, descending; $\mathrm{bound}_i \gets \sum_{k \ge i} \max L_{t_k}$; $u^\star \gets -\infty$
\ForAll{sets $l \in L_{t_i}$ in order, at depth $i$ of the search}
  \If{$u + u_l + \mathrm{bound}_{i+1} \le u^\star$}
    \State stop this task: every later set scores lower
  \EndIf
  \If{every rule touching $t_i$ is true or undecided under the partial assignment}
    \State descend to $t_{i+1}$ with $u + u_l$; at the last task set $u^\star \gets u + u_l$ and record the assignment
  \EndIf
\EndFor
\Return the recorded assignment, or none when no branch reached the last task
```

```algorithm
\caption{Joint entity and relation decoding: beam search over typed candidates}
\Require entity candidates $V$ with type, span and utility; relation candidates $A$ with head, tail, slot and utility; compiled rules $\mathcal{C}$; beam width $32$
\Ensure the feasible set of entities and relations with the highest score
\State compile: each relation gets typed endpoints, no self loops, a unique pair, a unique slot, and its declared per-head and per-tail limits; entities get the overlap policy
\State $V \gets$ spans with probability $\ge 0.05$, at most $32$ per type; $A \gets$ pairs of the $12$ best head and tail role spans per slot, joined to nodes of the allowed types, rescued into $V$ if missing, at most $128$ per slot
\State order $A$ by edge utility plus both endpoint utilities, descending; $B \gets \{\emptyset\}$
\ForAll{edges $a \in A$ in order}
  \ForAll{states $s \in B$}
    \State keep $s$ unchanged, the skip
    \If{$a$'s slot is free in $s$, its new endpoints pass the overlap policy, every rule allows $a$ after $s$'s edges, and the gain $u_a + \sum u_{\text{new nodes}} \ge 0$}
      \State add $s \cup \{a\}$ with score $+$ gain
    \EndIf
  \EndFor
  \State merge states with equal nodes, edges and slots; keep the $32$ best
\EndFor
\State finish every state with each positive node the rules allow; add the greedy solution as one more candidate
\State drop every candidate that fails a full re-check, including symmetric and inverse completeness
\Return the surviving candidate with the highest score, else the empty set marked infeasible
```
