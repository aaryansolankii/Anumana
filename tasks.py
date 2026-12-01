"""Procedural reasoning tasks: arithmetic, maze, Sudoku.

These are the benchmark triad the recurrent-depth literature uses, and they sit
in the same slot as the SCM world in train.py -- freshly generated every batch,
no corpus to overfit, oracle answers, and a difficulty stratum per example so
mean exit depth can be reported per stratum as the evaluation plan requires.

They are NOT part of the TinyStories text suite. That suite is a language-
modelling run (300M tokens, 8k vocab); these are separate `--task` values with
their own small vocabularies and fixed-length formats.

Every task exposes the same surface, so train.py handles them uniformly:

    .vocab_size   int
    .seq_len      int                  fixed; no padding logic downstream
    .sample(rng, batch) -> dict        input_ids (B,T) int64
                                       answer_mask (B,T) bool  scored positions
                                       stratum (B,) int64
    .stratum_names() -> list[str]

`answer_mask` marks TARGET positions. Under next-token prediction the logit for
target position p lives at p-1, and train.py does that shift once, centrally,
rather than each task getting it subtly wrong.

Information parity holds trivially here: there is no side input at all, so every
arm sees the identical token sequence.

IDENTIFIABILITY (v9). Every task also exposes

    .oracle(prompt_tokens) -> list[int] | None

a pure-Python solver that reads ONLY the prompt -- the tokens before the first
scored position (`ids[:ans_start]`), as a list of ints, never the generator's
arrays -- and returns the tokens of the answer block, or None when the prompt
does not determine a unique answer (several shortest paths, several Sudoku
solutions). `oracle_exact(task, batch)` scores it against the gold tokens at
the scored positions. It must be exactly 1.0 on every stratum: anything less
means the task has a parameter that is not in its tokens, which is the defect
that made the toy SCM task unlearnable up to harness v8 (methods_leak_note.md).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


# ===========================================================================
class ArithmeticTask:
    """Multi-digit addition, fixed width, most-significant digit first.

        BOS a_1..a_D + b_1..b_D = c_1..c_{D+1} EOS

    Operands are zero-padded so the sequence length is constant. Digits are in
    natural reading order, NOT reversed: reversing the answer is a well-known
    way to make the task easier for a left-to-right model, and the point here is
    to measure carry propagation, not to remove it.

    Stratum = number of carries, which is the depth of the sequential dependency
    the model has to resolve and the obvious difficulty axis for addition.
    """

    def __init__(self, n_digits: int = 4):
        self.D = n_digits
        self.PAD, self.BOS, self.EOS, self.PLUS, self.EQ = 0, 1, 2, 3, 4
        self.DIG0 = 5
        self.vocab_size = 5 + 10
        self.seq_len = 1 + n_digits + 1 + n_digits + 1 + (n_digits + 1) + 1
        self.ans_start = 1 + n_digits + 1 + n_digits + 1
        self.ans_len = n_digits + 1

    @staticmethod
    def stratum_names() -> List[str]:
        return ["carry0", "carry1", "carry2", "carry3plus"]

    def sample(self, rng: np.random.Generator, batch: int) -> dict:
        D, B = self.D, batch
        a = rng.integers(0, 10, size=(B, D))          # most significant first
        b = rng.integers(0, 10, size=(B, D))
        a_val = (a * (10 ** np.arange(D - 1, -1, -1))).sum(1)
        b_val = (b * (10 ** np.arange(D - 1, -1, -1))).sum(1)
        c_val = a_val + b_val
        c = np.stack([(c_val // 10 ** k) % 10 for k in range(D, -1, -1)], axis=1)

        # carry count, computed column-wise from the least significant end
        carries = np.zeros(B, dtype=np.int64)
        carry = np.zeros(B, dtype=np.int64)
        for k in range(D - 1, -1, -1):
            s = a[:, k] + b[:, k] + carry
            carry = (s >= 10).astype(np.int64)
            carries += carry

        ids = np.full((B, self.seq_len), self.PAD, dtype=np.int64)
        c0 = 0
        ids[:, c0] = self.BOS; c0 += 1
        ids[:, c0:c0 + D] = self.DIG0 + a; c0 += D
        ids[:, c0] = self.PLUS; c0 += 1
        ids[:, c0:c0 + D] = self.DIG0 + b; c0 += D
        ids[:, c0] = self.EQ; c0 += 1
        ids[:, c0:c0 + D + 1] = self.DIG0 + c; c0 += D + 1
        ids[:, c0] = self.EOS; c0 += 1
        assert c0 == self.seq_len

        mask = np.zeros((B, self.seq_len), dtype=bool)
        mask[:, self.ans_start:self.ans_start + self.ans_len] = True
        strat = np.clip(carries, 0, 3)
        return {"input_ids": torch.from_numpy(ids),
                "answer_mask": torch.from_numpy(mask),
                "stratum": torch.from_numpy(strat),
                "n_carries": torch.from_numpy(carries)}

    def oracle(self, prompt: List[int]) -> Optional[List[int]]:
        """Answer digits from `BOS a + b =` alone (schoolbook addition)."""
        t = [int(v) for v in prompt]
        if self.PLUS not in t or self.EQ not in t:
            return None
        i_plus, i_eq = t.index(self.PLUS), t.index(self.EQ)
        a = [v - self.DIG0 for v in t[1:i_plus]]
        b = [v - self.DIG0 for v in t[i_plus + 1:i_eq]]
        if len(a) != len(b) or not a or any(not 0 <= d <= 9 for d in a + b):
            return None
        out, carry = [], 0
        for da, db in zip(reversed(a), reversed(b)):
            carry, digit = divmod(da + db + carry, 10)
            out.append(digit)
        out.append(carry)
        return [self.DIG0 + d for d in reversed(out)]


# ===========================================================================
class MazeTask:
    """Shortest path through a perfect maze.

        BOS <S*S grid cells> SEP <moves, padded> EOS

    The maze is carved by randomised DFS, so it is a spanning tree: between any
    two cells there is exactly ONE simple path, which makes the shortest path
    unique and the target unambiguous. A maze with loops would have several
    optimal paths and an exact-match metric would be unfair.

    Moves are in CELL space (one move crosses a carved wall into the adjacent
    cell); the grid tokens still show the full wall layout at pixel resolution.

    Stratum = path length, bucketed.
    """

    def __init__(self, size: int = 7):
        if size % 2 == 0:
            size += 1                      # walls on even indices
        self.S = size
        self.cells = (size // 2) + 1       # cells per side
        self.PAD, self.BOS, self.EOS, self.SEP = 0, 1, 2, 3
        self.WALL, self.OPEN, self.START, self.GOAL = 4, 5, 6, 7
        self.MOVE0 = 8                     # U, D, L, R
        self.vocab_size = 12
        self.max_path = self.cells * self.cells - 1
        self.seq_len = 1 + size * size + 1 + self.max_path + 1
        self.ans_start = 1 + size * size + 1

    @staticmethod
    def stratum_names() -> List[str]:
        return ["len1-3", "len4-6", "len7-10", "len11plus"]

    # ------------------------------------------------------------------
    def _carve(self, rng: np.random.Generator) -> np.ndarray:
        """Randomised-DFS perfect maze. True = open."""
        S, C = self.S, self.cells
        grid = np.zeros((S, S), dtype=bool)
        visited = np.zeros((C, C), dtype=bool)
        start = (int(rng.integers(C)), int(rng.integers(C)))
        stack = [start]
        visited[start] = True
        grid[start[0] * 2, start[1] * 2] = True
        while stack:
            r, c = stack[-1]
            nbrs = [(r + dr, c + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if 0 <= r + dr < C and 0 <= c + dc < C and not visited[r + dr, c + dc]]
            if not nbrs:
                stack.pop()
                continue
            nr, nc = nbrs[int(rng.integers(len(nbrs)))]
            grid[nr * 2, nc * 2] = True
            grid[r * 2 + (nr - r), c * 2 + (nc - c)] = True      # knock the wall
            visited[nr, nc] = True
            stack.append((nr, nc))
        return grid

    def _path(self, grid: np.ndarray, src, dst) -> Optional[List[int]]:
        """BFS in cell space -> list of move ids, or None."""
        C = self.cells
        prev: Dict[Tuple[int, int], Tuple[Tuple[int, int], int]] = {}
        seen = {src}
        queue = [src]
        moves = ((-1, 0, 0), (1, 0, 1), (0, -1, 2), (0, 1, 3))   # U, D, L, R
        while queue:
            cur = queue.pop(0)
            if cur == dst:
                out: List[int] = []
                while cur != src:
                    cur, mv = prev[cur]
                    out.append(mv)
                return out[::-1]
            r, c = cur
            for dr, dc, mv in moves:
                nr, nc = r + dr, c + dc
                if 0 <= nr < C and 0 <= nc < C and (nr, nc) not in seen \
                        and grid[r * 2 + dr, c * 2 + dc]:
                    seen.add((nr, nc))
                    prev[(nr, nc)] = (cur, mv)
                    queue.append((nr, nc))
        return None

    # ------------------------------------------------------------------
    def sample(self, rng: np.random.Generator, batch: int) -> dict:
        S, C, B = self.S, self.cells, batch
        ids = np.full((B, self.seq_len), self.PAD, dtype=np.int64)
        mask = np.zeros((B, self.seq_len), dtype=bool)
        lens = np.zeros(B, dtype=np.int64)

        for b in range(B):
            while True:
                grid = self._carve(rng)
                src = (int(rng.integers(C)), int(rng.integers(C)))
                dst = (int(rng.integers(C)), int(rng.integers(C)))
                if src == dst:
                    continue
                path = self._path(grid, src, dst)
                if path:
                    break
            toks = np.where(grid.reshape(-1), self.OPEN, self.WALL)
            toks[src[0] * 2 * S + src[1] * 2] = self.START
            toks[dst[0] * 2 * S + dst[1] * 2] = self.GOAL
            ids[b, 0] = self.BOS
            ids[b, 1:1 + S * S] = toks
            ids[b, 1 + S * S] = self.SEP
            ids[b, self.ans_start:self.ans_start + len(path)] = self.MOVE0 + np.asarray(path)
            ids[b, self.ans_start + len(path)] = self.EOS
            # score the moves AND the terminating EOS, so the model must learn
            # where the path stops rather than emitting moves forever
            mask[b, self.ans_start:self.ans_start + len(path) + 1] = True
            lens[b] = len(path)

        strat = np.digitize(lens, [4, 7, 11])
        return {"input_ids": torch.from_numpy(ids),
                "answer_mask": torch.from_numpy(mask),
                "stratum": torch.from_numpy(strat.astype(np.int64)),
                "path_len": torch.from_numpy(lens)}

    def oracle(self, prompt: List[int]) -> Optional[List[int]]:
        """Moves + EOS from `BOS <grid> SEP` alone. The grid side, the start
        and the goal are read off the tokens. Returns None when the prompt
        admits more than one shortest path (the number of shortest paths is
        counted, not assumed to be one), so a maze with loops would score
        below 1.0 instead of being hidden by a shared tie-break."""
        t = [int(v) for v in prompt]
        if self.SEP not in t:
            return None
        cells = t[1:t.index(self.SEP)]
        S = math.isqrt(len(cells))
        if S * S != len(cells) or cells.count(self.START) != 1 or cells.count(self.GOAL) != 1:
            return None
        si, gi = cells.index(self.START), cells.index(self.GOAL)
        if (si // S) % 2 or (si % S) % 2 or (gi // S) % 2 or (gi % S) % 2:
            return None
        C = S // 2 + 1
        src, dst = ((si // S) // 2, (si % S) // 2), ((gi // S) // 2, (gi % S) // 2)
        moves = ((-1, 0, 0), (1, 0, 1), (0, -1, 2), (0, 1, 3))            # U, D, L, R
        dist, n_paths, prev = {src: 0}, {src: 1}, {}
        queue = deque([src])
        while queue:
            cur = queue.popleft()
            r, c = cur
            for dr, dc, mv in moves:
                nxt = (r + dr, c + dc)
                if not (0 <= nxt[0] < C and 0 <= nxt[1] < C):
                    continue
                if cells[(2 * r + dr) * S + (2 * c + dc)] == self.WALL:
                    continue
                if nxt not in dist:
                    dist[nxt], n_paths[nxt], prev[nxt] = dist[cur] + 1, n_paths[cur], (cur, mv)
                    queue.append(nxt)
                elif dist[nxt] == dist[cur] + 1:
                    n_paths[nxt] += n_paths[cur]
        if dst not in dist or n_paths[dst] != 1:
            return None
        out, cur = [], dst
        while cur != src:
            cur, mv = prev[cur]
            out.append(mv)
        return [self.MOVE0 + m for m in reversed(out)] + [self.EOS]


# ===========================================================================
class SudokuTask:
    """Sudoku with a unique solution.

        BOS <S*S puzzle, blanks marked> SEP <S*S solution> EOS

    Grids are produced by taking a solved grid and applying symmetry operations
    that preserve validity (digit relabelling, row/column swaps within a band,
    band swaps, transpose), which samples the solution space cheaply without
    re-solving. Clues are then removed one at a time, keeping a removal only
    while the puzzle still has EXACTLY ONE solution -- checked by a backtracking
    counter that stops at two. A puzzle with several solutions has no
    well-defined target and would make the exact-match metric meaningless.

    Stratum = number of blanks.
    """

    def __init__(self, size: int = 4, target_blanks: Optional[int] = None):
        assert size in (4, 9), "size must be 4 (2x2 boxes) or 9 (3x3 boxes)"
        self.S = size
        self.box = 2 if size == 4 else 3
        self.PAD, self.BOS, self.EOS, self.SEP, self.BLANK = 0, 1, 2, 3, 4
        self.DIG0 = 5                                   # digit d -> DIG0 + d - 1
        self.vocab_size = 5 + size
        self.seq_len = 1 + size * size + 1 + size * size + 1
        self.ans_start = 1 + size * size + 1
        self.target_blanks = target_blanks or (size * size) // 2
        self.min_blanks = max(1, self.target_blanks // 2)
        # Generating a 9x9 puzzle with a verified-unique solution costs ~0.4 s
        # (measured 2.3 puzzles/s), which at batch 32 would be ~14 s per step --
        # the generator, not the model, would be the training bottleneck. A pool
        # of base puzzles plus a fresh symmetry per draw fixes that at no cost to
        # correctness, because symmetries preserve solution uniqueness. Set
        # pool_size=0 to generate every puzzle from scratch instead.
        self.pool_size = 0
        self._pool: List[Tuple[np.ndarray, np.ndarray]] = []

    def _fill_pool(self, rng: np.random.Generator) -> None:
        self._pool = [self._make_puzzle(
            rng, int(rng.integers(self.min_blanks, self.target_blanks + 1)))
            for _ in range(self.pool_size)]

    def stratum_names(self) -> List[str]:
        return ["blanks_q1", "blanks_q2", "blanks_q3", "blanks_q4"]

    # ------------------------------------------------------------------
    def _base_solution(self) -> np.ndarray:
        S, b = self.S, self.box
        return np.array([[(i * b + i // b + j) % S + 1 for j in range(S)]
                         for i in range(S)], dtype=np.int64)

    def _symmetry(self, rng: np.random.Generator):
        """Draw one validity-preserving symmetry and return it as a closure.

        Digit relabelling, row/column permutation within a band, band
        permutation and transposition all map valid grids to valid grids AND
        preserve the number of solutions -- so applying one to a uniquely
        solvable puzzle yields another uniquely solvable puzzle, with no
        re-solving. That is what makes the pool below sound rather than a
        shortcut.
        """
        S, b = self.S, self.box
        perm = rng.permutation(S) + 1
        axes = []
        for _ in range(2):
            bands = rng.permutation(S // b)
            axes.append(np.concatenate([np.arange(x * b, x * b + b)[rng.permutation(b)]
                                        for x in bands]))
        do_t = rng.random() < 0.5

        def apply(g: np.ndarray) -> np.ndarray:
            out = np.where(g > 0, perm[np.clip(g, 1, S) - 1], 0)   # 0 stays blank
            out = out[axes[0], :][:, axes[1]]
            return out.T if do_t else out
        return apply

    def _shuffle(self, g: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return self._symmetry(rng)(g)

    def _count_solutions(self, grid: np.ndarray, limit: int = 2) -> int:
        S, b = self.S, self.box
        g = grid.copy()
        blanks = [tuple(x) for x in np.argwhere(g == 0)]

        def ok(r: int, c: int, v: int) -> bool:
            if (g[r] == v).any() or (g[:, c] == v).any():
                return False
            r0, c0 = (r // b) * b, (c // b) * b
            return not (g[r0:r0 + b, c0:c0 + b] == v).any()

        count = 0

        def rec(i: int) -> None:
            nonlocal count
            if count >= limit:
                return
            if i == len(blanks):
                count += 1
                return
            r, c = blanks[i]
            for v in range(1, S + 1):
                if ok(r, c, v):
                    g[r, c] = v
                    rec(i + 1)
                    g[r, c] = 0
                    if count >= limit:
                        return

        rec(0)
        return count

    def _make_puzzle(self, rng: np.random.Generator,
                     target: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        sol = self._shuffle(self._base_solution(), rng)
        puz = sol.copy()
        order = rng.permutation(self.S * self.S)
        removed = 0
        target = self.target_blanks if target is None else target
        for idx in order:
            if removed >= target:
                break
            r, c = divmod(int(idx), self.S)
            keep = puz[r, c]
            puz[r, c] = 0
            if self._count_solutions(puz) == 1:
                removed += 1
            else:
                puz[r, c] = keep                        # removal broke uniqueness
        return puz, sol

    # ------------------------------------------------------------------
    def sample(self, rng: np.random.Generator, batch: int) -> dict:
        S, B = self.S, batch
        ids = np.full((B, self.seq_len), self.PAD, dtype=np.int64)
        mask = np.zeros((B, self.seq_len), dtype=bool)
        blanks = np.zeros(B, dtype=np.int64)

        for b in range(B):
            if self.pool_size:
                if not self._pool:
                    self._fill_pool(rng)
                puz0, sol0 = self._pool[int(rng.integers(len(self._pool)))]
                f = self._symmetry(rng)
                puz, sol = f(puz0), f(sol0)
            else:
                puz, sol = self._make_puzzle(rng, int(rng.integers(self.min_blanks,
                                                                   self.target_blanks + 1)))
            p = np.where(puz.reshape(-1) == 0, self.BLANK, self.DIG0 + puz.reshape(-1) - 1)
            s = self.DIG0 + sol.reshape(-1) - 1
            ids[b, 0] = self.BOS
            ids[b, 1:1 + S * S] = p
            ids[b, 1 + S * S] = self.SEP
            ids[b, self.ans_start:self.ans_start + S * S] = s
            ids[b, -1] = self.EOS
            # score only the cells that were actually blank; copying the givens
            # is not reasoning and would inflate token accuracy
            mask[b, self.ans_start:self.ans_start + S * S] = (puz.reshape(-1) == 0)
            blanks[b] = int((puz == 0).sum())

        lo, hi = self.min_blanks, self.target_blanks
        qs = lo + (hi - lo) * np.array([0.25, 0.5, 0.75])
        strat = np.digitize(blanks, qs)
        return {"input_ids": torch.from_numpy(ids),
                "answer_mask": torch.from_numpy(mask),
                "stratum": torch.from_numpy(strat.astype(np.int64)),
                "n_blanks": torch.from_numpy(blanks)}

    def oracle(self, prompt: List[int]) -> Optional[List[int]]:
        """The solution grid from `BOS <puzzle> SEP` alone, by an independent
        bitmask solver (most-constrained cell first). Solutions are COUNTED up
        to two: None unless the puzzle has exactly one, so a puzzle whose
        target is not determined by its tokens scores as a miss."""
        t = [int(v) for v in prompt]
        if self.SEP not in t:
            return None
        cells = t[1:t.index(self.SEP)]
        S = math.isqrt(len(cells))
        box = math.isqrt(S)
        if S * S != len(cells) or box * box != S:
            return None
        grid = [0 if v == self.BLANK else v - self.DIG0 + 1 for v in cells]
        if any(not 0 <= v <= S for v in grid):
            return None
        count, sol = _sudoku_count(grid, S, box, limit=2)
        if count != 1:
            return None
        return [self.DIG0 + d - 1 for d in sol]


# ===========================================================================
# v9: identifiability oracles (pure Python, prompt tokens only)
# ===========================================================================
def _sudoku_count(grid: List[int], S: int, box: int, limit: int = 2) -> Tuple[int, Optional[List[int]]]:
    """(number of solutions up to `limit`, the first one found). 0 = blank."""
    g = list(grid)
    rows, cols, boxes = [0] * S, [0] * S, [0] * S
    for i, v in enumerate(g):
        if v:
            r, c = divmod(i, S)
            b, bit = (r // box) * box + c // box, 1 << v
            if (rows[r] | cols[c] | boxes[b]) & bit:
                return 0, None                              # contradictory givens
            rows[r] |= bit; cols[c] |= bit; boxes[b] |= bit
    full = (1 << (S + 1)) - 2
    count, first = 0, None

    def rec() -> None:
        nonlocal count, first
        best, best_mask, best_n = -1, 0, S + 1
        for i, v in enumerate(g):
            if v == 0:
                r, c = divmod(i, S)
                m = full & ~(rows[r] | cols[c] | boxes[(r // box) * box + c // box])
                n = bin(m).count("1")
                if n < best_n:
                    best, best_mask, best_n = i, m, n
                    if n <= 1:
                        break
        if best < 0:
            count += 1
            if first is None:
                first = list(g)
            return
        r, c = divmod(best, S)
        b, m = (r // box) * box + c // box, best_mask
        while m and count < limit:
            bit = m & -m
            m ^= bit
            g[best] = bit.bit_length() - 1
            rows[r] |= bit; cols[c] |= bit; boxes[b] |= bit
            rec()
            g[best] = 0
            rows[r] ^= bit; cols[c] ^= bit; boxes[b] ^= bit

    rec()
    return count, first


def oracle_exact(task, batch: dict) -> torch.Tensor:
    """(B,) bool: does `task.oracle`, given ONLY the prompt `ids[:ans_start]`
    as a list of ints, reproduce every scored token of the example?

    This is stricter than what a model is asked for: scoring is teacher-forced,
    so the model predicting answer position p also sees the gold answer tokens
    before p, while the oracle must produce the whole answer block from the
    prompt. Exactly 1.0 on every stratum means the task's targets are a
    function of its tokens -- no hidden parameter."""
    hits = []
    for row, mrow in zip(batch["input_ids"].tolist(), batch["answer_mask"].tolist()):
        pred = task.oracle(row[:task.ans_start])
        ok = pred is not None
        if ok:
            for p, scored in enumerate(mrow):
                if scored:
                    k = p - task.ans_start
                    if k < 0 or k >= len(pred) or pred[k] != row[p]:
                        ok = False
                        break
        hits.append(ok)
    return torch.tensor(hits, dtype=torch.bool)


def oracle_ceiling(task, batch: dict) -> Dict[str, Tuple[float, int]]:
    """Per-stratum (oracle exact-match, n) for one batch."""
    hit = oracle_exact(task, batch).float()
    out = {}
    for i, nm in enumerate(task.stratum_names()):
        sel = batch["stratum"] == i
        if bool(sel.any()):
            out[nm] = (float(hit[sel].mean()), int(sel.sum()))
    return out


# ===========================================================================
def build_task(name: str, args):
    if name == "arith":
        return ArithmeticTask(args.arith_digits)
    if name == "maze":
        return MazeTask(args.maze_size)
    if name == "sudoku":
        t = SudokuTask(args.sudoku_size, args.sudoku_blanks or None)
        t.pool_size = args.sudoku_pool
        return t
    raise ValueError(f"unknown procedural task {name!r}")


@torch.no_grad()
def procedural_metrics(out: dict, ids: torch.Tensor, answer_mask: torch.Tensor,
                       strat: torch.Tensor, names: List[str]) -> dict:
    """Token and exact-match accuracy over the scored positions, per stratum.

    The shift lives here and nowhere else: the prediction for target position p
    is the argmax of the logits at p-1.
    """
    logits = out["logits"]
    pred = logits[:, :-1].argmax(-1)                  # predicts positions 1..T-1
    gold = ids[:, 1:]
    m = answer_mask[:, 1:]
    if not bool(m.any()):
        return {}
    hit = (pred == gold) & m
    tok_acc = hit.sum().float() / m.sum().float()
    per_ex_all = (hit.sum(1) == m.sum(1))             # every scored token right
    row = {"task_token_acc": f"{float(tok_acc):.4f}",
           "task_exact_acc": f"{float(per_ex_all.float().mean()):.4f}"}
    depth = out.get("expected_depth")
    denom = m.sum(1).clamp(min=1).float()
    per_ex_tok = hit.sum(1).float() / denom
    for i, nm in enumerate(names):
        sel = strat == i
        if bool(sel.any()):
            row[f"task_tok_{nm}"] = f"{float(per_ex_tok[sel].mean()):.4f}"
            row[f"task_exact_{nm}"] = f"{float(per_ex_all[sel].float().mean()):.4f}"
            if depth is not None:
                row[f"depth_{nm}"] = f"{float(depth[sel].mean()):.4f}"
    return row
