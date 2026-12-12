# TabJoint on CPU: one-pass cards against one pass per column

TabJoint with the kernel head and frozen TabPFN, trained from scratch on CPU (2 threads each, side by side): context rows 32–128, 4 or 8 columns per view, 128 queries, 4,000 cells per step, seed 0, half causal tasks, peak rates 1e-4 and 1e-3, a 35-minute budget.

The two arms differ only in how the cards are made:

- **Per column:** TabPFN runs once per column, with that column as its target and the others as features. Each cell's card is its embedding from the pass that targets its column.
- **One pass:** TabPFN runs once, with the context's leading principal component as its target, and each cell's card is its feature embedding.

**Cost.** One pass is about 2.5 times faster per training step: 1.5 s against 3.9 s, both on the same contended CPU. Scoring cost scales the same way, with one pass per table against one per column, and is worse for per-column cards at large widths. The per-column arm's first validation (16 tasks for each of 16 kinds and sizes, up to 256 rows) ran for over 20 minutes without finishing; the one-pass arm's took about 2.5 minutes.

**Quality.** The one-pass arm's validation excess over the true density fell steadily, from 0.483 at step 100 to 0.458 at 200 and 0.439 at 300 nats per cell. The comparison at equal steps didn't finish: the container restarted before the per-column arm completed its first validation.

**Decision.** One-pass cards. The choice rests on cost, not on a measured difference in quality per step: on a fixed GPU budget they give about 2.5 times the updates and much cheaper scoring, and they keep improving. `log_column_cards.txt` is the per-column arm's log; `train_log_table_cards.json` is the one-pass arm's.
