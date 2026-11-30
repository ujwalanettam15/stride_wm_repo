# Failure and error analysis (computed from saved results; nothing re-run)

## 1. Cells where a model is worse than copying the last frame (cube position error, cm)
Copy-last never moves the cube, so it is the right answer while the cube is at rest (Reach). A model that loses here is adding drift to static content.

| depth | phase | model | model_cm | copy_last_cm | excess_cm |
|---|---|---|---|---|---|
| 8 | reach | chunk k=1 | 5.68 | 3.11 | 2.57 |
| 8 | reach | chunk k=2 | 4.52 | 3.11 | 1.41 |
| 8 | reach | chunk k=4 | 3.99 | 3.11 | 0.88 |
| 8 | reach | chunk k=8 | 3.50 | 3.11 | 0.39 |
| 40 | reach | DINO-WM k=5 | 6.70 | 4.45 | 2.25 |
| 40 | reach | chunk k=1 | 10.98 | 4.45 | 6.53 |
| 40 | reach | chunk k=2 | 7.38 | 4.45 | 2.93 |
| 40 | reach | chunk k=4 | 6.57 | 4.45 | 2.11 |
| 40 | reach | chunk k=5 | 6.04 | 4.45 | 1.59 |
| 40 | reach | chunk k=8 | 5.04 | 4.45 | 0.59 |

## 2. Error per recursive call, and seed divergence
mse at the first call vs at the deepest shared depth; gap = max - min over seeds of mean latent MSE. Equal gaps at the first call that widen with depth are compounding, not seed luck.

|  | first_call_depth | mse_first | mse_at_40 | seed_gap_first | seed_gap_40 |
|---|---|---|---|---|---|
| DINO-WM k=5 | 5 | 0.21 | 0.35 | 0.00 | 0.01 |
| chunk k=1 | 1 | 0.15 | 0.59 | 0.00 | 0.24 |
| chunk k=2 | 2 | 0.17 | 0.44 | 0.00 | 0.06 |
| chunk k=4 | 4 | 0.20 | 0.41 | 0.00 | 0.00 |
| chunk k=5 | 5 | 0.21 | 0.34 | 0.00 | 0.02 |
| chunk k=8 | 8 | 0.23 | 0.36 | 0.00 | 0.10 |

## 3. Planning: success and progress by how far the cube starts from the goal
Success needs the cube within 4 cm. A start under 8 cm needs a nudge of at most 4 cm, so successes there are weak evidence of planning. Progress = start distance minus final distance (cm).

| model | start | pairs | success | ci | progress_cm |
|---|---|---|---|---|---|
| DINO-WM k=5 | <8 cm | 2 | 2/2 | 34-100% | 3.60 |
| DINO-WM k=5 | 8-15 cm | 1 | 0/1 | 0-79% | -1.80 |
| DINO-WM k=5 | >=15 cm | 2 | 0/2 | 0-66% | 6.10 |
| chunk k=1 | <8 cm | 2 | 1/2 | 9-91% | 2.20 |
| chunk k=1 | 8-15 cm | 1 | 0/1 | 0-79% | -0.70 |
| chunk k=1 | >=15 cm | 2 | 0/2 | 0-66% | 0.40 |
| chunk k=2 | <8 cm | 2 | 1/2 | 9-91% | 2.10 |
| chunk k=2 | 8-15 cm | 1 | 0/1 | 0-79% | 0.00 |
| chunk k=2 | >=15 cm | 2 | 0/2 | 0-66% | 4.20 |
| chunk k=4 | <8 cm | 2 | 1/2 | 9-91% | 0.10 |
| chunk k=4 | 8-15 cm | 1 | 0/1 | 0-79% | -0.60 |
| chunk k=4 | >=15 cm | 2 | 0/2 | 0-66% | -0.00 |
| chunk k=5 | <8 cm | 2 | 0/2 | 0-66% | -5.40 |
| chunk k=5 | 8-15 cm | 1 | 0/1 | 0-79% | -2.10 |
| chunk k=5 | >=15 cm | 2 | 0/2 | 0-66% | 3.90 |
| chunk k=8 | <8 cm | 2 | 1/2 | 9-91% | -1.70 |
| chunk k=8 | 8-15 cm | 1 | 0/1 | 0-79% | 0.00 |
| chunk k=8 | >=15 cm | 2 | 0/2 | 0-66% | 3.80 |
| expert replay | <8 cm | 2 | 1/2 | 9-91% | 0.60 |
| expert replay | 8-15 cm | 1 | 1/1 | 21-100% | 10.70 |
| expert replay | >=15 cm | 2 | 2/2 | 34-100% | 21.20 |

Successes from planners with start < 8 cm: 6 of 6.
No random-action null in this log yet (eval_plan.py --ckpts random); until there is, no success rate here can be called better than chance.

Note: this log predates goal/horizon alignment (H = 40 with 25-step goals), so the cost compared frames up to 15 steps apart.
