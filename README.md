# egraph

Optimize multi-output arithmetic DAGs before CKKS compilation. The optimizer searches for cheaper arrangements of additions and multiplications while preserving output order, repeated outputs and shared computations.

## Build

Use a recent stable Rust toolchain with edition 2024 support. Place these three directories side by side.

```text
workspace/
  egg_local/       # modified egg with RunnerLocal and pruning support, b47c5d4
  fhe_cost_model/  # requires CostTable::eva and depth bands
  egraph/          # this repository
```

From `egraph/`, run the tests and optimize the included example.

```sh
cargo test --release --locked
cargo run --release --locked -- --optimize examples/input.txt result.txt
cargo run --release --locked -- --score result.txt
cargo run --release --locked -- --optimize examples/input.txt another.txt --extract-ms 20
```

Use a new output path for each call. The program refuses to overwrite an existing result or audit directory. For the no-argument entry point, provide your own `dag.txt` in the current directory. The result is written to `opt_dags/best.txt`.

## Input and output

Each line defines a symbol or combines two previously defined nodes. List every required output slot on the last line. For example, the first and third outputs below share the same value.

```text
n0 = a
n1 = b
n2 = n0 * n0
n3 = n2 + n1
outputs = n3, n2, n3
```

## Search

1. Record a checkpoint whenever critical-path-guided saturation lowers multiplication depth. Sweep integer depth budgets from the best observed depth to the input depth.
2. For each seed, probe up to four neighboring operations and extend the region by up to three operations. Prefer a newly exposed shared product or a possible reduction in level alignment. Fall back to a reproducible dispersed draw.
3. Propagate level requests backward from all output slots. Jointly choose one implementation per live class using memoization and a lower bound. A 5 ms soft limit applies to each extraction pool.
4. Only accept a strictly cheaper feasible DAG after checking its output slots, price, depth and remaining seed coverage. Revisit affected regions, reducing the neighborhood following a cutoff. Stop on an empty or stalled pass, or after four passes.

### Global depth and prices

The default analytical profile uses one retained output limb and explicit alignment copies. The EVA 4096-slot, 48/12 profile predicts N=8192 for MD 0–2, 16384 for MD 3–6 and 32768 for MD 7 and up. The observed range is MD 1–10. Values outside it use the nearest band. The model library owns this mapping.

Budget D is an upper bound. Each complete candidate pays for its entire graph at the degree implied by its **achieved global MD**. For example, at D=7 a depth-6 candidate uses N=16384, even though the budget allows N=32768. The lower bound uses the cheapest degree reachable by the pool. Memoization compares prefix costs at every possible degree. Measure actual parameters, execution time and numerical error on the backend separately.

Append `--extract-ms MS` to any optimization command to set a nonnegative per-pool time limit. The default is 5 ms. Zero immediately cuts off extraction, leaving Phase 1 and saturation unchanged. The Rust library also exposes `phase2::optimize_with_limit`. The old `optimize` wrapper uses the default.

Normal runs print budget_N, achieved N and cutoff counters per D, then whole-run totals. `truncation_rate` is the fraction of observed visits whose extractor set `truncated`, including interrupted searches that committed a valid result. Zero visits gives zero. In deadline modes, `summary.csv` includes n, extract_ms, visits, truncated and truncation_rate. These count completed visit reports received by the controller before the cutoff. A killed worker's unfinished visit is excluded.

## Other commands

Run these with the release binary, or after `cargo run --release --locked --`.

| Arguments | Purpose |
| --- | --- |
| `--optimize-zero INPUT OUTPUT` | Use zero-copy alignment pricing. |
| `--score INPUT [N]` | Price the explicit and shared graphs at the predicted N. Supply N to force a fixed degree. |
| `--budget INPUT NEW_DIR v6 MS` | Apply an external deadline in milliseconds. |
| `--budget-split INPUT NEW_DIR v6 MS` | Reserve time for joint extraction by capping Phase 1 at a quarter of the worker budget and reducing saturation limits. |

The split mode also accepts `shared` for normalization only and `short` for Phase 1 plus checkpoint export. The controller keeps the raw input as a fallback and only accepts complete verified candidates. At zero milliseconds it returns the original bytes. The result is in `best.txt`. Inspect `summary.csv` for delivery time and completion, and `visits.csv` in split mode for local cutoffs. Parsing, worker cleanup and file I/O can exceed the requested time.
