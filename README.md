# MiniPLE Experiments

Measure how model changes affect MiniPLE at a fixed training budget.

<!-- installation -->

## Installation

Install with Python 3.12.

```sh
python -m pip install '.[prepare]'
```

The `prepare` extra is optional when the corpus is already available.

<!-- usage -->

## Usage

### `mple`

Edit `experiment.toml` and select **Run**.

```sh
mple experiments/<experiment>
```

| Option | Default | Description |
| --- | --- | --- |
| `--scale <name>` | `pilot` | Choose the training budget. |

| Scale | Baseline parameters | Training tokens per arm | Seeds |
| --- | ---: | ---: | ---: |
| `pilot` | 2,435,212 | 131,072 | 3 |
| `large` | 5,847,088 | 8,388,608 | 1 |

Set `source` under `[feature]` to test a modified checkout.

Compatible baselines are reused. Missing baselines are trained and cached.

### `mple configure`

Choose the hardware, checkout, corpus and baseline cache.

```sh
mple configure
```

Setup saves paths in `.mple.toml`. The corpus defaults to `data/corpus` and the baseline cache to `baselines/`.
