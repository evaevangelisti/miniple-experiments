# MiniPLE Experiments

Measure how model changes affect MiniPLE at a fixed training budget.

<!-- installation -->

## Installation

Install with Python 3.12 and include the tools for preparing the course corpus.

```sh
python -m pip install '.[prepare]'
```

The `prepare` extra is optional when the corpus is already available.

<!-- usage -->

## Usage

### `mple`

Open an experiment directory, edit its `experiment.toml` and select **Run**.

```sh
mple experiments/<experiment>
```

For a larger run, set `scale = "large"` in the plan. To test a modified checkout, set `source` under `[feature]`.

The run uses a compatible baseline from the workspace or measures one when needed.

| Option | Default | Description |
| --- | --- | --- |
| `-b`, `--baseline` | Automatic | Use the completed baseline in the specified directory. |

### `mple configure`

Set the hardware profile, checkout and corpus paths for the workspace.

```sh
mple configure
```

The first command opens this setup automatically.
