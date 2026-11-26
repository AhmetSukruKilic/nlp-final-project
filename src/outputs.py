"""Output names for base and fine-tuned runs (Q10, ADR-QL08).

Without a tag every name is unchanged, so base outputs stay byte-identical. With a tag (for example
`lm_seed0`), `_{tag}` goes before the extension: `vlm_layers.csv` -> `vlm_layers_lm_seed0.csv`,
`nearest/x.png` -> `nearest/x_lm_seed0.png`. One helper for run_vlm, run_behaviour and run_conflict.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path, PurePath

TAG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def check_tag(tag: str) -> str:
    """The tag itself; ValueError for an empty tag or one with a slash, space, dot or other character."""
    if not isinstance(tag, str) or not TAG_RE.fullmatch(tag):
        raise ValueError(f"tag must be letters, digits, '_' or '-' (starting with a letter or digit), got {tag!r}")
    return tag


def tagged(name, tag: str | None):
    """`name` with `_{tag}` before its extension; unchanged when tag is None. Keeps folders and the type
    (str in, str out; Path in, Path out)."""
    if tag is None:
        return name
    check_tag(tag)
    p = PurePath(name)
    if not p.suffix:
        raise ValueError(f"{name!r} has no extension")
    out = p.with_name(f"{p.stem}_{tag}{p.suffix}")
    return out.as_posix() if isinstance(name, str) else type(name)(out)


def check_adapter_args(adapter: str | None, tag: str | None, loads_model: bool) -> None:
    """Rules for the --adapter/--tag flags of the evaluation scripts. An adapter needs a tag, so base
    outputs are never overwritten. A tag without an adapter is allowed only when no model is loaded
    (rebuilding tables from tagged hidden states); otherwise base-model numbers would carry an adapter tag."""
    if tag is not None:
        check_tag(tag)
    if adapter is not None and tag is None:
        raise ValueError("--adapter needs --tag: refusing to overwrite the base model's outputs")
    if adapter is None and tag is not None and loads_model:
        raise ValueError("--tag without --adapter would label base-model results with an adapter tag")


def adapter_meta(adapter: str | None) -> dict | None:
    """{"path", "config_sha256"} of a PEFT adapter folder, for the meta JSON files; None for the base model."""
    if adapter is None:
        return None
    cfg = Path(adapter) / "adapter_config.json"
    return {"path": str(adapter), "config_sha256": hashlib.sha256(cfg.read_bytes()).hexdigest()}
