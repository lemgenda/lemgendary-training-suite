"""Comment-preserving YAML AST line-span patcher for training-suite configs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


class YamlPatchError(ValueError):
    """Raised when a YAML document cannot be parsed or patched."""


class _IndentedSafeDumper(yaml.SafeDumper):
    """SafeDumper subclass enforcing 2-space indentation on sequence items under mappings."""

    def increase_indent(self, flow: bool = False, indentless: bool = False) -> Any:
        return super().increase_indent(flow=False, indentless=False)


def _find_mapping_pair(
    mapping: yaml.MappingNode,
    key: str,
) -> tuple[yaml.Node, yaml.Node] | None:
    for k_node, v_node in mapping.value:
        if isinstance(k_node, yaml.ScalarNode) and k_node.value == key:
            return k_node, v_node
    return None


def _render_entry_lines(entry_key: str, entry_value: Any, indent: int) -> list[str]:
    dumped = yaml.dump(
        {entry_key: entry_value},
        Dumper=_IndentedSafeDumper,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=96,
    )
    prefix = " " * indent
    return [f"{prefix}{line}" if line else "" for line in dumped.splitlines()]


def _entry_line_span(
    target_map: yaml.MappingNode,
    idx: int,
    total_lines: int,
) -> tuple[int, int]:
    """Return ``(start_line, end_line)`` for item ``idx`` in ``target_map``."""
    k_node, v_node = target_map.value[idx]
    start_line = k_node.start_mark.line
    if idx + 1 < len(target_map.value):
        end_line = target_map.value[idx + 1][0].start_mark.line
        return start_line, end_line
    end_line = v_node.end_mark.line
    if isinstance(v_node, yaml.ScalarNode) and v_node.end_mark.column > 0:
        end_line += 1
    return start_line, min(end_line, total_lines)


def _resolve_target_map(
    root: yaml.MappingNode, parent_key: str | None
) -> tuple[yaml.MappingNode | None, int]:
    if parent_key is None:
        return root, 0
    pair = _find_mapping_pair(root, parent_key)
    if pair is None:
        return None, 2
    _, parent_val = pair
    if not isinstance(parent_val, yaml.MappingNode):
        raise YamlPatchError(f"Key '{parent_key}' must be a mapping.")
    return parent_val, pair[0].start_mark.column + 2


def upsert_mapping_entry(
    yaml_text: str,
    parent_key: str | None,
    entry_key: str,
    entry_value: Any,
) -> str:
    """Insert or replace ``entry_key`` under ``parent_key`` (or root), keeping comments."""
    root = yaml.compose(yaml_text)
    if not isinstance(root, yaml.MappingNode):
        raise YamlPatchError("Root YAML document must be a mapping.")

    lines = yaml_text.splitlines(keepends=False)
    had_trailing_nl = yaml_text.endswith("\n")
    target_map, indent = _resolve_target_map(root, parent_key)
    if target_map is None:
        lines.extend([f"{parent_key}:", *_render_entry_lines(entry_key, entry_value, indent)])
        return "\n".join(lines) + ("\n" if had_trailing_nl else "")

    existing_idx = next(
        (
            i
            for i, (k_node, _) in enumerate(target_map.value)
            if isinstance(k_node, yaml.ScalarNode) and k_node.value == entry_key
        ),
        None,
    )
    rendered = _render_entry_lines(entry_key, entry_value, indent)
    if existing_idx is not None:
        start_line, end_line = _entry_line_span(target_map, existing_idx, len(lines))
        updated = [*lines[:start_line], *rendered, *lines[end_line:]]
    else:
        insert_at = (
            _entry_line_span(target_map, len(target_map.value) - 1, len(lines))[1]
            if target_map.value
            else target_map.end_mark.line + 1
        )
        updated = [*lines[:insert_at], *rendered, *lines[insert_at:]]

    return "\n".join(updated) + ("\n" if had_trailing_nl else "")


def delete_mapping_entry(
    yaml_text: str,
    parent_key: str | None,
    entry_key: str,
) -> str:
    """Remove ``entry_key`` under ``parent_key`` (or root), keeping all other lines."""
    root = yaml.compose(yaml_text)
    if not isinstance(root, yaml.MappingNode):
        raise YamlPatchError("Root YAML document must be a mapping.")

    if parent_key is None:
        target_map = root
    else:
        pair = _find_mapping_pair(root, parent_key)
        if pair is None or not isinstance(pair[1], yaml.MappingNode):
            raise YamlPatchError(f"Mapping '{parent_key}' not found.")
        target_map = pair[1]

    existing_idx = next(
        (
            i
            for i, (k_node, _) in enumerate(target_map.value)
            if isinstance(k_node, yaml.ScalarNode) and k_node.value == entry_key
        ),
        None,
    )
    if existing_idx is None:
        raise YamlPatchError(f"Entry '{entry_key}' not found.")

    lines = yaml_text.splitlines(keepends=False)
    had_trailing_nl = yaml_text.endswith("\n")
    start_line, end_line = _entry_line_span(target_map, existing_idx, len(lines))
    updated = [*lines[:start_line], *lines[end_line:]]
    return "\n".join(updated) + ("\n" if had_trailing_nl else "")


def _format_inline_scalar(value: Any) -> str:
    dumped = yaml.safe_dump(value, default_flow_style=True, allow_unicode=True).splitlines()[0]
    if dumped.endswith("..."):
        dumped = dumped[:-3].strip()
    return dumped


def _apply_scalar_edits(
    mapping_node: yaml.MappingNode,
    new_data: dict[str, Any],
    edits: list[tuple[int, int, str]],
    missing: list[tuple[yaml.MappingNode, str, Any]],
) -> None:
    """Collect character-span edits for changed leaf values while preserving comments."""
    existing_keys: set[str] = set()
    for k_node, v_node in mapping_node.value:
        if not isinstance(k_node, yaml.ScalarNode):
            continue
        key = k_node.value
        if key not in new_data:
            continue
        existing_keys.add(key)
        new_val = new_data[key]
        if isinstance(v_node, yaml.MappingNode) and isinstance(new_val, dict):
            _apply_scalar_edits(v_node, new_val, edits, missing)
            continue
        current_val = yaml.safe_load(yaml.serialize(v_node))
        if current_val == new_val:
            continue
        if isinstance(new_val, dict):
            # Replace scalar/null with mapping block via line splice fallback is handled separately
            edits.append(
                (
                    v_node.start_mark.index,
                    v_node.end_mark.index,
                    _format_inline_scalar(new_val),
                )
            )
        else:
            edits.append(
                (
                    v_node.start_mark.index,
                    v_node.end_mark.index,
                    _format_inline_scalar(new_val),
                )
            )

    for key, val in new_data.items():
        if key not in existing_keys and val is not None:
            missing.append((mapping_node, key, val))


def _append_missing_keys(
    result: str,
    root: yaml.MappingNode,
    missing: list[tuple[yaml.MappingNode, str, Any]],
) -> str:
    for parent_node, key, val in missing:
        if parent_node is root:
            result = upsert_mapping_entry(result, None, key, val)
            continue
        parent_line = parent_node.start_mark.line
        lines = result.splitlines(keepends=False)
        raw_line = lines[parent_line]
        indent_len = len(raw_line) - len(raw_line.lstrip())
        extra_line = 1 if parent_node.end_mark.column > 0 else 0
        insert_at = parent_node.end_mark.line + extra_line
        rendered = _render_entry_lines(key, val, indent_len)
        lines = [*lines[:insert_at], *rendered, *lines[insert_at:]]
        result = "\n".join(lines) + ("\n" if result.endswith("\n") else "")
    return result


def patch_mapping_preserve_comments(yaml_text: str, updated_data: dict[str, Any]) -> str:
    """Update changed leaf values in-place so all YAML comments remain intact."""
    root = yaml.compose(yaml_text)
    if not isinstance(root, yaml.MappingNode):
        raise YamlPatchError("Root YAML document must be a mapping.")

    edits: list[tuple[int, int, str]] = []
    missing: list[tuple[yaml.MappingNode, str, Any]] = []
    _apply_scalar_edits(root, updated_data, edits, missing)

    result = yaml_text
    for start_idx, end_idx, replacement in sorted(edits, key=lambda e: e[0], reverse=True):
        result = result[:start_idx] + replacement + result[end_idx:]

    return _append_missing_keys(result, root, missing) if missing else result


def atomic_write_with_backup(target_path: Path, content: str) -> None:
    """Write ``<target>.bak`` if target exists, then atomically replace target."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists():
        bak_path = target_path.with_suffix(target_path.suffix + ".bak")
        bak_path.write_bytes(target_path.read_bytes())
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, target_path)
