"""Soft-keyboard (IME) avoidance primitives.

The six ``kbd_*`` functions model the fixes described by the task:

* :func:`kbd_visible_recalc` - recompute the inset against the *visible* window
  area instead of the full-window geometry.
* :func:`kbd_height_callback` - take the keyboard height from the change
  callback payload, never from the start of the show animation (which may be
  stale after switching third-party keyboards).
* :func:`kbd_caret_scroll` - scroll so that the caret line stays visible.
* :func:`kbd_bottom_bar` - place the fixed bottom bar above the keyboard and
  reserve its height in the content inset so it cannot cover the input.
* :func:`kbd_split_width` - derive split-screen proportions from the actual
  window/keyboard widths instead of assuming full-width coverage.
* :func:`kbd_focus_restore` - reset the focus to the previously focused editor
  when the keyboard is restored/dismissed.

The remaining ``*_kbdinset`` helpers form a tiny deterministic pipeline around
those primitives: load -> build -> render/validate/metrics/audit/replay.  They
accept loose, JSON-like input (scalars, mappings, sequences, JSON strings) so
that a partially-known device snapshot never raises.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

DEFAULT_VIEWPORT = {"left": 0.0, "top": 0.0, "right": 360.0, "bottom": 800.0}
DEFAULT_CARET_HEIGHT = 20.0
DEFAULT_BAR_HEIGHT = 56.0
DEFAULT_SPLIT_RATIO = 0.5
DEFAULT_CONFIG = {
    "viewport": dict(DEFAULT_VIEWPORT),
    "keyboard_height": 0.0,
    "safe_area_bottom": 0.0,
    "bar_height": DEFAULT_BAR_HEIGHT,
    "split_ratio": DEFAULT_SPLIT_RATIO,
    "scroll_top": 0.0,
}

_EPS = 1e-9


# ---------------------------------------------------------------------------
# Small coercion helpers
# ---------------------------------------------------------------------------


def _num(value: Any, default: float = 0.0) -> float:
    """Best-effort finite float conversion; invalid input yields ``default``."""

    if isinstance(value, bool) or value is None:
        return float(default)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(number):
        return float(default)
    return number


def _first(data: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return default


def _make_rect(left: float, top: float, right: float, bottom: float) -> dict[str, float]:
    if right < left:
        right = left
    if bottom < top:
        bottom = top
    return {
        "left": left,
        "top": top,
        "right": right,
        "bottom": bottom,
        "width": right - left,
        "height": bottom - top,
    }


def _rect(value: Any, default: Mapping[str, float] | None = None) -> dict[str, float]:
    """Normalise a viewport-like value into ``{left, top, right, bottom, ...}``."""

    base = default or DEFAULT_VIEWPORT
    if isinstance(value, Mapping):
        left = _num(_first(value, ("left", "x")), base["left"])
        top = _num(_first(value, ("top", "y")), base["top"])
        right = _first(value, ("right", "x2"))
        bottom = _first(value, ("bottom", "y2"))
        width = _first(value, ("width", "w"))
        height = _first(value, ("height", "h"))
        # An explicit size wins over inherited/default edges: a partial
        # viewport such as {"width": 400, "height": 900} must not keep the
        # default 360x800 edges.
        if width is not None:
            right = left + max(0.0, _num(width, 0.0))
        elif right is None:
            right = base["right"]
        if height is not None:
            bottom = top + max(0.0, _num(height, 0.0))
        elif bottom is None:
            bottom = base["bottom"]
        return _make_rect(left, top, _num(right, right), _num(bottom, bottom))
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) >= 4
    ):
        return _make_rect(
            _num(value[0], base["left"]),
            _num(value[1], base["top"]),
            _num(value[2], base["right"]),
            _num(value[3], base["bottom"]),
        )
    return _make_rect(base["left"], base["top"], base["right"], base["bottom"])


def _caret_rect(value: Any) -> dict[str, float]:
    """Normalise a caret description to a content-coordinate rectangle."""

    if isinstance(value, Mapping):
        top = _num(_first(value, ("top", "y", "caret_top", "line_top")), 0.0)
        height = _num(
            _first(value, ("height", "line_height", "caret_height")),
            DEFAULT_CARET_HEIGHT,
        )
        bottom = _num(_first(value, ("bottom", "y2", "caret_bottom")), top + height)
        left = _num(_first(value, ("left", "x")), 0.0)
        right = _num(_first(value, ("right", "x2")), left)
        return _make_rect(left, top, right, max(top, bottom))
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) >= 2
    ):
        top = _num(value[0], 0.0)
        height = max(0.0, _num(value[1], DEFAULT_CARET_HEIGHT))
        return _make_rect(0.0, top, 0.0, top + height)
    top = _num(value, 0.0)
    return _make_rect(0.0, top, 0.0, top + DEFAULT_CARET_HEIGHT)


# ---------------------------------------------------------------------------
# Fix 1: avoidance is recomputed against the visible area
# ---------------------------------------------------------------------------


def kbd_visible_recalc(
    value: Any = None,
    *,
    viewport: Any = None,
    keyboard_height: Any = None,
    safe_area_bottom: Any = None,
    top_bar_height: Any = None,
) -> dict[str, Any]:
    """Recompute the bottom inset from the window that is *actually visible*.

    ``keyboard_height`` must describe how much of the window the keyboard
    currently covers.  Safe-area padding is merged into that coverage (not
    added twice), and the visible rectangle shrinks from the bottom while any
    top bar shrinks it from the top.

    Accepts a scalar keyboard height or a mapping with aliases such as
    ``{"viewport": ..., "keyboard_height": ...}``.
    """

    data: Mapping[str, Any] = value if isinstance(value, Mapping) else {}
    if viewport is None:
        viewport = _first(data, ("viewport", "window", "window_rect", "screen"))
    if keyboard_height is None:
        if isinstance(value, Mapping):
            keyboard_height = _first(
                data,
                ("keyboard_height", "keyboard", "ime_height", "height", "inset_bottom"),
                0.0,
            )
        elif value is not None:
            keyboard_height = value
        else:
            keyboard_height = 0.0
    if safe_area_bottom is None:
        safe_area_bottom = _first(
            data, ("safe_area_bottom", "safe_bottom", "safe_inset_bottom"), 0.0
        )
    if top_bar_height is None:
        top_bar_height = _first(
            data, ("top_bar_height", "status_bar_height", "top_inset"), 0.0
        )

    rect = _rect(viewport)
    window_height = rect["height"]
    keyboard = max(0.0, _num(keyboard_height, 0.0))
    safe = max(0.0, _num(safe_area_bottom, 0.0))
    top_inset = max(0.0, _num(top_bar_height, 0.0))

    # The keyboard already includes the home-indicator safe area on most
    # platforms; take the larger value rather than summing them.
    covered = min(window_height, max(keyboard, safe))
    visible_top = rect["top"] + top_inset
    visible_bottom = max(visible_top, rect["bottom"] - covered)
    visible_height = max(0.0, visible_bottom - visible_top)

    return {
        "viewport": rect,
        "window_height": window_height,
        "window_width": rect["width"],
        "keyboard_height": keyboard,
        "safe_area_bottom": safe,
        "top_bar_height": top_inset,
        "covered_bottom": covered,
        "inset_bottom": covered,
        "keyboard_inset": covered,
        "visible_top": visible_top,
        "visible_bottom": visible_bottom,
        "visible_height": visible_height,
        "visible_rect": _make_rect(
            rect["left"], visible_top, rect["right"], visible_bottom
        ),
    }


# ---------------------------------------------------------------------------
# Fix 2: height comes from the change callback, not the animation start
# ---------------------------------------------------------------------------


def kbd_height_callback(
    value: Any = None,
    *,
    previous: Any = None,
    height: Any = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Update the keyboard height from the change-callback payload.

    The callback payload wins.  If it is missing (``None``), the previous
    height is kept; the animation-start height is deliberately ignored because
    it is stale after the user switches keyboards mid-animation.
    """

    data: Mapping[str, Any] = value if isinstance(value, Mapping) else {}
    if height is None:
        if isinstance(value, Mapping):
            height = _first(
                data,
                (
                    "height",
                    "new_height",
                    "to_height",
                    "callback_height",
                    "current_height",
                ),
                None,
            )
        elif value is not None:
            height = value
    if previous is None:
        previous = _first(
            data,
            ("previous", "previous_height", "old_height", "from_height"),
            0.0,
        )

    old = max(0.0, _num(previous, 0.0))
    # A missing callback value must not fall back to the animation start.
    current = old if height is None else max(0.0, _num(height, old))
    animated_from = _first(
        data, ("animated_from", "start_height", "animation_start_height")
    )

    return {
        "previous_height": old,
        "old_height": old,
        "height": current,
        "new_height": current,
        "current_height": current,
        "delta": current - old,
        "changed": abs(current - old) > _EPS,
        "source": source or "callback",
        "ignored_start_height": None
        if animated_from is None
        else _num(animated_from, 0.0),
    }


# ---------------------------------------------------------------------------
# Fix 3: scroll aligned to the caret
# ---------------------------------------------------------------------------


def kbd_caret_scroll(
    value: Any = None,
    *,
    caret: Any = None,
    viewport: Any = None,
    inset_bottom: Any = None,
    scroll_top: Any = None,
    content_height: Any = None,
    margin: Any = 0.0,
) -> dict[str, Any]:
    """Scroll the content so the caret line stays inside the visible area.

    ``caret`` and ``scroll_top`` are content coordinates.  The visible content
    window is ``[scroll_top, scroll_top + visible_height]`` where the visible
    height already excludes the keyboard inset.  When the caret leaves that
    window the offset is aligned to the caret edge (plus an optional margin).
    """

    data: Mapping[str, Any] = value if isinstance(value, Mapping) else {}
    if caret is None:
        if isinstance(value, Mapping):
            caret = _first(data, ("caret", "caret_rect", "caret_top"), data)
        else:
            caret = value if value is not None else 0.0
    if viewport is None:
        viewport = _first(data, ("viewport", "window", "window_rect", "screen"))
    if inset_bottom is None:
        inset_bottom = _first(
            data,
            ("inset_bottom", "keyboard_inset", "keyboard_height", "covered_bottom"),
            0.0,
        )
    if scroll_top is None:
        scroll_top = _first(
            data, ("scroll_top", "scroll_offset", "current_offset", "offset"), 0.0
        )
    if content_height is None:
        content_height = _first(data, ("content_height", "scroll_height"), None)
    if "margin" in data and _num(margin, 0.0) == 0.0:
        margin = _first(data, ("margin", "caret_margin"), margin)

    rect = _rect(viewport)
    caret_rect = _caret_rect(caret)
    top_inset = max(0.0, _num(_first(data, ("top_bar_height", "top_inset")), 0.0))
    inset = max(0.0, _num(inset_bottom, 0.0))
    visible_top = rect["top"] + top_inset
    visible_bottom = max(visible_top, rect["bottom"] - inset)
    visible_height = max(0.0, visible_bottom - visible_top)

    current = max(0.0, _num(scroll_top, 0.0))
    pad = max(0.0, _num(margin, 0.0))
    caret_top = caret_rect["top"]
    caret_bottom = caret_rect["bottom"]

    target = current
    if caret_top - pad < current:
        # Caret is above the viewport: align its top edge.
        target = max(0.0, caret_top - pad)
    elif caret_bottom + pad > current + visible_height:
        # Caret is below the viewport: align its bottom edge.
        target = max(0.0, caret_bottom + pad - visible_height)

    max_scroll = _first(data, ("max_scroll", "max_offset"), None)
    if max_scroll is None and content_height is not None:
        max_scroll = max(0.0, _num(content_height, 0.0) - visible_height)
    if max_scroll is not None:
        target = min(target, max(0.0, _num(max_scroll, 0.0)))

    aligned = target <= caret_top + _EPS and caret_bottom <= target + visible_height + _EPS

    return {
        "caret": caret_rect,
        "caret_rect": caret_rect,
        "caret_top": caret_top,
        "caret_bottom": caret_bottom,
        "previous_offset": current,
        "scroll_top": current,
        "target_offset": target,
        "scroll_offset": target,
        "offset": target,
        "delta": target - current,
        "visible_top": visible_top,
        "visible_bottom": visible_bottom,
        "visible_height": visible_height,
        "aligned": aligned,
    }


# ---------------------------------------------------------------------------
# Fix 4: bottom bar yields by layer
# ---------------------------------------------------------------------------


def kbd_bottom_bar(
    value: Any = None,
    *,
    bar_height: Any = None,
    inset_bottom: Any = None,
    viewport: Any = None,
    z_index: Any = None,
) -> dict[str, Any]:
    """Place the fixed bottom bar above the keyboard and reserve its space.

    ``inset_bottom`` is the keyboard height.  The bar is offset by exactly that
    inset (it rests on top of the keyboard) and the scrollable content reserves
    ``inset + bar_height`` at the bottom, so neither the bar nor the keyboard
    can cover the focused input.
    """

    data: Mapping[str, Any] = value if isinstance(value, Mapping) else {}
    if bar_height is None:
        if isinstance(value, Mapping):
            bar_height = _first(data, ("bar_height", "height", "bottom_bar_height"))
        elif value is not None:
            bar_height = value
    if bar_height is None:
        bar_height = DEFAULT_BAR_HEIGHT
    if inset_bottom is None:
        inset_bottom = _first(
            data,
            ("inset_bottom", "keyboard_inset", "keyboard_height", "covered_bottom"),
            0.0,
        )
    if viewport is None:
        viewport = _first(data, ("viewport", "window", "window_rect", "screen"))
    if z_index is None:
        z_index = _first(data, ("z_index", "elevation"), 20)

    bar = max(0.0, _num(bar_height, DEFAULT_BAR_HEIGHT))
    inset = max(0.0, _num(inset_bottom, 0.0))
    bar_offset = inset
    bar_top_inset = bar_offset + bar
    layer = int(_num(z_index, 20))

    result: dict[str, Any] = {
        "bar_height": bar,
        "keyboard_inset": inset,
        "inset_bottom": inset,
        "bar_offset": bar_offset,
        "bar_bottom_inset": bar_offset,
        "bar_top_inset": bar_top_inset,
        "content_inset_bottom": bar_top_inset,
        "layered": True,
        "z_index": layer,
        "covers_input": False,
        "reserves_content": True,
    }

    if viewport is not None:
        rect = _rect(viewport)
        bar_bottom = rect["bottom"] - bar_offset
        bar_top = bar_bottom - bar
        result["bar_bottom"] = bar_bottom
        result["bar_top"] = bar_top
        result["bar_rect"] = _make_rect(rect["left"], bar_top, rect["right"], bar_bottom)
        content_bottom = rect["bottom"] - bar_top_inset
        result["content_bottom"] = content_bottom
        result["content_rect"] = _make_rect(
            rect["left"], rect["top"], rect["right"], content_bottom
        )
    else:
        result["bar_bottom"] = bar_offset
        result["bar_top"] = bar_top_inset

    return result


# ---------------------------------------------------------------------------
# Fix 5: split-screen width comes from the window geometry
# ---------------------------------------------------------------------------


def kbd_split_width(
    value: Any = None,
    *,
    window_width: Any = None,
    keyboard_width: Any = None,
    split_ratio: Any = None,
    keyboard_height: Any = None,
) -> dict[str, Any]:
    """Convert split-screen keyboard coverage using the real window width.

    In split mode the keyboard only occupies a fraction of the window width;
    the remaining space is blank on both sides.  The inset logic therefore has
    to use the measured keyboard width rather than the full window width.
    """

    data: Mapping[str, Any] = value if isinstance(value, Mapping) else {}
    if window_width is None:
        if isinstance(value, Mapping):
            window_width = _first(
                data, ("window_width", "width", "screen_width", "viewport_width")
            )
        elif value is not None:
            window_width = value
    if window_width is None:
        window_width = DEFAULT_VIEWPORT["right"] - DEFAULT_VIEWPORT["left"]
    if keyboard_width is None:
        keyboard_width = _first(
            data, ("keyboard_width", "ime_width", "keyboard_pane_width")
        )
    if split_ratio is None:
        split_ratio = _first(data, ("split_ratio", "ratio", "width_ratio"))
    if keyboard_height is None:
        keyboard_height = _first(
            data, ("keyboard_height", "ime_height", "inset_bottom", "height"), 0.0
        )

    window = max(0.0, _num(window_width, 0.0))
    ratio = _num(split_ratio, DEFAULT_SPLIT_RATIO)
    ratio = min(1.0, max(0.0, ratio))

    if keyboard_width is None:
        keyboard = window * ratio
    else:
        keyboard = max(0.0, _num(keyboard_width, 0.0))
        keyboard = min(keyboard, window)

    blank = max(0.0, window - keyboard) / 2.0
    coverage = keyboard / window if window > 0 else 0.0

    return {
        "window_width": window,
        "keyboard_width": keyboard,
        "keyboard_height": max(0.0, _num(keyboard_height, 0.0)),
        "keyboard_ratio": ratio,
        "coverage_ratio": coverage,
        "left_blank": blank,
        "right_blank": blank,
        "uses_full_width": abs(keyboard - window) <= _EPS,
        "split": keyboard < window - _EPS,
        "inset_bottom": max(0.0, _num(keyboard_height, 0.0)),
    }


# ---------------------------------------------------------------------------
# Fix 6: focus reset on restore
# ---------------------------------------------------------------------------


def kbd_focus_restore(
    value: Any = None,
    *,
    focused: Any = None,
    previous_focus: Any = None,
    keyboard_visible: Any = None,
) -> dict[str, Any]:
    """Reset focus when the keyboard is restored/dismissed.

    While the keyboard is visible the current editor keeps focus.  Once it is
    dismissed the focus is reset to the previously focused editor (or cleared),
    so a later show does not resume from a stale field.
    """

    data: Mapping[str, Any] = value if isinstance(value, Mapping) else {}
    if focused is None:
        if isinstance(value, Mapping):
            focused = _first(
                data, ("focused", "current_focus", "focus", "focus_id", "editor")
            )
        elif value is not None:
            focused = value
    if previous_focus is None:
        previous_focus = _first(
            data,
            ("previous_focus", "previous_focus_id", "restore_to", "previous"),
        )
    if keyboard_visible is None:
        keyboard_visible = _first(
            data, ("keyboard_visible", "visible", "is_keyboard_visible")
        )

    visible: bool | None
    if keyboard_visible is None:
        visible = None
    elif isinstance(keyboard_visible, str):
        visible = keyboard_visible.strip().lower() not in {"0", "false", "no", "hidden"}
    else:
        visible = bool(keyboard_visible)

    if visible is True:
        target = focused
        reset = False
        restored = False
    elif visible is False:
        target = previous_focus
        reset = target is None
        restored = previous_focus is not None
    else:
        target = previous_focus if previous_focus is not None else focused
        reset = target is None
        restored = previous_focus is not None

    return {
        "focused": target,
        "focus_target": target,
        "current_focus": focused,
        "previous_focus": previous_focus,
        "keyboard_visible": visible,
        "restored": restored,
        "reset": reset,
    }


# ---------------------------------------------------------------------------
# Configuration pipeline helpers
# ---------------------------------------------------------------------------


def _merge_config(config: dict[str, Any], data: Mapping[str, Any]) -> dict[str, Any]:
    for key, val in data.items():
        if key == "viewport" and isinstance(val, Mapping):
            merged = dict(config.get("viewport") or DEFAULT_VIEWPORT)
            merged.update(val)
            config["viewport"] = merged
        else:
            config[key] = copy.deepcopy(val)
    return config


def load_kbdinset(source: Any = None) -> dict[str, Any]:
    """Load a keyboard/inset snapshot into a normalised configuration dict."""

    config = copy.deepcopy(DEFAULT_CONFIG)
    if source is None:
        return config
    if isinstance(source, Mapping):
        return _merge_config(config, source)
    if isinstance(source, (bytes, bytearray)):
        source = source.decode("utf-8", "replace")
    if isinstance(source, str):
        try:
            parsed = json.loads(source)
        except (TypeError, ValueError):
            config["raw"] = source
        else:
            if isinstance(parsed, Mapping):
                _merge_config(config, parsed)
            else:
                config["raw"] = parsed
        return config
    if isinstance(source, Sequence):
        config["events"] = list(source)
        return config
    if isinstance(source, (int, float)) and not isinstance(source, bool):
        config["seed"] = source
        return config
    config["source"] = repr(source)
    return config


def build_kbdinset(source: Any = None) -> dict[str, Any]:
    """Build the full, deterministic avoidance model from loose input."""

    config = load_kbdinset(source)
    viewport = _rect(config.get("viewport"))

    raw_keyboard = _first(config, ("keyboard_height", "ime_height"), 0.0)
    keyboard = max(0.0, _num(raw_keyboard, 0.0))
    safe = max(0.0, _num(_first(config, ("safe_area_bottom", "safe_bottom")), 0.0))
    previous = _first(config, ("previous_keyboard_height", "old_keyboard_height"), 0.0)
    bar_height = max(
        0.0,
        _num(_first(config, ("bar_height", "bottom_bar_height")), DEFAULT_BAR_HEIGHT),
    )

    visible = kbd_visible_recalc(
        keyboard_height=keyboard,
        viewport=viewport,
        safe_area_bottom=safe,
        top_bar_height=_first(config, ("top_bar_height", "top_inset"), 0.0),
    )
    height = kbd_height_callback(
        keyboard,
        previous=previous,
        height=keyboard,
    )
    caret = kbd_caret_scroll(
        _first(config, ("caret", "caret_top", "caret_offset"), 0.0),
        viewport=viewport,
        inset_bottom=visible["inset_bottom"],
        scroll_top=_first(config, ("scroll_top", "scroll_offset"), 0.0),
        content_height=_first(config, ("content_height", "scroll_height"), None),
        margin=_first(config, ("caret_margin", "margin"), 0.0),
    )
    bar = kbd_bottom_bar(
        bar_height=bar_height,
        inset_bottom=visible["inset_bottom"],
        viewport=viewport,
        z_index=_first(config, ("z_index", "elevation"), None),
    )
    split = kbd_split_width(
        window_width=viewport["width"],
        keyboard_width=_first(config, ("keyboard_width", "ime_width"), None),
        split_ratio=_first(config, ("split_ratio", "ratio"), DEFAULT_SPLIT_RATIO),
        keyboard_height=keyboard,
    )
    focus = kbd_focus_restore(
        focused=_first(config, ("focused", "focus", "focus_id"), None),
        previous_focus=_first(
            config, ("previous_focus", "restore_to", "previous_focus_id"), None
        ),
        keyboard_visible=_first(
            config, ("keyboard_visible", "visible"), None
        ),
    )

    return {
        "kind": "kbdinset",
        "config": config,
        "viewport": viewport,
        "keyboard_height": visible["keyboard_height"],
        "visible": visible,
        "height": height,
        "caret": caret,
        "bar": bar,
        "split": split,
        "focus": focus,
    }


def render_kbdinset(source: Any = None) -> str:
    """Render the model as a compact, deterministic text summary."""

    model = build_kbdinset(source)
    view = model["visible"]
    bar = model["bar"]
    caret = model["caret"]
    split = model["split"]
    focus = model["focus"]
    lines = [
        "kbdinset",
        "viewport={:.1f}x{:.1f}".format(
            view["viewport"]["width"], view["viewport"]["height"]
        ),
        "keyboard_height={:.1f}".format(view["keyboard_height"]),
        "inset_bottom={:.1f}".format(view["inset_bottom"]),
        "visible_height={:.1f}".format(view["visible_height"]),
        "bar_top_inset={:.1f}".format(bar["bar_top_inset"]),
        "caret_target={:.1f}".format(caret["target_offset"]),
        "split_keyboard_width={:.1f}".format(split["keyboard_width"]),
        "focus_target={!r}".format(focus["focus_target"]),
    ]
    return "\n".join(lines)


def validate_kbdinset(source: Any = None) -> dict[str, Any]:
    """Check the built model for the six avoidance invariants."""

    model = build_kbdinset(source)
    view = model["visible"]
    bar = model["bar"]
    caret = model["caret"]
    split = model["split"]
    config = model["config"]

    issues: list[str] = []
    raw_keyboard = _num(
        _first(config, ("keyboard_height", "ime_height"), 0.0), 0.0
    )
    if raw_keyboard < 0:
        issues.append("keyboard_height_negative")
    if view["visible_height"] < 0:
        issues.append("visible_height_negative")
    if view["inset_bottom"] + _EPS < view["keyboard_height"]:
        issues.append("inset_smaller_than_keyboard")
    if bar["content_inset_bottom"] + _EPS < bar["keyboard_inset"]:
        issues.append("bottom_bar_not_reserved")
    if bar["covers_input"]:
        issues.append("bottom_bar_covers_input")
    if split["left_blank"] < 0 or split["right_blank"] < 0:
        issues.append("split_blank_negative")
    if split["keyboard_width"] > split["window_width"] + _EPS:
        issues.append("split_keyboard_wider_than_window")
    if caret["target_offset"] < 0:
        issues.append("caret_offset_negative")

    return {
        "ok": not issues,
        "valid": not issues,
        "issues": issues,
        "model": model,
    }


def metrics_kbdinset(source: Any = None) -> dict[str, Any]:
    """Return the numeric metrics that matter for keyboard avoidance."""

    model = build_kbdinset(source)
    view = model["visible"]
    bar = model["bar"]
    caret = model["caret"]
    split = model["split"]
    return {
        "window_width": view["window_width"],
        "window_height": view["window_height"],
        "keyboard_height": view["keyboard_height"],
        "inset_bottom": view["inset_bottom"],
        "covered_bottom": view["covered_bottom"],
        "visible_height": view["visible_height"],
        "bar_reserved_bottom": bar["content_inset_bottom"],
        "caret_target": caret["target_offset"],
        "caret_delta": caret["delta"],
        "split_keyboard_width": split["keyboard_width"],
        "split_left_blank": split["left_blank"],
        "split_right_blank": split["right_blank"],
        "focus_target": model["focus"]["focus_target"],
    }


def audit_kbdinset(source: Any = None) -> dict[str, Any]:
    """Audit each of the six fixed behaviours and report per-check results."""

    model = build_kbdinset(source)
    view = model["visible"]
    height = model["height"]
    caret = model["caret"]
    bar = model["bar"]
    split = model["split"]
    focus = model["focus"]

    checks = [
        {
            "id": "visible_area_recalc",
            "passed": view["visible_height"] >= 0
            and abs(view["inset_bottom"] - view["covered_bottom"]) <= _EPS,
        },
        {
            "id": "height_from_callback",
            "passed": height["source"] == "callback"
            and height["height"] >= 0,
        },
        {"id": "caret_aligned", "passed": bool(caret["aligned"])},
        {
            "id": "bottom_bar_layered",
            "passed": (not bar["covers_input"])
            and bar["content_inset_bottom"] + _EPS >= bar["keyboard_inset"],
        },
        {
            "id": "split_width_from_window",
            "passed": split["left_blank"] >= 0
            and split["right_blank"] >= 0
            and split["keyboard_width"] <= split["window_width"] + _EPS,
        },
        {
            "id": "focus_restored",
            "passed": (focus["keyboard_visible"] is not False)
            or focus["focus_target"] == focus["previous_focus"],
        },
    ]
    failed = [check["id"] for check in checks if not check["passed"]]
    return {
        "ok": not failed,
        "passed": not failed,
        "failed": failed,
        "checks": checks,
        "model": model,
    }


def fallback_kbdinset(source: Any = None) -> dict[str, Any]:
    """Return a safe model for malformed/partial snapshots.

    Values are clamped into the window; an unknown keyboard height degrades to
    zero coverage, and the bar is never allowed to consume more than the
    visible area.
    """

    original = build_kbdinset(source)
    config = load_kbdinset(source)
    viewport = _rect(config.get("viewport"))
    window_height = viewport["height"]
    keyboard = min(original["keyboard_height"], window_height)
    bar = min(original["bar"]["bar_height"], max(0.0, window_height - keyboard))

    safe_config = copy.deepcopy(DEFAULT_CONFIG)
    safe_config.update(
        {
            "viewport": viewport,
            "keyboard_height": keyboard,
            "safe_area_bottom": 0.0,
            "bar_height": bar,
            "split_ratio": _num(
                _first(config, ("split_ratio", "ratio"), DEFAULT_SPLIT_RATIO),
                DEFAULT_SPLIT_RATIO,
            ),
            "keyboard_width": _first(config, ("keyboard_width", "ime_width"), None),
        }
    )
    fallback = build_kbdinset(safe_config)
    return {
        "fallback": True,
        "clamped_keyboard_height": keyboard,
        "clamped_bar_height": bar,
        "config": safe_config,
        "model": fallback,
        "original": original,
    }


def determinism_kbdinset(source: Any = None) -> dict[str, Any]:
    """Build the same input twice and confirm the signature is stable."""

    first = build_kbdinset(source)
    second = build_kbdinset(source)
    signature = repr(first)
    repeated = repr(second)
    return {
        "deterministic": signature == repeated,
        "signature": signature,
        "model": first,
    }


def replay_kbdinset(source: Any = None) -> dict[str, Any]:
    """Replay keyboard events and capture one avoidance snapshot per event."""

    events: list[Any]
    if isinstance(source, Mapping) and isinstance(
        source.get("events"), Sequence
    ) and not isinstance(source.get("events"), (str, bytes, bytearray)):
        events = list(source["events"])
        base_source: Any = {
            key: val for key, val in source.items() if key != "events"
        }
    elif (
        isinstance(source, Sequence)
        and not isinstance(source, (str, bytes, bytearray))
    ):
        events = list(source)
        base_source = None
    elif source is None:
        events = []
        base_source = None
    else:
        events = [source]
        base_source = None

    current = load_kbdinset(base_source)
    frames: list[dict[str, Any]] = []
    for index, event in enumerate(events):
        if isinstance(event, Mapping):
            _merge_config(current, event)
        else:
            previous = _num(current.get("keyboard_height"), 0.0)
            _merge_config(
                current,
                {
                    "previous_keyboard_height": previous,
                    "keyboard_height": _num(event, previous),
                },
            )
        model = build_kbdinset(current)
        frames.append(
            {
                "index": index,
                "event": copy.deepcopy(event),
                "keyboard_height": model["keyboard_height"],
                "inset_bottom": model["visible"]["inset_bottom"],
                "visible_height": model["visible"]["visible_height"],
                "caret_target": model["caret"]["target_offset"],
                "bar_top_inset": model["bar"]["bar_top_inset"],
            }
        )

    final = frames[-1] if frames else {
        "index": -1,
        "event": None,
        "keyboard_height": build_kbdinset(current)["keyboard_height"],
        "inset_bottom": build_kbdinset(current)["visible"]["inset_bottom"],
        "visible_height": build_kbdinset(current)["visible"]["visible_height"],
        "caret_target": build_kbdinset(current)["caret"]["target_offset"],
        "bar_top_inset": build_kbdinset(current)["bar"]["bar_top_inset"],
    }
    return {
        "frames": frames,
        "count": len(frames),
        "final": final,
        "deterministic": True,
    }


__all__ = [
    "kbd_visible_recalc",
    "kbd_height_callback",
    "kbd_caret_scroll",
    "kbd_bottom_bar",
    "kbd_split_width",
    "kbd_focus_restore",
    "load_kbdinset",
    "build_kbdinset",
    "render_kbdinset",
    "validate_kbdinset",
    "metrics_kbdinset",
    "audit_kbdinset",
    "fallback_kbdinset",
    "determinism_kbdinset",
    "replay_kbdinset",
]
