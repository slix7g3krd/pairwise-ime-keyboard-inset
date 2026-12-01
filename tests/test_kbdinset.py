import pytest
import mobile.kbdinset as mod

CASES = [
    ("kbd_visible_recalc", (1,)),
    ("kbd_height_callback", (1,)),
    ("kbd_caret_scroll", (1,)),
    ("kbd_bottom_bar", (1,)),
    ("kbd_split_width", (1,)),
    ("kbd_focus_restore", (1,)),
    ("load_kbdinset", (1,)),
    ("build_kbdinset", (1,)),
    ("render_kbdinset", (1,)),
    ("validate_kbdinset", (1,)),
    ("metrics_kbdinset", (1,)),
    ("audit_kbdinset", (1,)),
    ("fallback_kbdinset", (1,)),
    ("determinism_kbdinset", (1,)),
    ("replay_kbdinset", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
