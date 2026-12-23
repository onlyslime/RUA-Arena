"""Shared v5.0 Symmetric Dev RSI Budget Policy for RoboRSI-Gen.

Policy (strictly symmetric across ALL open-source Embodied RSI frameworks):
  - Single clean Dev scene (`dev_wood`); `dev_living` is held out in G-Scene.
  - Strictly symmetric Dev rollout cap (`effective_dev_rollouts = int(requested_rollouts)`) across all 30 tasks.
  - 2-Seed Dev Mastery Early-Stop Gate: once 2 distinct Dev seeds pass on `dev_wood`, Dev RSI freezes immediately.
"""
from __future__ import annotations

HARD_DEV_ROLLOUTS_TASKS: frozenset[str] = frozenset({
    "H03_unfold_basket",
    "H04_child_safety",
    "H05_laptop_space",
    "H06_restore_photo",
    "H07_pencils_by_card",
    "H11_shelf_book_insert",
    "H15_detour_board_push",
    "H17_unstack_uncover",
    "H21_breadbox_store",
    "H22_cutlery_align",
    "H23_graduated_dish_stack",
    "H26_trash_bin_dispose",
    "H27_multi_drawer_sort",
    "H28_toolbox_unlatch_open",
    "D2_notebook_from_stack",
    "D3_spring_drawer",
    "D23_double_door_cabinet",
    "D24_sliding_door_cabinet",
    "D25_bimanual_tray_carry",
    "D26_bimanual_sleeve_slide",
    "D27_bimanual_carton_unpack",
    "D28_bimanual_handover",
    "D29_bimanual_swap_coasters",
    "D30_laptop_stabilize_open",
    "D31_drawer_kit_bimanual",
    "D32_bimanual_pitcher_pour",
    "D33_bimanual_sweep_dustpan",
    "D34_bimanual_dual_sort",
    "D35_bimanual_bar_reorient",
})


def effective_dev_rollouts(task: str, requested_rollouts: int) -> int:
    """Strictly symmetric Dev rollout cap across ALL tasks and ALL frameworks."""
    return int(requested_rollouts)


def effective_playground_timeout(task: str, requested_timeout_s: int) -> int:
    """Uniform per-session timeout across ALL tasks."""
    return max(int(requested_timeout_s), 720)
