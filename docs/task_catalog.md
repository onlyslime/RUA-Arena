# Task Suite, Embodiments & Scenes Catalog

**RUA-Arena** comprises **30 contact-rich manipulation task families** totaling **539 oracle-verified OpenUSD instances** across **6 capability domains**, **4 robot embodiments**, and **8 furnished indoor scenes**.

<p align="center">
  <img src="../website/assets/figures/fig4_suite_scenes.png" alt="RUA-Arena Capability Domains, Task Suite, and Indoor Scenes" width="100%"/>
</p>

---

## 1. Suite Statistics Overview

- **Total Task Families**: **30** (15 Single-Arm `S01–S15` + 15 Bimanual `D01–D15`)
- **Total Oracle-Verified Instances**: **539**
  - **210 Canonical Public Leaderboard Instances** (`paired_id_slot == 0`: 30 `Dev` + 180 `OOD`)
  - **51 Additional Dev Practice Instances** (for Stage 1 multi-seed mastery)
  - **278 Hidden Held-Out OOD Instances** (including all 28 tier-I2 and 23 tier-I3 instruction instances)
- **Split Totals**: `Dev` (81), `G-Scene` (74), `G-Obj` (74), `G-Task` (74), `G-Instr` (81), `G-Emb` (81), `G-All` (74).

<p align="center">
  <img src="../website/assets/figures/fig5_stats_rooms.png" alt="RUA-Arena Instance Distribution and Indoor Scenes" width="100%"/>
</p>

---

## 2. Four Robot Embodiments (Cross-Embodiment Transfer)

All four robots expose the exact same 6-DoF end-effector JSON-RPC interface (`rua_arena/sim/robot_arm.py`), with embodiment-specific IK and gripper geometry resolved internally so frozen Stage 1 artifacts transfer zero-shot without code changes.

| Suite | Role | Platform | Kinematics & Gripper | Verified Instances |
|---|---|---|---|---:|
| Single-Arm | Source (`Dev`, `Scene`, `Obj`, `Task`, `Instr`) | **Franka Panda** | 7-DoF arm, parallel-jaw gripper | 191 |
| Single-Arm | Target (`G-Emb`, `G-All`) | **UR5e** | 6-DoF arm | 77 |
| Bimanual | Source (`Dev`, `Scene`, `Obj`, `Task`, `Instr`) | **Dual ARX X5** | 2 x 6-DoF compliant arms | 193 |
| Bimanual | Target (`G-Emb`, `G-All`) | **Dual I2RT YAM** | 2 x 6-DoF industrial arms | 78 |

---

## 3. Six Manipulation Capability Domains

| Capability Domain | Families | Total Instances | Core Challenge |
|---|---:|---:|---|
| **Articulated Mechanisms** | 6 (`S01, S02, S10, S15, D03, D04`) | 126 | Hinges, latches, sliding doors, folding walls, and kinematic trajectory constraints |
| **Semantic Sorting** | 5 (`S03, S06, S13, S14, D14`) | 105 | Multi-category classification, drawer/lid coordination, and rule-conditioned placement |
| **Compliant Interaction** | 5 (`D01, D02, D06, D10, D11`) | 97 | Force-regulated stabilization, self-closing springs, sleeve sliding, and stack extraction |
| **Spatial & Photo Alignment** | 5 (`S04, S05, S07, S11, S12`) | 83 | Sub-centimeter alignment, narrow bay insertion, concentric stacking, and goal-photo matching |
| **Bimanual Transport** | 5 (`D05, D07, D08, D12, D15`) | 80 | Synchronized dual-arm lifting, mid-air handovers, pouring, and level barrier traversal |
| **Detour & Occlusion** | 4 (`S08, S09, D09, D13`) | 48 | Obstacle-avoidance pushing, unstacking occluded targets, crossing swaps, and dustpan sweeping |

---

## 4. Complete 30-Family Catalog

### Single-Arm Suite (15 Families, 268 Verified Instances)

| ID | Task Key | Domain | Instances | Task Objective & Rule Shift (`G-Task`) |
|---|---|---|---:|---|
| **S01** | `H01_lamp_on_book` | Articulated | 21 | Aim the articulated desk lamp at the open book. *Rule shift*: orient a table fan. |
| **S02** | `H03_unfold_basket` | Articulated | 21 | Unfold the collapsible basket walls and clear the interior. |
| **S03** | `H04_child_safety` | Sorting | 21 | Place hazardous items in the carton and close its flaps. |
| **S04** | `H05_laptop_space` | Spatial Align | 21 | Reposition and rotate the laptop to face the user and clear the workspace. |
| **S05** | `H06_restore_photo` | Spatial Align | 21 | Restore object poses to match a front reference goal photo. |
| **S06** | `H07_pencils_by_card` | Sorting | 21 | Align pencils in the order of the color card. *Rule shift*: build an ordered block tower. |
| **S07** | `H11_shelf_book_insert` | Spatial Align | 10 | Insert the book upright into a narrow shelf bay. |
| **S08** | `H15_detour_board_push` | Detour/Occl. | 7 | Push the board around an obstacle. *Rule shift*: navigate a fragile U-shaped barrier. |
| **S09** | `H17_unstack_uncover` | Detour/Occl. | 10 | Unstack objects to uncover the target. *Rule shift*: reverse-stack cover over target. |
| **S10** | `H21_breadbox_store` | Articulated | 21 | Store an item in the hinged breadbox. *Rule shift*: retrieve around an obstacle. |
| **S11** | `H22_cutlery_align` | Spatial Align | 21 | Align the utensils neatly around the plate and placemat. |
| **S12** | `H23_graduated_dish_stack` | Spatial Align | 10 | Stack dishes concentrically in size order and transfer the plate. |
| **S13** | `H26_trash_bin_dispose` | Sorting | 21 | Sort and discard waste items through the swing lid of the bin. |
| **S14** | `H27_multi_drawer_sort` | Sorting | 21 | Open target drawers, sort items by category, and close drawers flush. |
| **S15** | `H28_toolbox_unlatch_open` | Articulated | 21 | Release dual clasps in sequence and open the toolbox lid. |

### Bimanual Suite (15 Families, 271 Verified Instances)

| ID | Task Key | Domain | Instances | Task Objective & Rule Shift (`G-Task`) |
|---|---|---|---:|---|
| **D01** | `D2_notebook_from_stack` | Compliant | 21 | Hold the upper stack steady while extracting the bottom notebook. |
| **D02** | `D3_spring_drawer` | Compliant | 21 | Hold the self-closing spring drawer open while retrieving. *Rule shift*: hinged toolbox. |
| **D03** | `D23_double_door_cabinet` | Articulated | 21 | Store an item in the twin-door cabinet and close doors. *Rule shift*: retrieve interior item. |
| **D04** | `D24_sliding_door_cabinet` | Articulated | 21 | Open the sliding doors and retrieve the interior item. |
| **D05** | `D25_bimanual_tray_carry` | Transport | 21 | Carry the tray level over a barrier. *Rule shift*: carry a stockpot and lift its lid. |
| **D06** | `D26_bimanual_sleeve_slide` | Compliant | 13 | Stabilize the outer sleeve and slide the inner object out along its axis. |
| **D07** | `D27_bimanual_carton_unpack` | Transport | 7 | Hold the carton flaps open while removing the interior item. |
| **D08** | `D28_bimanual_handover` | Transport | 21 | Hand the object mid-air from the left gripper to the right gripper into the bowl. |
| **D09** | `D29_bimanual_swap_coasters` | Detour/Occl. | 21 | Swap the objects on the two coasters with crossing reaches. |
| **D10** | `D30_laptop_stabilize_open` | Compliant | 21 | Stabilize the laptop base with one arm while raising the screen. |
| **D11** | `D31_drawer_kit_bimanual` | Compliant | 21 | Stabilize the drawer organizer and pack the required items. |
| **D12** | `D32_bimanual_pitcher_pour` | Transport | 10 | Stabilize the target cup while pouring from the pitcher. |
| **D13** | `D33_bimanual_sweep_dustpan` | Detour/Occl. | 10 | Hold the dustpan flush and sweep the debris into it. |
| **D14** | `D34_bimanual_dual_sort` | Sorting | 21 | Sort objects concurrently into the left and right semantic bins. |
| **D15** | `D35_bimanual_bar_reorient` | Transport | 21 | Grasp both ends of the long bar/board and reorient it onto the target pad. |

> **Programmatic Inspection**: Run `rua-arena list-tasks` or inspect [`manifests/public_v5.json`](../manifests/public_v5.json) directly to query exact seeds, room IDs, and instruction tiers for every instance.
