/* RUA-Arena Wiki Documentation Data (14 core guide pages + 30 simulation task pages) */

(function () {
  "use strict";

  const TASKS = [
    // Articulated Mechanisms (6)
    {
      code: "S01",
      key: "H01_lamp_on_book",
      name: "Lamp on Book",
      arm: "Single-Arm",
      robots: "Franka Panda -> UR5e",
      domain: "Articulated Mechanisms",
      instances: 21,
      dev: "Aim the articulated desk lamp arm so its light head points directly at the open book.",
      gtask: "Orient an articulated table fan toward the target region instead of aiming the desk lamp.",
      checks: "Lamp/fan head alignment angle within tolerance; base fixture drift <= 0.085 m and yaw spin within limit; gripper clear of movable joints at termination."
    },
    {
      code: "S02",
      key: "H03_unfold_basket",
      name: "Unfold Basket",
      arm: "Single-Arm",
      robots: "Franka Panda -> UR5e",
      domain: "Articulated Mechanisms",
      instances: 21,
      dev: "Unfold all collapsible walls of the storage basket upright and clear its interior for storage.",
      gtask: "Unfold the collapsible container under an altered wall-clearing sequence and distractor layout.",
      checks: "All hinged side walls raised past vertical threshold; interior clear of blockers; basket base drift <= 0.14 m and yaw spin <= 30 deg."
    },
    {
      code: "S10",
      key: "H21_breadbox_store",
      name: "Breadbox Storage",
      arm: "Single-Arm",
      robots: "Franka Panda -> UR5e",
      domain: "Articulated Mechanisms",
      instances: 21,
      dev: "Lift the hinged breadbox lid, place the apple inside the compartment, and close the lid shut.",
      gtask: "Retrieve the target item from inside the hinged breadbox while avoiding a tabletop obstacle, then close the lid.",
      checks: "Target object inside compartment (or placed on retrieval mat for G-Task); lid closed flush; gripper outside breadbox carcass."
    },
    {
      code: "S15",
      key: "H28_toolbox_unlatch_open",
      name: "Toolbox Unlatch",
      arm: "Single-Arm",
      robots: "Franka Panda -> UR5e",
      domain: "Articulated Mechanisms",
      instances: 21,
      dev: "Release both front clasps of the toolbox in sequence and swing the hinged lid fully open.",
      gtask: "Unlatch the clasps under reversed sequence constraints and open the toolbox lid cleanly.",
      checks: "Both clasps genuinely unlatched prior to lid opening (no forced clipping); lid angle past open threshold; toolbox base drift <= 0.16 m and yaw <= 24 deg."
    },
    {
      code: "D03",
      key: "D23_double_door_cabinet",
      name: "Double-Door Cabinet",
      arm: "Bimanual",
      robots: "Dual ARX X5 -> Dual I2RT YAM",
      domain: "Articulated Mechanisms",
      instances: 21,
      dev: "Open both hinged doors of the tabletop cabinet with both arms, store the apple inside, and close both doors shut.",
      gtask: "Swing open both cabinet doors, retrieve the interior medicine box onto the green mat, and close both doors shut.",
      checks: "Target object at goal location; both left and right doors closed shut; neither gripper trapped inside cabinet carcass or wedged on door leaf."
    },
    {
      code: "D04",
      key: "D24_sliding_door_cabinet",
      name: "Sliding-Door Cabinet",
      arm: "Bimanual",
      robots: "Dual ARX X5 -> Dual I2RT YAM",
      domain: "Articulated Mechanisms",
      instances: 21,
      dev: "Slide the cabinet door open along its rail and retrieve the interior target object onto the mat.",
      gtask: "Slide the opposing rail door to store or exchange the target item cleanly inside the cabinet.",
      checks: "Target item placed stably on goal surface; sliding door intact on rail; cabinet carcass upright with bounded drift; grippers clear."
    },

    // Semantic Sorting (5)
    {
      code: "S03",
      key: "H04_child_safety",
      name: "Child Safety Sorting",
      arm: "Single-Arm",
      robots: "Franka Panda -> UR5e",
      domain: "Semantic Sorting",
      instances: 21,
      dev: "Identify hazardous household items, place them inside the safety carton, and close the carton flaps in sequence.",
      gtask: "Sort an alternate hazardous/safe object mix into the safety container under revised flap-closing criteria.",
      checks: "All hazardous items inside carton and safe items left outside; flaps closed over interior; no object knocked off table."
    },
    {
      code: "S06",
      key: "H07_pencils_by_card",
      name: "Pencils by Card",
      arm: "Single-Arm",
      robots: "Franka Panda -> UR5e",
      domain: "Semantic Sorting",
      instances: 21,
      dev: "Read the color order on the reference card and align the colored pencils in the exact matching sequence.",
      gtask: "Build a vertically ordered colored block tower matching the reference card sequence instead of aligning pencils.",
      checks: "Exact spatial ordering matches reference card; inter-object spacing and alignment error within tolerance; reference card undisturbed."
    },
    {
      code: "S13",
      key: "H26_trash_bin_dispose",
      name: "Trash Bin Disposal",
      arm: "Single-Arm",
      robots: "Franka Panda -> UR5e",
      domain: "Semantic Sorting",
      instances: 21,
      dev: "Sort waste items from keep items and drop the waste through the swing lid of the desktop trash bin.",
      gtask: "Sort a different category of discard items into the swing-lid bin while keeping non-waste objects untouched.",
      checks: "Target waste settled inside bin interior; keep items remain upright on table; swing lid free of gripper entanglement."
    },
    {
      code: "S14",
      key: "H27_multi_drawer_sort",
      name: "Multi-Drawer Sorting",
      arm: "Single-Arm",
      robots: "Franka Panda -> UR5e",
      domain: "Semantic Sorting",
      instances: 21,
      dev: "Open the target drawers of the desktop organizer, sort items by category into their designated drawers, and close drawers flush.",
      gtask: "Swap target drawer category assignments, sort items accordingly, and close all drawers flush.",
      checks: "Every item rests in its assigned drawer; drawers closed flush; organizer carcass stationary and grippers clear of drawer fronts."
    },
    {
      code: "D14",
      key: "D34_bimanual_dual_sort",
      name: "Dual-Bin Sorting",
      arm: "Bimanual",
      robots: "Dual ARX X5 -> Dual I2RT YAM",
      domain: "Semantic Sorting",
      instances: 21,
      dev: "Coordinate both arms to sort mixed tabletop items into the left and right semantic bins by category.",
      gtask: "Reverse bin category mapping or sort a new object pairing into left and right bins.",
      checks: "Each item stably contained in its designated bin; bins upright without excessive displacement; zero off-table drops."
    },

    // Compliant Interaction (5)
    {
      code: "D01",
      key: "D2_notebook_from_stack",
      name: "Notebook from Stack",
      arm: "Bimanual",
      robots: "Dual ARX X5 -> Dual I2RT YAM",
      domain: "Compliant Interaction",
      instances: 21,
      dev: "Hold the upper notebook stack steady with one arm while sliding the bottom notebook out with the other arm.",
      gtask: "Extract a designated layer from a heavier or reordered stack while maintaining upper stack stability.",
      checks: "Target notebook fully extracted onto target zone; upper stack never topples mid-episode (checked continuously by ProcessMonitor)."
    },
    {
      code: "D02",
      key: "D3_spring_drawer",
      name: "Spring Drawer Hold",
      arm: "Bimanual",
      robots: "Dual ARX X5 -> Dual I2RT YAM",
      domain: "Compliant Interaction",
      instances: 21,
      dev: "Hold the self-closing spring-loaded drawer open with one arm while placing or retrieving the target item with the other arm.",
      gtask: "Hold a spring-loaded hinged box/toolbox open while retrieving the target item instead of a sliding spring drawer.",
      checks: "Target item placed at goal; drawer/box closes smoothly after release; carcass drift <= 0.075 m (box <= 0.085 m) and yaw <= 18 deg; grippers clear."
    },
    {
      code: "D06",
      key: "D26_bimanual_sleeve_slide",
      name: "Sleeve Slide Extract",
      arm: "Bimanual",
      robots: "Dual ARX X5 -> Dual I2RT YAM",
      domain: "Compliant Interaction",
      instances: 13,
      dev: "Stabilize the outer slipcase sleeve with one gripper while sliding the inner box out cleanly along its axial track.",
      gtask: "Extract the inner content from an altered sleeve geometry or reversed insertion direction.",
      checks: "Inner box completely separated from outer sleeve; both parts upright on table; grippers clear of sleeve opening at termination."
    },
    {
      code: "D10",
      key: "D30_laptop_stabilize_open",
      name: "Laptop Stabilize Open",
      arm: "Bimanual",
      robots: "Dual ARX X5 -> Dual I2RT YAM",
      domain: "Compliant Interaction",
      instances: 21,
      dev: "Pin the laptop base steady against the table with one arm while lifting the hinged display screen open with the other.",
      gtask: "Open the laptop to a specified viewing angle under altered orientation while preventing base slip.",
      checks: "Screen hinge angle within open target range; laptop base yaw spin <= 18 deg and XY drift bounded; grippers clear of screen."
    },
    {
      code: "D11",
      key: "D31_drawer_kit_bimanual",
      name: "Drawer Kit Packing",
      arm: "Bimanual",
      robots: "Dual ARX X5 -> Dual I2RT YAM",
      domain: "Compliant Interaction",
      instances: 21,
      dev: "Stabilize the tabletop organizer drawer with one arm while packing the required kit items inside with the other, then close it.",
      gtask: "Pack an alternate kit combination into the target compartment while stabilizing the drawer housing.",
      checks: "All required kit pieces seated inside drawer; drawer closed; housing stationary; grippers completely outside carcass."
    },

    // Spatial Alignment (5)
    {
      code: "S04",
      key: "H05_laptop_space",
      name: "Laptop Workspace",
      arm: "Single-Arm",
      robots: "Franka Panda -> UR5e",
      domain: "Spatial Alignment",
      instances: 21,
      dev: "Reposition and rotate the laptop to clear the front workspace while keeping the screen facing the user.",
      gtask: "Clear an alternate workspace zone and orient the laptop toward a shifted user axis.",
      checks: "Workspace footprint clear; laptop upright inside target region with heading angle error within tolerance."
    },
    {
      code: "S05",
      key: "H06_restore_photo",
      name: "Restore Goal Photo",
      arm: "Single-Arm",
      robots: "Franka Panda -> UR5e",
      domain: "Spatial Alignment",
      instances: 21,
      dev: "Inspect the front reference goal photo and restore tabletop objects to match their photographed positions and orientations.",
      gtask: "Match a distinct multi-object goal photo arrangement with swapped relative positions and headings.",
      checks: "Per-object XY position and yaw orientation errors within tolerance against ground-truth goal photo poses."
    },
    {
      code: "S07",
      key: "H11_shelf_book_insert",
      name: "Shelf Book Insert",
      arm: "Single-Arm",
      robots: "Franka Panda -> UR5e",
      domain: "Spatial Alignment",
      instances: 10,
      dev: "Pick the book and slide it upright into the narrow vertical slot of the tabletop bookshelf.",
      gtask: "Insert the book into a different shelf bay or tight clearance gap without toppling adjacent volumes.",
      checks: "Book fully seated upright inside target shelf slot; shelf and neighbor books undisturbed; item never falls below table plane."
    },
    {
      code: "S11",
      key: "H22_cutlery_align",
      name: "Cutlery Alignment",
      arm: "Single-Arm",
      robots: "Franka Panda -> UR5e",
      domain: "Spatial Alignment",
      instances: 21,
      dev: "Place the utensils neatly on either side of the dinner plate and align them parallel to the placemat edges.",
      gtask: "Arrange utensils according to a shifted place-setting side or orientation rule relative to the plate.",
      checks: "Utensil centroids in left/right placement zones; angular alignment error within tolerance; plate and placemat unshifted."
    },
    {
      code: "S12",
      key: "H23_graduated_dish_stack",
      name: "Graduated Dish Stack",
      arm: "Single-Arm",
      robots: "Franka Panda -> UR5e",
      domain: "Spatial Alignment",
      instances: 10,
      dev: "Stack the graduated dishes concentrically from largest at bottom to smallest at top and transfer onto the target pad.",
      gtask: "Build the concentric graduated stack at an alternate target location with revised initial scatter.",
      checks: "Monotonic vertical Z order matches size order; concentric radial offset within threshold; all dishes upright."
    },

    // Bimanual Transport (5)
    {
      code: "D05",
      key: "D25_bimanual_tray_carry",
      name: "Bimanual Tray Carry",
      arm: "Bimanual",
      robots: "Dual ARX X5 -> Dual I2RT YAM",
      domain: "Bimanual Transport",
      instances: 21,
      dev: "Grasp both handles of the loaded serving tray, lift it level over the central divider barrier, and set it down without spilling.",
      gtask: "Carry a covered stockpot over the barrier and lift its lid cleanly onto the side mat.",
      checks: "Tray/pot reaches goal zone upright; carried payload stays on tray (or lid removed in G-Task); barrier not knocked over."
    },
    {
      code: "D07",
      key: "D27_bimanual_carton_unpack",
      name: "Carton Unpack",
      arm: "Bimanual",
      robots: "Dual ARX X5 -> Dual I2RT YAM",
      domain: "Bimanual Transport",
      instances: 7,
      dev: "Hold the hinged carton flaps open with one arm while reaching inside with the other arm to unpack the item onto the mat.",
      gtask: "Unpack a different interior target item while keeping carton flaps clear under tighter clearance.",
      checks: "Target item resting upright on destination mat; carton upright on table; grippers clear of carton flaps."
    },
    {
      code: "D08",
      key: "D28_bimanual_handover",
      name: "Bimanual Handover",
      arm: "Bimanual",
      robots: "Dual ARX X5 -> Dual I2RT YAM",
      domain: "Bimanual Transport",
      instances: 21,
      dev: "Grasp the target object with the left gripper, hand it over mid-air to the right gripper, and place it into the bowl.",
      gtask: "Reverse handover direction (right to left) or deliver an elongated item into a shifted target vessel.",
      checks: "Object stably inside target bowl; mid-air handover completed without dropping off table."
    },
    {
      code: "D12",
      key: "D32_bimanual_pitcher_pour",
      name: "Pitcher Pour",
      arm: "Bimanual",
      robots: "Dual ARX X5 -> Dual I2RT YAM",
      domain: "Bimanual Transport",
      instances: 10,
      dev: "Stabilize the target cup with one arm while lifting and tilting the pitcher with the other arm to pour contents into the cup.",
      gtask: "Pour into a repositioned or narrower vessel while holding the vessel steady against spill.",
      checks: "Poured beads/contents collected inside target cup; cup upright; pitcher returned upright without gripper entrapment."
    },
    {
      code: "D15",
      key: "D35_bimanual_bar_reorient",
      name: "Long-Bar Reorient",
      arm: "Bimanual",
      robots: "Dual ARX X5 -> Dual I2RT YAM",
      domain: "Bimanual Transport",
      instances: 21,
      dev: "Grasp both ends of the elongated bar/board simultaneously and rotate it smoothly onto the target alignment pad.",
      gtask: "Reorient the bar through a larger heading angle onto a shifted destination pad.",
      checks: "Bar resting flat on target pad with position and yaw error within tolerance; no drop or excessive impact."
    },

    // Detour & Occlusion (4)
    {
      code: "S08",
      key: "H15_detour_board_push",
      name: "Detour Board Push",
      arm: "Single-Arm",
      robots: "Franka Panda -> UR5e",
      domain: "Detour & Occlusion",
      instances: 7,
      dev: "Push the puck/board smoothly along the table around the fixed obstacle into the goal zone.",
      gtask: "Navigate the pushed object around a fragile U-shaped barrier without knocking any barrier wall over.",
      checks: "Target object inside goal zone; obstacle/barrier upright throughout the full trajectory."
    },
    {
      code: "S09",
      key: "H17_unstack_uncover",
      name: "Unstack & Uncover",
      arm: "Single-Arm",
      robots: "Franka Panda -> UR5e",
      domain: "Detour & Occlusion",
      instances: 10,
      dev: "Remove the covering cup and lid to uncover the occluded apple, then move the apple onto the marked mat.",
      gtask: "Reverse-stack the cover over the designated target object on the mat.",
      checks: "Apple uncovered and centered on marked mat (or properly covered in G-Task); removed pieces upright on table."
    },
    {
      code: "D09",
      key: "D29_bimanual_swap_coasters",
      name: "Coaster Swap",
      arm: "Bimanual",
      robots: "Dual ARX X5 -> Dual I2RT YAM",
      domain: "Detour & Occlusion",
      instances: 21,
      dev: "Swap the mug and pitcher between the left and right coasters using coordinated crossing trajectories without colliding.",
      gtask: "Exchange an alternate vessel pair across shifted coasters while maintaining clearance.",
      checks: "Each vessel stably centered on the opposite coaster; both vessels upright throughout transfer; coasters unshifted."
    },
    {
      code: "D13",
      key: "D33_bimanual_sweep_dustpan",
      name: "Sweep into Dustpan",
      arm: "Bimanual",
      robots: "Dual ARX X5 -> Dual I2RT YAM",
      domain: "Detour & Occlusion",
      instances: 10,
      dev: "Hold the dustpan lip flush against the table with one arm while sweeping debris cubes into the dustpan with the brush.",
      gtask: "Sweep dispersed debris from an altered cluster into the dustpan without hand-picking the debris.",
      checks: "Debris pieces collected inside dustpan tray; ProcessMonitor verifies debris is swept rather than hand-lifted (min_z <= 0.038 m sustained / 0.055 m peak)."
    }
  ];

  const DOMAIN_ORDER = [
    "Articulated Mechanisms",
    "Semantic Sorting",
    "Compliant Interaction",
    "Spatial Alignment",
    "Bimanual Transport",
    "Detour & Occlusion"
  ];

  function renderTaskPage(t) {
    return `
<h1>${t.code}: ${t.name}</h1>
<p class="lead"><code>${t.key}</code> (${t.arm} / ${t.domain})</p>

<div class="task-hero">
  <div class="figure-frame">
    <img src="../assets/studio/task__${t.key}.jpg" alt="${t.code} ${t.name}">
    <div class="figure-cap">${t.code} (${t.key}) canonical studio view</div>
  </div>
  <div class="table-scroll" style="margin:0">
    <table class="doc-table spec-table">
      <tbody>
        <tr><td>TASK ID</td><td><code>${t.code}</code></td></tr>
        <tr><td>TASK KEY</td><td><code>${t.key}</code></td></tr>
        <tr><td>DOMAIN</td><td>${t.domain}</td></tr>
        <tr><td>ARM SUITE</td><td>${t.arm}</td></tr>
        <tr><td>EMBODIMENTS</td><td>${t.robots}</td></tr>
        <tr><td>INSTANCES</td><td>${t.instances} oracle-verified layouts</td></tr>
        <tr><td>STEP CAP</td><td>35 EEF commands / episode</td></tr>
      </tbody>
    </table>
  </div>
</div>

<h2>1. Task objective</h2>
<p><strong>Dev / Standard:</strong> ${t.dev}</p>
<p><strong>Rule shift (<code>G-Task</code>):</strong> ${t.gtask}</p>

<h2>2. Verification &amp; ProcessMonitor checks</h2>
<p>${t.checks}</p>

<h2>3. Run this task</h2>
<h3>Pure VLM Zero-Shot</h3>
<pre><code>rua-arena eval \\
  --harness zero_shot \\
  --model gpt-6.3-astra \\
  --effort medium \\
  --suite manifests/public_v5.json \\
  --tasks ${t.key} \\
  --ssh-host local \\
  --gpu 0 \\
  --out ./eval_outputs/zs_${t.code.toLowerCase()}</code></pre>

<h3>Adaptive RSI harness (EmbodiedEvo example)</h3>
<pre><code>python rua_arena/harness/external_adapters/run_embodiedevo_roborsigen.py \\
  --suite manifests/public_v5.json \\
  --task ${t.key} \\
  --model gpt-6.3-astra \\
  --effort medium \\
  --ssh-host local \\
  --gpu 0 \\
  --out ./eval_outputs/embodiedevo/${t.key}</code></pre>
`;
  }

  const CORE_PAGES = [
    {
      id: "home",
      title: "RUA-Arena",
      section: "Home",
      hideToc: true,
      html: `
<h1 class="home-title">RUA-Arena: Benchmarking Recursive Self-Improvement for Robot-Use Agents</h1>

<table class="meta-table">
  <tbody>
    <tr>
      <th>Affiliations</th>
      <td>
        <div class="authors-line">
          Xingwu Zhang<sup>1</sup>, Jingyi Zhang<sup>2</sup>, Yuxi Wei<sup>3</sup>, Fan Feng<sup>4</sup>, Duanyang Du<sup>5</sup>, Changxu Wei<sup>1</sup>, Zhiyu Zheng<sup>1</sup>, Dongzhou Cheng<sup>6</sup>, Xiaojuan Qi<sup>3</sup>, Jiangning Zhang<sup>7</sup>, Jiaxing Huang<sup>1&dagger;</sup>
        </div>
        <div class="affil-line">
          <sup>1</sup> The Hong Kong Polytechnic University &nbsp;
          <sup>2</sup> Nanyang Technological University &nbsp;
          <sup>3</sup> The University of Hong Kong &nbsp;
          <sup>4</sup> The Chinese University of Hong Kong &nbsp;
          <sup>5</sup> University of Aberdeen &nbsp;
          <sup>6</sup> Shanghai Innovation Institute &nbsp;
          <sup>7</sup> Zhejiang University &nbsp;
          <sup>&dagger;</sup> Corresponding Author
        </div>
      </td>
    </tr>
    <tr>
      <th>Report</th>
      <td><a href="https://arxiv.org/pdf/2612.37516" target="_blank" rel="noopener">arXiv</a> &middot; <a href="https://huggingface.co/papers/2612.37516" target="_blank" rel="noopener">Hugging Face</a></td>
    </tr>
    <tr>
      <th>Repository</th>
      <td><a href="https://github.com/xwzhang221/RUA-Arena" target="_blank" rel="noopener">RUA-Arena</a></td>
    </tr>
    <tr>
      <th>Assets</th>
      <td><a href="https://huggingface.co/datasets/XingwuZhang/RUA-Arena-Assets" target="_blank" rel="noopener">Hugging Face (OpenUSD bundle)</a></td>
    </tr>
    <tr>
      <th>Leaderboard</th>
      <td><a href="../#leaderboard">View leaderboard</a></td>
    </tr>
  </tbody>
</table>

<div class="figure-frame">
  <img src="../assets/figures/fig1_teaser.png?v=20261222g" alt="RUA-Arena Overview">
  <div class="figure-cap">RUA-Arena benchmarks recursive self-improvement (RSI) harnesses with a frozen foundation model across 30 manipulation families, 539 verified OpenUSD instances, 4 robot embodiments, and 6 controlled OOD shift axes.</div>
</div>

<h2>BibTeX</h2>
<pre><code>@misc{zhang2026ruaarenabenchmarkingrecursiveselfimprovement,
      title={RUA-Arena: Benchmarking Recursive Self-Improvement for Robot-Use Agents},
      author={Xingwu Zhang and Jingyi Zhang and Yuxi Wei and Fan Feng and Duanyang Du and Changxu Wei and Zhiyu Zheng and Dongzhou Cheng and Xiaojuan Qi and Jiangning Zhang and Jiaxing Huang},
      year={2026},
      eprint={2612.37516},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.37516},
}</code></pre>
`
    },

    // ================= USAGE =================
    {
      id: "usage/overview",
      title: "Overview",
      section: "Usage",
      html: `
<h1>Usage Overview</h1>
<p class="lead">End-to-end workflow from local installation to Practice -> Freeze -> Transfer evaluation and leaderboard submission.</p>

<h2>1. Evaluation pipeline</h2>
<p>RUA-Arena fixes the foundation model, RGB-only observation interface, 6-DoF action channel, and episode budget while treating the software harness as the experimental variable.</p>

<div class="figure-frame">
  <img src="../assets/figures/fig2_protocol.png?v=20261223b" alt="Practice Freeze Transfer Protocol">
  <div class="figure-cap">Stage 1 Development Practice (K = 6 rollouts) -> SHA-256 Read-Only Freeze Gate -> Stage 2 Frozen Zero-Shot Transfer across Dev and 6 OOD axes.</div>
</div>

<div class="table-scroll">
  <table class="doc-table spec-table">
    <tbody>
      <tr><td>STAGE 1 (DEV)</td><td>Up to <code>K = 6</code> practice rollouts per task family on <code>Dev</code> seeds with binary <code>/check</code> feedback (stops early once 2 distinct Dev seeds pass). Harnesses may edit code, skills, prompts, or memory; VLM weights stay frozen.</td></tr>
      <tr><td>FREEZE GATE</td><td>All learned artifacts are hashed with SHA-256 and mounted read-only (<code>chmod a-w</code>). Post-episode hash mismatch fails closed.</td></tr>
      <tr><td>STAGE 2 (OOD)</td><td>Single autonomous rollout per canonical split (<code>Dev</code>, <code>G-Scene</code>, <code>G-Obj</code>, <code>G-Task</code>, <code>G-Instr</code>, <code>G-Emb</code>, <code>G-All</code>) with <code>allow_evaluate=False</code> and zero test-time rewards or retries.</td></tr>
      <tr><td>OFFLINE GRADER</td><td>Host-only <code>/check</code> runs deterministic final predicates + continuous <code>ProcessMonitor</code> trajectory audit and records full wall-clock duration (VLM thinking + perception + physics).</td></tr>
    </tbody>
  </table>
</div>

<h2>2. Reading path</h2>
<ol>
  <li><a href="#usage/install-and-download">Install &amp; Download</a>: install the Python package, configure Isaac Sim, OpenUSD assets, and optional RGB-only perception servers.</li>
  <li><a href="#usage/harness-integration">Harness Integration</a>: connect a new RSI harness through the 3-step contract and JSON-RPC endpoints.</li>
  <li><a href="#usage/configurations">Configurations</a>: inspect environment variables, manifest schema, inference settings, and episode budgets.</li>
  <li><a href="#usage/quick-evaluation">Quick Evaluation</a>: run offline table reproduction, single-task smoke checks, 30-task sweeps, and scoring.</li>
  <li><a href="#usage/submission">RUA-Arena Submission</a>: verify mandatory audit invariants and open a leaderboard submission issue.</li>
</ol>
`
    },

    {
      id: "usage/install-and-download",
      title: "Install & Download",
      section: "Usage",
      html: `
<h1>Install &amp; Download</h1>
<p class="lead">System prerequisites, package installation, OpenUSD asset layout, and optional RGB-only perception setup.</p>

<h2>1. System requirements</h2>
<p>Offline table reproduction, manifest verification, and unit tests run on CPU-only Linux or macOS. Full physics simulation requires NVIDIA Isaac Sim.</p>

<div class="table-scroll">
  <table class="doc-table spec-table">
    <tbody>
      <tr><td>OS</td><td>Ubuntu 22.04 / 24.04 LTS (verified on Ubuntu 24.04.4 LTS for Linux <code>setpriv</code> isolation); macOS supported for offline analysis and Seatbelt tests</td></tr>
      <tr><td>PYTHON</td><td>Python 3.11 (verified on <code>3.11.15</code>); 3.10+ supported for offline analysis</td></tr>
      <tr><td>GPU VRAM</td><td>24 GB+ RTX GPU per Isaac Sim worker; verified on <strong>NVIDIA RTX PRO 5000 72GB Blackwell</strong> (48 GB+ recommended for multi-lane sweeps)</td></tr>
      <tr><td>NVIDIA DRIVER</td><td>580+ (verified on <code>580.126.09</code>) with CUDA 12.8 (<code>torch==2.7.0+cu128</code>)</td></tr>
      <tr><td>SIMULATOR</td><td><strong>NVIDIA Isaac Sim <code>5.1.0.0</code></strong> + <strong>Isaac Lab <code>0.54.3</code></strong> (<code>OMNI_KIT_ACCEPT_EULA=YES</code>; native RTX Blackwell support)</td></tr>
      <tr><td>SYSTEM TOOLS</td><td><code>git</code>, <code>bash</code>, <code>ffmpeg</code>, <code>util-linux</code> (<code>setpriv</code> on Linux)</td></tr>
    </tbody>
  </table>
</div>

<h2>2. Clone and install</h2>
<pre><code>git clone https://github.com/xwzhang221/RUA-Arena.git
cd RUA-Arena
pip install -e ".[dev]"</code></pre>

<p>Verify the offline package, manifest SHA-256, and security seal tests before starting Isaac Sim:</p>
<pre><code>pytest
rua-arena info</code></pre>

<h2>3. Configure environment variables</h2>
<pre><code>cp .env.example .env</code></pre>
<p>Edit <code>.env</code> to set <code>RUA_ASSETS_ROOT</code>, <code>RUA_ISAAC_PYTHON</code>, and optional model/harness paths. See <a href="#usage/configurations">Configurations</a> for all supported variables.</p>

<h2>4. Download &amp; configure simulation assets</h2>
<p>The portable OpenUSD simulation asset bundle (~16 GB, 6,151 files covering all 4 robots, 8 scenes, 100 tabletop objects, articulated containers, and HDRI maps) is hosted publicly on Hugging Face at <a href="https://huggingface.co/datasets/XingwuZhang/RUA-Arena-Assets" target="_blank" rel="noopener">XingwuZhang/RUA-Arena-Assets</a>:</p>
<pre><code>pip install -U huggingface_hub
hf download XingwuZhang/RUA-Arena-Assets --repo-type dataset --local-dir ./rua_assets
export RUA_ASSETS_ROOT=\$(pwd)/rua_assets</code></pre>
<p>The downloaded bundle directly matches the directory layout expected under <code>RUA_ASSETS_ROOT</code>:</p>

<pre><code>\${RUA_ASSETS_ROOT}/
├── e0/
│   └── all.tsv                       # Canonical asset registry (id -&gt; relative USD path)
└── assets/
    ├── robots/                       # Franka, UR5e (+ Robotiq), Dual ARX X5, Dual I2RT YAM
    ├── Robotiq/                      # Robotiq 2F-85 gripper meshes
    ├── artvip/                       # ArtVIP scenes and articulated objects (artvip__*)
    ├── robodojo/                     # Indoor rooms and rigid manipulation assets
    ├── robowild/                     # RoboWild tabletop objects (rw__*)
    ├── simready/                     # SimReady tabletop props
    ├── allsides/                     # Rigid household objects
    ├── neoworld10k/                  # Articulated household containers
    ├── realmobility_gtask/           # Articulated rule-shift assets
    ├── realmobility_trash/           # Swing-lid trash bin assets
    └── hdri/                         # HDRI environment lighting maps</code></pre>

<p>The four kinematics descriptor YAMLs are bundled inside <code>rua_arena/sim/descriptors/</code>. Boot-test the simulator server on GPU 0:</p>
<pre><code>export RUA_ASSETS_ROOT=/path/to/rua_assets
export OMNI_KIT_ACCEPT_EULA=YES
cd rua_arena/sim &amp;&amp; \${RUA_ISAAC_PYTHON} agent_env.py --port 18200 --gpu 0</code></pre>
<p>A healthy server prints <code>agent_env ready on 18200</code> and responds at <code>http://127.0.0.1:18200/health</code>.</p>

<h2>5. Optional: RGB-only shared perception stack</h2>
<p><strong>RPent</strong>, <strong>ENPIRE</strong>, <strong>ASPIRE</strong>, <strong>RoboRSI</strong>, and <strong>SEEK</strong> consume RGB-derived perception tools (<strong>SAM 3.1</strong>, <strong>Depth Anything 3</strong>, <strong>GraspGenX</strong>). <strong>EmbodiedEvo</strong> and <strong>Zero-Shot</strong> use raw RGB and pinhole calibration directly and do not require this stack.</p>

<pre><code>python3 -m venv .venv_perception
source .venv_perception/bin/activate
pip install -r requirements-perception.txt</code></pre>

<p>Place upstream open-weight checkpoints under <code>\${RUA_MODELS_ROOT}</code> (<code>sam3.1/sam3.1_multiplex.pt</code>, <code>DA3-GIANT/</code>, <code>GraspGenXModel/</code>) and launch all three services on one GPU (~14 to 16 GB VRAM):</p>
<pre><code>RUA_PERCEPTION_GPU=0 \\
RUA_PERCEPTION_PYTHON=.venv_perception/bin/python \\
RUA_MODELS_ROOT=./models \\
bash examples/start_perception_stack.sh

curl -s http://127.0.0.1:18114/health</code></pre>

<h2>6. Optional: External RSI harness checkouts</h2>
<p>Clone upstream RSI repositories under <code>\${RUA_EXTERNAL_HARNESS_DIR}</code> to run the official adapters in <code>rua_arena/harness/external_adapters/</code>:</p>

<div class="table-scroll">
  <table class="doc-table">
    <thead>
      <tr><th>Directory</th><th>Harness</th><th>Artifact Type</th><th>Visual Input</th></tr>
    </thead>
    <tbody>
      <tr><td><code>RPent</code></td><td>RPent</td><td>Episodic memory</td><td>RGB + SAM 3.1 / DA3</td></tr>
      <tr><td><code>NVlabs_ENPIRE</code></td><td>ENPIRE</td><td>Policy + helpers</td><td>RGB + SAM 3.1 / DA3 / Grasp</td></tr>
      <tr><td><code>NVlabs_ASPIRE</code></td><td>ASPIRE</td><td>Skill library</td><td>RGB + SAM 3.1 / DA3 / Grasp</td></tr>
      <tr><td><code>EmbodiedEvo</code></td><td>EmbodiedEvo</td><td>Skills + lessons</td><td>Raw RGB + Pinhole Calib.</td></tr>
      <tr><td><code>RoboRSI</code></td><td>RoboRSI</td><td>Hierarchical skill trees</td><td>RGB + SAM 3.1 / DA3 / Grasp</td></tr>
      <tr><td><code>SEEK</code></td><td>SEEK</td><td>Procedures + rules</td><td>RGB + SAM 3.1</td></tr>
    </tbody>
  </table>
</div>
`
    },

    {
      id: "usage/harness-integration",
      title: "Model & Harness Integration",
      section: "Usage",
      html: `
<h1>Model &amp; Harness Integration</h1>
<p class="lead">Plug in any Vision-Language Model (OpenAI, Claude, Gemini, Qwen-VL, local vLLM/SGLang/Ollama) and any custom Robot-Use Agent or RSI harness without modifying the simulator.</p>

<h2>1. Plugging in any foundation model</h2>
<p><code>rua_arena/harness/model_backends.py</code> exposes a unified zero-dependency <code>VLMClient</code> supporting four backend providers:</p>

<div class="table-scroll">
  <table class="doc-table spec-table">
    <tbody>
      <tr><td>OPENAI_COMPAT</td><td>Any OpenAI-compatible <code>/v1/chat/completions</code> Vision endpoint: OpenAI API, Gemini OpenAI-compat, OpenRouter, vLLM, SGLang, Ollama, Qwen-VL, InternVL. Configure via <code>--api-base</code> / <code>RUA_API_BASE</code> and <code>RUA_API_KEY</code>.</td></tr>
      <tr><td>ANTHROPIC</td><td>Native Anthropic Messages API (<code>/v1/messages</code>) for Claude models via <code>--provider anthropic</code> and <code>ANTHROPIC_API_KEY</code>.</td></tr>
      <tr><td>CODEX_OAUTH</td><td>Official Codex CLI / OAuth Responses backend (used for GPT-6.3 Astra and GPT-6-Luna).</td></tr>
      <tr><td>AGY_BRIDGE</td><td>Sealed Antigravity ACP bridge (<code>rg-sealed-vlm</code>, zero MCP, used for Gemini 4 Neon).</td></tr>
    </tbody>
  </table>
</div>

<h3>Evaluate a custom VLM on Zero-Shot</h3>
<pre><code># Example 1: Local vLLM / SGLang server (e.g., Qwen2.5-VL-72B-Instruct)
export RUA_API_BASE=http://127.0.0.1:8000/v1
export RUA_API_KEY=EMPTY
rua-arena eval \\
  --harness zero_shot \\
  --provider openai_compat \\
  --model Qwen/Qwen2.5-VL-72B-Instruct \\
  --task H03_unfold_basket \\
  --include-dev \\
  --out ./eval_outputs/qwen_zs

# Example 2: Native Anthropic Claude API
export ANTHROPIC_API_KEY=sk-ant-...
rua-arena eval \\
  --harness zero_shot \\
  --provider anthropic \\
  --model claude-sonnet-4-5 \\
  --task H03_unfold_basket \\
  --include-dev \\
  --out ./eval_outputs/claude_zs</code></pre>

<h3>Use VLMClient inside any custom harness</h3>
<pre><code>from rua_arena.harness.model_backends import VLMClient

vlm = VLMClient.from_env("Qwen/Qwen2.5-VL-72B-Instruct", api_base="http://127.0.0.1:8000/v1")
text, usage = vlm.complete(system_prompt, user_blocks)  # input_text + input_image blocks</code></pre>

<h2>2. Plugging in any custom RSI harness</h2>
<p>Subclass <code>BaseHarness</code> in <code>rua_arena/harness/harness_api.py</code> and launch it through <code>rua-arena eval-custom</code>. The runner automatically enforces the Stage 1 budget (<code>K &lt;= 6</code>), read-only SHA-256 artifact freeze (<code>chmod a-w</code>), Stage 2 post-episode tamper checks, host-only <code>/check</code>, and full wall-clock timing.</p>

<pre><code>from pathlib import Path
from rua_arena.harness.harness_api import BaseHarness, SimClient
from rua_arena.harness.model_backends import VLMClient

class MyRSIHarness(BaseHarness):
    name = "my_rsi_harness"

    def after_practice_feedback(self, layout, artifact_dir: Path, *, success: bool, steps: int) -&gt; None:
        # Stage 1 only: update skills, code, prompts, or lessons inside artifact_dir
        ...

    def act_episode(self, sim: SimClient, layout, artifact_dir: Path, *, allow_write: bool, step_budget: int = 35) -&gt; None:
        obs = sim.post("/look", {"include_depth": False})
        cam_info = sim.post("/camera_info")
        # Query self.vlm (or your own policy) with RGB + state + frozen artifact_dir, then call /move &amp; /gripper</code></pre>

<p>Validate the reference template offline, then run your adapter on one task or all 30 tasks:</p>
<pre><code># Offline dry-run (no GPU or API key required)
python examples/custom_harness_template.py --dry-run

# Live evaluation via rua-arena eval-custom (single task or --tasks all)
rua-arena eval-custom \\
  --adapter examples/custom_harness_template.py:ExampleCustomHarness \\
  --model Qwen/Qwen2.5-VL-72B-Instruct \\
  --api-base http://127.0.0.1:8000/v1 \\
  --sim-url http://127.0.0.1:18200 \\
  --tasks H03_unfold_basket \\
  --out ./eval_outputs/my_rsi_run</code></pre>

<h2>3. Direct HTTP JSON-RPC simulator API</h2>
<p>External or non-Python harnesses can also talk directly to <code>rua_arena/sim/agent_env.py</code> through six agent-permitted HTTP endpoints (also wrapped by <code>rua_arena/harness/rg_cli.py</code>):</p>

<div class="table-scroll">
  <table class="doc-table">
    <thead>
      <tr><th>Endpoint</th><th>Request Payload</th><th>Response</th></tr>
    </thead>
    <tbody>
      <tr><td><code>POST /look</code></td><td><code>{"include_depth": false}</code></td><td>Base64 640x480 RGB frames (front + wrist cameras) and allowlisted 6-DoF EEF proprioception</td></tr>
      <tr><td><code>POST /camera_info</code></td><td><code>{}</code></td><td>Live pinhole intrinsics (<code>fx, fy, cx, cy, K</code>) and 4x4 <code>cam_to_world</code> extrinsics (OpenGL/USD: +X right, +Y up, -Z forward)</td></tr>
      <tr><td><code>POST /move</code></td><td><code>{"arm": "right"|"left", "x": ..., "y": ..., "z": ..., "roll": 0, "pitch": 0, "yaw": 0, "speed": 1.0}</code></td><td>Executes IK + impedance trajectory to 6-DoF EEF pose target; returns updated state and <code>steps_used</code></td></tr>
      <tr><td><code>POST /gripper</code></td><td><code>{"arm": "right"|"left", "command": "open"|"close", "width_cm": ...}</code></td><td>Commands gripper opening/closure; returns contact width and <code>steps_used</code></td></tr>
      <tr><td><code>POST /set_compliance</code></td><td><code>{"arm": "right"|"left", "scale": 0.1..1.0}</code></td><td>Scales impedance stiffness for force-sensitive manipulation</td></tr>
      <tr><td><code>POST /park</code></td><td><code>{"arm": "right"|"left"}</code></td><td>Retracts arm to safe neutral clearance pose</td></tr>
    </tbody>
  </table>
</div>

<h3>Host-only privileged endpoints</h3>
<p><code>POST /reset</code> and <code>POST /check</code> require the per-run <code>X-RG-Host-Secret</code> HTTP header held exclusively by the host orchestrator and stripped from agent environments. During Stage 2 (<code>allow_evaluate=False</code>), agent calls to <code>/check</code> are hard-rejected.</p>
`
    },

    {
      id: "usage/configurations",
      title: "Configurations",
      section: "Usage",
      html: `
<h1>Configurations</h1>
<p class="lead">Environment variables, manifest schema, episode budgets, and matched VLM inference settings.</p>

<h2>1. Environment variables</h2>
<p>Resolved centrally in <code>rua_arena/config.py</code> with portable relative defaults:</p>

<div class="table-scroll">
  <table class="doc-table spec-table">
    <tbody>
      <tr><td>RUA_ASSETS_ROOT</td><td>Default: <code>./assets</code>. OpenUSD scenes, robots, object assets, and <code>e0/all.tsv</code>.</td></tr>
      <tr><td>RUA_ISAAC_PYTHON</td><td>Default: <code>python</code>. Python binary inside the NVIDIA Isaac Sim environment.</td></tr>
      <tr><td>RUA_MANIFEST_PATH</td><td>Default: <code>./manifests/public_v5.json</code>. SHA-256 verified task and layout manifest.</td></tr>
      <tr><td>RUA_EXTERNAL_HARNESS_DIR</td><td>Default: <code>./external_harnesses</code>. Directory containing upstream RSI harness repos.</td></tr>
      <tr><td>RUA_MODELS_ROOT</td><td>Default: <code>./models</code>. Directory holding SAM 3.1, DA3-GIANT, and GraspGenX weights.</td></tr>
      <tr><td>RUA_PERCEPTION_URL</td><td>Default: <code>http://127.0.0.1:18114</code>. Shared RGB-only perception server endpoint.</td></tr>
      <tr><td>RUA_PERCEPTION_GPU</td><td>Default: <code>0</code>. GPU index dedicated to the RGB perception stack.</td></tr>
      <tr><td>RUA_MODEL_PROVIDER</td><td>Default: <code>auto</code>. Select <code>openai_compat</code>, <code>anthropic</code>, <code>codex_oauth</code>, or <code>agy_bridge</code>.</td></tr>
      <tr><td>RUA_API_BASE / RUA_API_KEY</td><td>OpenAI-compatible <code>/v1</code> base URL and key for OpenAI, Gemini OpenAI-compat, OpenRouter, vLLM, SGLang, or Ollama.</td></tr>
      <tr><td>ANTHROPIC_API_KEY</td><td>API key for native Anthropic Claude evaluation (<code>--provider anthropic</code>).</td></tr>
      <tr><td>RUA_CODEX_BIN / RUA_AGY_BIN</td><td>Auto-detected from <code>PATH</code>. CLI paths for Codex and sealed Antigravity backbones.</td></tr>
      <tr><td>RUA_PROXY_URL</td><td>Default: empty. Optional outbound HTTPS proxy.</td></tr>
    </tbody>
  </table>
</div>

<h2>2. Protocol &amp; inference settings</h2>
<div class="table-scroll">
  <table class="doc-table spec-table">
    <tbody>
      <tr><td>STAGE 1 BUDGET</td><td><code>K = 6</code> Dev rollouts per task family (early stop after 2 distinct Dev passes)</td></tr>
      <tr><td>ACTION STEP CAP</td><td>35 end-effector commands per episode</td></tr>
      <tr><td>WALL-CLOCK CEILING</td><td>720 s (GPT-6.3 Astra) / 1,080 s (Gemini 4 Neon)</td></tr>
      <tr><td>REASONING EFFORT</td><td>Matched <code>medium</code> across all harnesses; fast/ultrafast decoding strictly disabled</td></tr>
      <tr><td>OBSERVATION POLICY</td><td><code>rgb_calibrated_no_depth_no_gt</code> (640x480 front + wrist RGB + live pinhole calibration)</td></tr>
      <tr><td>ANYTIME HORIZONS</td><td><code>AT-SR(600)</code> primary, <code>AT-SR(300)</code> strict; <code>SPL_t</code> reference <code>T_ref = 120 s</code> (single-arm) / <code>180 s</code> (bimanual)</td></tr>
    </tbody>
  </table>
</div>

<h2>3. Manifest layout format</h2>
<p><code>manifests/public_v5.json</code> defines 539 oracle-verified OpenUSD instances across 30 task families (210 canonical leaderboard instances with <code>paired_id_slot == 0</code>, 51 additional Dev practice instances, and 278 held-out OOD instances):</p>

<pre><code>{
  "id": "H01_lamp_on_book__Dev__0",
  "task": "H01_lamp_on_book",
  "subset": "Dev",
  "variant": "dev",
  "scene": "dev_wood",
  "robot": "franka",
  "seed": 77690,
  "paired_id_slot": 0,
  "oracle_verified": true
}</code></pre>
`
    },

    {
      id: "usage/quick-evaluation",
      title: "Quick Evaluation",
      section: "Usage",
      html: `
<h1>Quick Evaluation</h1>
<p class="lead">Commands to reproduce published tables offline, run smoke evaluations, execute full 30-task sweeps, and score outputs.</p>

<h2>1. Offline verification &amp; table reproduction (no GPU)</h2>
<pre><code># Inspect paths, manifest SHA-256, and CLI availability
rua-arena info

# List all 30 task families (optional filters: --arm single|dual, --domain)
rua-arena list-tasks
rua-arena list-tasks --arm dual --domain Compliant

# List all 7 benchmarked harnesses
rua-arena list-harnesses

# Reproduce paper Tables 2, 3, 4, and 5 from results/*.json
rua-arena reproduce-tables --table all</code></pre>

<h2>2. Pure VLM Zero-Shot evaluation</h2>
<p>Requires no Stage 1 practice and no perception server (raw RGB + pinhole calibration only):</p>

<h3>Single-task smoke test</h3>
<pre><code>export RUA_ASSETS_ROOT=/path/to/rua_assets
export RUA_ISAAC_PYTHON=/path/to/isaac_env/bin/python

rua-arena eval \\
  --harness zero_shot \\
  --model gpt-6.3-astra \\
  --effort medium \\
  --suite manifests/public_v5.json \\
  --tasks H03_unfold_basket \\
  --ssh-host local \\
  --gpu 0 \\
  --out ./eval_outputs/astra_zs_smoke</code></pre>

<h3>Full 30-task evaluation (210 episodes)</h3>
<pre><code>rua-arena eval \\
  --harness zero_shot \\
  --model gpt-6.3-astra \\
  --effort medium \\
  --suite manifests/public_v5.json \\
  --ssh-host local \\
  --gpu 0 \\
  --out ./eval_outputs/astra_zs_full</code></pre>
<p>For <strong>Gemini 4 Neon</strong> via the sealed ACP bridge (<code>rg-sealed-vlm</code>, zero MCP, <code>thought_level=medium</code>), pass <code>--model gemini-4-neon-medium</code>.</p>

<h2>3. Adaptive RSI harnesses (Stage 1 -> Freeze -> Stage 2)</h2>
<p>For the 5 perception-backed harnesses (<strong>RPent</strong>, <strong>ENPIRE</strong>, <strong>ASPIRE</strong>, <strong>RoboRSI</strong>, <strong>SEEK</strong>), launch <code>examples/start_perception_stack.sh</code> first and export <code>RUA_PERCEPTION_URL</code>.</p>

<pre><code># EmbodiedEvo (Raw RGB + Pinhole Calibration, no perception server needed)
python rua_arena/harness/external_adapters/run_embodiedevo_roborsigen.py \\
  --suite manifests/public_v5.json \\
  --task H03_unfold_basket \\
  --model gpt-6.3-astra \\
  --effort medium \\
  --ssh-host local \\
  --gpu 0 \\
  --out ./eval_outputs/astra_embodiedevo/H03_unfold_basket

# RPent (RGB + shared SAM 3.1 / DA3 perception)
export RUA_PERCEPTION_URL=http://127.0.0.1:18114
python rua_arena/harness/external_adapters/run_rpent_roborsigen.py \\
  --suite manifests/public_v5.json \\
  --task H03_unfold_basket \\
  --model gpt-6.3-astra \\
  --effort medium \\
  --ssh-host local \\
  --gpu 1 \\
  --out ./eval_outputs/astra_rpent/H03_unfold_basket</code></pre>

<h2>4. Output structure &amp; scoring</h2>
<pre><code>eval_outputs/&lt;run&gt;/&lt;harness&gt;/&lt;task&gt;/
├── dev_rsi_summary.json          # Stage 1 rollouts used, mastery flag, SHA-256 freeze manifest
├── frozen_harness/               # Read-only sealed Stage 1 artifacts
├── results.jsonl                 # Canonical 7-split Stage 2 records
└── eval_&lt;Split&gt;_00/
    ├── agent.log                 # Complete thought/action transcript
    ├── result.json               # Deterministic check + ProcessMonitor trajectory audit
    └── obs/                      # Saved per-turn front and wrist RGB frames</code></pre>

<pre><code># Aggregate untimed + time-aware metrics across runs
rua-arena score ./eval_outputs/my_run</code></pre>

<h2>5. Balanced 6-domain ablation panel</h2>
<p>For fast iteration before running all 30 tasks, evaluate the 6-task balanced panel (3 single-arm + 3 bimanual = 42 episodes/condition; Kendall tau-b = 0.81 vs. full 30-task Astra ranking): <code>H03_unfold_basket</code>, <code>H22_cutlery_align</code>, <code>H26_trash_bin_dispose</code>, <code>D2_notebook_from_stack</code>, <code>D25_bimanual_tray_carry</code>, <code>D33_bimanual_sweep_dustpan</code>.</p>
`
    },

    {
      id: "usage/submission",
      title: "RUA-Arena Submission",
      section: "Usage",
      html: `
<h1>RUA-Arena Submission</h1>
<p class="lead">Integrate a new foundation model or RSI harness, audit your 210-episode bundle locally, open the adapter pull request, and submit an official leaderboard entry.</p>

<div class="action-cards">
  <a class="action-card" href="https://github.com/xwzhang221/RUA-Arena/issues/new?template=leaderboard_submission.yml" target="_blank" rel="noopener">
    <span class="action-card-title">Submit a leaderboard entry &rarr;</span>
    <span class="action-card-desc">Open the structured GitHub Leaderboard Submission form</span>
  </a>
  <a class="action-card" href="https://github.com/xwzhang221/RUA-Arena/blob/main/CONTRIBUTING.md" target="_blank" rel="noopener">
    <span class="action-card-title">Read the contribution guide &rarr;</span>
    <span class="action-card-desc">Review adapter PR conventions and offline CI checks</span>
  </a>
</div>

<div class="doc-callout">
  <strong>Required submission order</strong>
  Validate locally first, open the adapter PR second (for new harnesses or custom model providers), and submit the Leaderboard issue third with your exact commit SHA and <code>validate-submission</code> audit report.
</div>

<h2>1. Supported submission tracks</h2>
<div class="table-scroll">
  <table class="doc-table spec-table">
    <tbody>
      <tr><td>TRACK A: NEW MODEL</td><td>Evaluate a new foundation model (e.g., Claude, Qwen-VL, InternVL, Gemini, GPT, or local vLLM checkpoint) under one or more official harnesses (<code>Zero-Shot</code>, <code>RPent</code>, <code>EmbodiedEvo</code>, etc.) via <a href="#usage/harness-integration">Model &amp; Harness Integration</a>.</td></tr>
      <tr><td>TRACK B: NEW HARNESS</td><td>Evaluate a new Robot-Use Agent or RSI harness on a pinned foundation model using <code>BaseHarness</code> (<code>rua-arena eval-custom</code>) or the HTTP JSON-RPC interface.</td></tr>
      <tr><td>TRACK C: FULL CUSTOM</td><td>Evaluate a paired custom foundation model and custom RSI harness under identical Stage 1 (<code>K &lt;= 6</code>), SHA-256 freeze, RGB-only, and <code>ProcessMonitor</code> rules.</td></tr>
    </tbody>
  </table>
</div>

<h2>2. Before you submit</h2>
<ul>
  <li>Your adapter works with <code>rua-arena eval</code> / <code>rua-arena eval-custom</code> or documents exact setup and environment variables in its README.</li>
  <li>All <strong>30 task families x 7 canonical splits = 210 episodes</strong> are complete in <code>results.jsonl</code> (<code>layout_id == 0</code>).</li>
  <li>Every passing episode has valid <code>ProcessMonitor</code> traces (<code>monitor_samples &gt; 0</code>, <code>process_violations == []</code>, <code>strict_failed == []</code>).</li>
  <li>Stage 1 practice is capped at <code>K &lt;= 6</code> Dev rollouts per family with SHA-256 read-only freezing before Stage 2 (or stateless Zero-Shot), zero test-time retries or rewards, and full end-to-end wall-clock latency recorded.</li>
  <li>Offline checks pass locally (<code>pytest</code> and <code>rua-arena validate-submission</code>).</li>
</ul>

<h2>3. Audit your evaluation bundle locally</h2>
<p>Expected directory structure for a complete 30-task submission archive:</p>
<pre><code>eval_outputs/&lt;submission_name&gt;/
├── H01_lamp_on_book/
│   ├── dev_rsi_summary.json      # Stage 1 rollouts used (K &lt;= 6) + SHA-256 freeze manifest
│   ├── results.jsonl             # 7 canonical Stage 2 records (Dev + 6 OOD axes)
│   ├── eval_Dev_00/result.json   # Deterministic check + ProcessMonitor trace
│   ├── eval_G-Scene_00/result.json
│   └── ... (all 7 splits)
└── ... (all 30 task families)</code></pre>

<p>Run the official offline pre-submission validator before opening an issue:</p>
<pre><code># Full 30-task / 210-episode audit + JSON report export
rua-arena validate-submission ./eval_outputs/&lt;submission_name&gt; \\
  --json-out submission_report.json

# Smoke-test audit during development (&lt; 210 episodes)
rua-arena validate-submission ./eval_outputs/smoke_run --allow-partial</code></pre>

<h2>4. Open the adapter PR &amp; submit the application</h2>
<ol>
  <li><strong>Open a pull request (Track B / Track C):</strong> Add your minimal adapter under <code>rua_arena/harness/external_adapters/</code> (starting from <code>examples/custom_harness_template.py</code>) with dependencies, model backend flags, and expected smoke results.</li>
  <li><strong>Publish the verification archive:</strong> Host your audited bundle (<code>results.jsonl</code>, <code>dev_rsi_summary.json</code>, <code>eval_*/result.json</code>, and <code>submission_report.json</code>) on GitHub Releases, Hugging Face, or Zenodo.</li>
  <li><strong>Submit the Leaderboard issue:</strong> Fill out the <a href="https://github.com/xwzhang221/RUA-Arena/issues/new?template=leaderboard_submission.yml" target="_blank" rel="noopener">Leaderboard Submission form</a> with your submission track, adapter PR URL and commit SHA, exact model / provider / reasoning effort, <code>rua-arena validate-submission</code> PASS output, and archive link.</li>
</ol>

<h2>5. Review &amp; official leaderboard metrics</h2>
<p>Maintainers verify the submitted archive against <code>manifests/public_v5.json</code>, confirm 100% <code>ProcessMonitor</code> coverage and freeze digests, and add verified rows to the <a href="../#leaderboard">RUA-Arena Leaderboard</a>:</p>

<div class="table-scroll">
  <table class="doc-table spec-table">
    <tbody>
      <tr><td>OOD MACRO SR</td><td>Primary untimed transfer metric: macro average of binary success rate across all 6 OOD splits (180 episodes).</td></tr>
      <tr><td>GAP &amp; RETENTION</td><td><code>Gap = Dev SR - OOD Macro SR</code> (pp); <code>Retention = OOD SR / Dev SR * 100%</code> (from exact integer pass ratios).</td></tr>
      <tr><td>DELTA_RSI</td><td>Net RSI transfer gain over matched-backbone Zero-Shot: <code>OOD SR(h) - OOD SR(Zero-Shot)</code>.</td></tr>
      <tr><td>AT-SR(600)</td><td>Primary time-aware metric: <code>100 * SR * max(0, 1 - t_wall / 600)</code> including VLM thinking, perception, and physics latency.</td></tr>
      <tr><td>TIME-SPL (SPL_t)</td><td><code>100 * SR * T_ref / max(T_ref, t_wall)</code> with <code>T_ref = 120 s</code> (single-arm) / <code>180 s</code> (bimanual).</td></tr>
      <tr><td>SIGNIFICANCE</td><td>Task-clustered paired bootstrap (10,000 resamples over N = 30 families, two-sided p-values).</td></tr>
    </tbody>
  </table>
</div>

<h2>Useful links</h2>
<ul>
  <li><a href="https://github.com/xwzhang221/RUA-Arena/issues/new?template=leaderboard_submission.yml" target="_blank" rel="noopener">Submit a leaderboard entry (GitHub Issue Form)</a></li>
  <li><a href="#usage/harness-integration">Model &amp; Harness Integration Guide</a></li>
  <li><a href="https://github.com/xwzhang221/RUA-Arena/blob/main/CONTRIBUTING.md" target="_blank" rel="noopener">Contributing Guide</a></li>
  <li><a href="../#leaderboard">RUA-Arena Leaderboard</a></li>
</ul>
`
    },

    // ================= COMMON ISSUES =================
    {
      id: "common-issue",
      title: "Overview",
      section: "Common Issues",
      html: `
<h1>Common Issues</h1>
<p class="lead">Troubleshooting index for Isaac Sim startup, OS-kernel isolation seals, perception servers, and Stage 2 verification errors.</p>

<div class="table-scroll">
  <table class="doc-table">
    <thead>
      <tr><th>Category</th><th>Typical Symptoms</th></tr>
    </thead>
    <tbody>
      <tr><td><a href="#common-issue/installation">Installation Issues</a></td><td>Isaac Sim first-launch shader hang, missing <code>RUA_ASSETS_ROOT</code> assets, CUDA/VRAM OOM on perception stack, missing <code>codex</code> / <code>agy</code> auth.</td></tr>
      <tr><td><a href="#common-issue/evaluation">Evaluation Issues</a></td><td><code>setpriv</code> UID permission errors, SHA-256 freeze tamper abort, <code>ProcessMonitor</code> post-hoc pass overrides, VLM timeout / latency spikes.</td></tr>
    </tbody>
  </table>
</div>
`
    },

    {
      id: "common-issue/installation",
      title: "Installation Issues",
      section: "Common Issues",
      html: `
<h1>Installation Issues</h1>
<p class="lead">Resolving simulator boot hangs, asset path mismatches, perception VRAM limits, and model authentication.</p>

<h2>1. Isaac Sim hangs on first launch</h2>
<p>First-time RTX shader compilation takes 1 to 3 minutes. Ensure <code>TMPDIR</code> and <code>OPTIX_CACHE_PATH</code> point to a writable filesystem with &gt; 10 GB free space and set <code>OMNI_KIT_ACCEPT_EULA=YES</code>:</p>
<pre><code>export OMNI_KIT_ACCEPT_EULA=YES
export OPTIX_CACHE_PATH=/tmp/optix_cache
mkdir -p "$OPTIX_CACHE_PATH"</code></pre>

<h2>2. Missing asset registry or USD path errors</h2>
<p>Run <code>rua-arena info</code> and confirm <code>assets_exists: True</code>. Verify <code>\${RUA_ASSETS_ROOT}/e0/all.tsv</code> exists and contains relative paths matching <code>\${RUA_ASSETS_ROOT}/assets/...</code>.</p>

<h2>3. Perception server CUDA OOM</h2>
<p>Running SAM 3.1, DA3-GIANT, and GraspGenX together requires ~14 to 16 GB VRAM. Isolate the perception stack on a dedicated GPU via <code>RUA_PERCEPTION_GPU</code> rather than sharing a 24 GB GPU with multiple Isaac Sim lanes.</p>

<h2>4. Missing Codex or Antigravity credentials</h2>
<ul>
  <li><strong>Codex (GPT-6.3 Astra / GPT-6-Luna):</strong> Set <code>OPENAI_API_KEY</code> or place valid credentials at <code>~/.codex/auth.json</code>.</li>
  <li><strong>Antigravity (Gemini 4 Neon):</strong> Authenticate via <code>agy login --no-browser</code> and verify <code>RUA_AGY_BIN</code> is on <code>PATH</code>.</li>
</ul>
<p>Never commit credentials or <code>.env</code> files to git; run <code>pytest tests/test_repo_hygiene.py</code> to verify cleanliness.</p>
`
    },

    {
      id: "common-issue/evaluation",
      title: "Evaluation Issues",
      section: "Common Issues",
      html: `
<h1>Evaluation Issues</h1>
<p class="lead">Resolving OS-kernel seal errors, Stage 2 freeze failures, ProcessMonitor rejections, and wall-clock timeouts.</p>

<h2>1. Linux setpriv permission denied</h2>
<p><code>codex_seal.py</code> isolates agent subprocesses via <code>/usr/bin/setpriv --reuid=&lt;61000..65534&gt; --clear-groups --no-new-privs</code>. This requires the host orchestrator to have capability to drop UIDs (standard inside root GPU containers). The seal fails closed intentionally if neither Linux <code>setpriv</code> nor macOS Seatbelt (<code>sandbox-exec</code>) is available.</p>

<h2>2. Stage 2 SHA-256 freeze tamper abort</h2>
<p>If a Stage 2 episode fails with a freeze digest mismatch, the harness attempted to write cache files (e.g., <code>__pycache__</code>, temporary logs, or updated memory JSONs) inside <code>frozen_harness/</code>. Redirect all runtime scratch writes to the ephemeral episode workdir and pass <code>PYTHONDONTWRITEBYTECODE=1</code>.</p>

<h2>3. Raw pass rejected by ProcessMonitor</h2>
<p>Inspect <code>result.json</code> fields <code>process_violations</code> and <code>strict_failed</code>. Common causes:</p>
<ul>
  <li><code>gripper_inside_carcass</code> / <code>gripper_not_clear_movable</code>: call <code>/park</code> or retract the gripper clear of cabinet doors/drawers before terminating.</li>
  <li><code>fixture_xy_drift</code> / <code>fixture_yaw_spin</code>: reduce approach speed or lower compliance stiffness (<code>/set_compliance</code>) to avoid dragging heavy bases.</li>
  <li><code>D33_debris_hand_lifted_too_high</code>: sweep debris along the table surface into the dustpan rather than picking cubes by hand.</li>
</ul>

<h2>4. Episode wall-clock timeouts</h2>
<p>Verify fast/ultrafast decoding is disabled and <code>effort=medium</code> is set. Excessive multi-agent reflection loops (e.g., &gt; 30 s/step) can exceed the 600 s <code>AT-SR(600)</code> horizon even when untimed SR remains non-zero.</p>
`
    },

    // ================= SIMULATION TASKS =================
    {
      id: "sim-tasks",
      title: "Overview",
      section: "Simulation Tasks",
      html: `
<h1>Simulation Tasks</h1>
<p class="lead">30 contact-rich manipulation families (15 single-arm + 15 bimanual) totaling 539 oracle-verified OpenUSD instances across 6 capability domains.</p>

<div class="figure-frame">
  <img src="../assets/figures/fig4_suite_scenes.png?v=20261222g" alt="RUA-Arena Capability Domains, Task Suite, and Indoor Scenes">
  <div class="figure-cap">Capability domains, 20 representative task setups, and 8 indoor scenes across 539 oracle-verified OpenUSD instances.</div>
</div>

<h2>1. Capability domains</h2>
<div class="table-scroll">
  <table class="doc-table">
    <thead>
      <tr><th>Domain</th><th>Families</th><th>Instances</th><th>Core Physical Challenge</th></tr>
    </thead>
    <tbody>
      <tr><td><strong>Articulated Mechanisms</strong></td><td>6 (<code>S01, S02, S10, S15, D03, D04</code>)</td><td>126</td><td>Hinges, latches, sliding doors, collapsible walls, kinematic arc constraints</td></tr>
      <tr><td><strong>Semantic Sorting</strong></td><td>5 (<code>S03, S06, S13, S14, D14</code>)</td><td>105</td><td>Multi-category classification, drawer/lid coordination, card-ordered sorting</td></tr>
      <tr><td><strong>Compliant Interaction</strong></td><td>5 (<code>D01, D02, D06, D10, D11</code>)</td><td>97</td><td>Force-regulated stabilization, self-closing springs, sleeve sliding, stack extraction</td></tr>
      <tr><td><strong>Spatial Alignment</strong></td><td>5 (<code>S04, S05, S07, S11, S12</code>)</td><td>83</td><td>Sub-centimeter alignment, narrow bay insertion, concentric stacking, goal-photo matching</td></tr>
      <tr><td><strong>Bimanual Transport</strong></td><td>5 (<code>D05, D07, D08, D12, D15</code>)</td><td>80</td><td>Synchronized dual-arm lifting, mid-air handovers, pouring, level barrier traversal</td></tr>
      <tr><td><strong>Detour &amp; Occlusion</strong></td><td>4 (<code>S08, S09, D09, D13</code>)</td><td>48</td><td>Obstacle-avoidance pushing, unstacking occluded targets, crossing swaps, dustpan sweeping</td></tr>
    </tbody>
  </table>
</div>

<h2>2. Complete 30-family index</h2>
<p>Click any task ID below or expand a domain folder in the left sidebar to view studio renders, rule shifts, verification checks, and CLI commands.</p>
<div class="table-scroll">
  <table class="doc-table">
    <thead>
      <tr><th>ID</th><th>Task Key</th><th>Arm</th><th>Domain</th><th>Inst.</th></tr>
    </thead>
    <tbody>
      ${TASKS.map(
        (t) =>
          `<tr><td><a href="#sim-tasks/${t.key}"><strong>${t.code}</strong></a></td><td><code>${t.key}</code></td><td>${t.arm}</td><td>${t.domain}</td><td>${t.instances}</td></tr>`
      ).join("")}
    </tbody>
  </table>
</div>
`
    },

    {
      id: "sim-tasks/ood-shifts",
      title: "6 Controlled OOD Shifts",
      section: "Simulation Tasks",
      html: `
<h1>6 Controlled OOD Shifts</h1>
<p class="lead">Every task family pairs its Dev layout with five single-factor generalization axes plus a simultaneous 5-in-1 compositional split.</p>

<div class="figure-frame">
  <img src="../assets/figures/fig3_shifts_gallery.png?v=20261223b" alt="Six Controlled Generalization Axes">
  <div class="figure-cap">Camera-locked comparison of Dev and the six controlled distribution shifts: G-Scene, G-Obj, G-Task, G-Instr, G-Emb, and G-All.</div>
</div>

<h2>1. Split breakdown</h2>
<div class="table-scroll">
  <table class="doc-table">
    <thead>
      <tr><th>Split Key</th><th>Axis</th><th>Controlled Perturbation Relative to Dev</th><th>Verified Inst.</th></tr>
    </thead>
    <tbody>
      <tr><td><code>Dev</code></td><td>In-Distribution</td><td>Development room (<code>dev_wood</code>), source robot, baseline objects and instruction</td><td>81</td></tr>
      <tr><td><code>G-Scene</code></td><td>Scene Shift</td><td>Held-out furnished indoor room (new lighting, surface material, table height, backdrop)</td><td>74</td></tr>
      <tr><td><code>G-Obj</code></td><td>Object Shift</td><td>Unseen target items or containers with altered geometry, scale, and material</td><td>74</td></tr>
      <tr><td><code>G-Task</code></td><td>Task Rule Shift</td><td>Altered task goal or mechanism in the same workspace (e.g., retrieve vs. store, fragile U-barrier, fan vs. lamp)</td><td>74</td></tr>
      <tr><td><code>G-Instr</code></td><td>Instruction Shift</td><td>3-tier rewritten instructions: <strong>I1</strong> lexical paraphrase (30 slot-0), <strong>I2</strong> goal intent (28), <strong>I3</strong> indirect reference (23)</td><td>81</td></tr>
      <tr><td><code>G-Emb</code></td><td>Embodiment Shift</td><td>Cross-robot transfer: Franka Panda -&gt; UR5e (single-arm); Dual ARX X5 -&gt; Dual I2RT YAM (bimanual)</td><td>81</td></tr>
      <tr><td><code>G-All</code></td><td>Compositional (5-in-1)</td><td>Simultaneous application of all five shifts above</td><td>74</td></tr>
    </tbody>
  </table>
</div>

<h2>2. Public vs. held-out pool</h2>
<ul>
  <li><strong>210 canonical leaderboard instances</strong> (<code>paired_id_slot == 0</code>): 30 <code>Dev</code> + 180 <code>OOD</code> (1 per task per split).</li>
  <li><strong>51 additional Dev practice instances</strong> for Stage 1 multi-seed mastery.</li>
  <li><strong>278 hidden held-out OOD instances</strong> including all 28 tier-I2 and 23 tier-I3 instruction instances.</li>
</ul>
`
    },

    {
      id: "sim-tasks/embodiments",
      title: "Embodiments & Scenes",
      section: "Simulation Tasks",
      html: `
<h1>Embodiments &amp; Scenes</h1>
<p class="lead">Four robot platforms behind a unified 6-DoF JSON-RPC interface and eight furnished indoor scenes.</p>

<div class="figure-frame">
  <img src="../assets/figures/fig5_stats_rooms.png" alt="Instance Distribution and Indoor Rooms">
  <div class="figure-cap">Verified instance distribution across splits, robot embodiments, and furnished indoor room environments.</div>
</div>

<h2>1. Four robot embodiments</h2>
<p><code>rua_arena/sim/robot_arm.py</code> resolves embodiment-specific kinematics and gripper mapping internally so SHA-256 frozen Stage 1 code transfers zero-shot across robots.</p>

<div class="table-scroll">
  <table class="doc-table">
    <thead>
      <tr><th>Suite</th><th>Role</th><th>Robot Platform</th><th>Kinematics &amp; Gripper</th><th>Instances</th></tr>
    </thead>
    <tbody>
      <tr><td>Single-Arm</td><td>Source (<code>Dev</code>, <code>Scene</code>, <code>Obj</code>, <code>Task</code>, <code>Instr</code>)</td><td><strong>Franka Panda</strong></td><td>7-DoF arm, parallel-jaw gripper</td><td>191</td></tr>
      <tr><td>Single-Arm</td><td>Target (<code>G-Emb</code>, <code>G-All</code>)</td><td><strong>UR5e</strong></td><td>6-DoF arm</td><td>77</td></tr>
      <tr><td>Bimanual</td><td>Source (<code>Dev</code>, <code>Scene</code>, <code>Obj</code>, <code>Task</code>, <code>Instr</code>)</td><td><strong>Dual ARX X5</strong></td><td>2 x 6-DoF compliant arms</td><td>193</td></tr>
      <tr><td>Bimanual</td><td>Target (<code>G-Emb</code>, <code>G-All</code>)</td><td><strong>Dual I2RT YAM</strong></td><td>2 x 6-DoF industrial arms</td><td>78</td></tr>
    </tbody>
  </table>
</div>

<h2>2. Furnished indoor scenes</h2>
<ul>
  <li><strong>Development room:</strong> <code>dev_wood</code> (Parquet Study, ash-oak desk).</li>
  <li><strong>Held-out evaluation rooms:</strong> <code>dev_living</code> (Sunlit Living Room), <code>parlor</code> (Modern Kitchen), <code>rw_office</code> (Executive Office), <code>dining</code> (Walnut Dining Room), plus additional studio scenes (<code>kitchen</code>, <code>rw_study</code>, and held-out variations) covering diverse lighting, table heights, and surface materials.</li>
</ul>
`
    },

    {
      id: "sim-tasks/process-monitor",
      title: "ProcessMonitor & Anti-Cheat",
      section: "Simulation Tasks",
      html: `
<h1>ProcessMonitor &amp; Anti-Cheat</h1>
<p class="lead">Five defense-in-depth security layers and continuous trajectory-level physical validity auditing.</p>

<h2>1. Five security isolation layers</h2>
<div class="table-scroll">
  <table class="doc-table spec-table">
    <tbody>
      <tr><td>1. PROCESS SPLIT</td><td>Isaac Sim runs privileged in a separate process; <code>/reset</code> and <code>/check</code> require host-only <code>X-RG-Host-Secret</code> stripped from agent subprocesses.</td></tr>
      <tr><td>2. OS KERNEL SEAL</td><td>Linux <code>setpriv --reuid=61000..65534 --clear-groups --no-new-privs</code> or macOS Seatbelt (<code>sandbox-exec</code>) blocks reads of <code>rua_arena/sim/</code>, <code>manifests/</code>, and host files. Fails closed if unavailable.</td></tr>
      <tr><td>3. ZERO-WEB / MCP</td><td>Ephemeral <code>0700</code> HOME per episode. Locks <code>web_search=disabled</code>, <code>plugins=false</code>, <code>fast_mode=false</code>, empty <code>mcp_config.json</code>, and denies <code>mcp(*)</code> / URL tools.</td></tr>
      <tr><td>4. SHA-256 FREEZE</td><td>Stage 1 artifacts are hashed and mounted read-only (<code>chmod a-w</code>). Post-episode tree digest is verified after every Stage 2 split.</td></tr>
      <tr><td>5. PROCESSMONITOR</td><td>Continuous per-step physics auditor in <code>rua_arena/sim/process_monitor.py</code> rejecting physically invalid completions that pass final-state checks alone.</td></tr>
    </tbody>
  </table>
</div>

<h2>2. ProcessMonitor rejection categories</h2>
<ul>
  <li><strong>Gripper entanglement &amp; carcass intrusion:</strong> gripper left inside cabinet interiors or wedged against movable doors/drawers.</li>
  <li><strong>Fixture drift &amp; yaw spin:</strong> heavy fixtures (cabinets, drawers, laptop bases, toolboxes, lamp bases) dragged or spun beyond physical tolerances.</li>
  <li><strong>Unlatched lid clipping:</strong> forcing latched lids open without releasing clasps.</li>
  <li><strong>Mid-episode instability &amp; shortcuts:</strong> stacked notebooks toppled mid-episode (D01), off-table drops, or hand-lifting debris instead of sweeping (D13).</li>
</ul>

<p>Across the 2,940 GPT-6.3 Astra and Gemini 4 Neon benchmark episodes, <code>ProcessMonitor</code> caught and rejected <strong>96 physically invalid raw passes (7.6%)</strong> (41 Astra + 55 Neon) with 100% monitor coverage across all 1,175 verified passes.</p>

<h2>3. Automated security verification</h2>
<pre><code>pytest tests/test_security_seal.py tests/test_repo_hygiene.py -v</code></pre>
`
    }
  ];

  const TASK_PAGES = TASKS.map((t) => ({
    id: `sim-tasks/${t.key}`,
    title: `${t.code} ${t.name}`,
    section: `Simulation Tasks / ${t.domain}`,
    html: renderTaskPage(t)
  }));

  const SIDEBAR = [
    {
      label: "Home",
      items: [{ label: "RUA-Arena", id: "home" }]
    },
    {
      label: "Usage",
      items: [
        { label: "Overview", id: "usage/overview" },
        { label: "Install & Download", id: "usage/install-and-download" },
        { label: "Model & Harness Integration", id: "usage/harness-integration" },
        { label: "Configurations", id: "usage/configurations" },
        { label: "Quick Evaluation", id: "usage/quick-evaluation" },
        { label: "RUA-Arena Submission", id: "usage/submission" }
      ]
    },
    {
      label: "Common Issues",
      items: [
        { label: "Overview", id: "common-issue" },
        { label: "Installation Issues", id: "common-issue/installation" },
        { label: "Evaluation Issues", id: "common-issue/evaluation" }
      ]
    },
    {
      label: "Simulation Tasks",
      items: [
        { label: "Overview", id: "sim-tasks" },
        { label: "6 Controlled OOD Shifts", id: "sim-tasks/ood-shifts" },
        { label: "Embodiments & Scenes", id: "sim-tasks/embodiments" },
        { label: "ProcessMonitor & Anti-Cheat", id: "sim-tasks/process-monitor" },
        ...DOMAIN_ORDER.map((dom) => ({
          label: dom,
          children: TASKS.filter((t) => t.domain === dom).map((t) => ({
            label: `${t.code} ${t.name}`,
            id: `sim-tasks/${t.key}`
          }))
        }))
      ]
    },
    {
      label: "Leaderboard",
      items: [{ label: "Leaderboard", href: "../#leaderboard" }]
    },
    {
      label: "Webpage",
      items: [{ label: "Project Website", href: "../" }]
    }
  ];

  window.RUA_DOC_DATA = {
    sidebar: SIDEBAR,
    pages: [...CORE_PAGES, ...TASK_PAGES]
  };
})();
