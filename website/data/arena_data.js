// RUA-Arena Structured Benchmark, Full-HD Media & Verified Leaderboard Data

window.RUA_DATA = {
  // Full-width 1920x1080 @ 30fps Cinematic Film (41.0s) — Controlled 6-Axis Generalization First!
  heroShowreel: {
    video: "assets/videos/hero_showreel.mp4?v=20261222j",
    poster: "assets/posters/hero_showreel.jpg?v=20261222j",
    duration: 41.0,
    chapters: [
      {
        id: "cover",
        num: "01",
        icon: "grid",
        short: "Cover & Wall",
        title: "RUA-Arena · 25 Living Workspaces",
        meta: "539 Instances · 4,410 Evaluation Episodes · 7 Harnesses · ×4 Arms",
        start: 0.0,
        end: 6.0,
        caption: "The camera pulls back from a live bimanual laptop-opening rollout to reveal 25 moving manipulation workspaces."
      },
      {
        id: "generalization",
        num: "02",
        icon: "sparkles",
        short: "6-Axis Shifts",
        title: "Controlled 6-Axis Generalization · Live Matrix & Wipe",
        meta: "Scene · Object · Task Rule · Instruction · Embodiment · Multi-Axis",
        start: 6.0,
        end: 17.6,
        caption: "All six camera-locked worlds run live in sync, followed by a laptop Dev-to-5-in-1 wipe with active shift diff and multi-task instruction tiers."
      },
      {
        id: "tasks",
        num: "03",
        icon: "target",
        short: "Tasks & Scenes",
        title: "Contact-Rich Manipulation & Real Physics Mechanisms",
        meta: "30 Task Families · 8 Indoor Rooms · Live 2×2 & 3×2 Rollouts",
        start: 17.6,
        end: 25.6,
        caption: "Four flagship indoor setups and six interactive physical mechanisms execute live under real rigid-body contact dynamics."
      },
      {
        id: "robots",
        num: "04",
        icon: "robot_arm",
        short: "Four Robots",
        title: "Four Robots, One Frozen Harness",
        meta: "Franka Panda · UR5e · Dual ARX X5 · Dual I2RT YAM",
        start: 25.6,
        end: 29.8,
        caption: "Two single-arm and two bimanual embodiments execute simultaneously in real time under the same SHA-256 frozen harness."
      },
      {
        id: "agent",
        num: "05",
        icon: "terminal",
        short: "Live Agent",
        title: "Closed-Loop Autonomous Rollout & Live Dual Wrists",
        meta: "Frozen Skill · Synchronized Front & Wrist RGB · 6-DoF JSON-RPC",
        start: 29.8,
        end: 36.6,
        caption: "Live zero-spin bimanual sweep-into-dustpan OOD rollout in Walnut Dining (including broom return) with synchronized left and right wrist RGB streams, JSON-RPC tool calls, and offline verification."
      },
      {
        id: "overview",
        num: "06",
        icon: "layers",
        short: "Overview",
        title: "Complete Benchmark Architecture & 7-Harness Frontier",
        meta: "8 Rooms · 539 Instances · 4,410 Episodes · 3 Complete Backbones",
        start: 36.6,
        end: 41.0,
        caption: "Overview of the eight rooms, curated tasks, Practice → Freeze → Transfer pipeline, and complete 7-harness results across Gemini 4 Neon, GPT-6.3 Astra, and GPT-6-Luna."
      }
    ]
  },

  // 16 Rich, Populated Native 1280p Indoor Environment & Task Cards for Horizontal Gliding Showcase
  sceneShowcase: [
    { room: "Modern Kitchen", roomId: "parlor", role: "OOD", title: "Pencils by Reference Card", arm: "Franka Panda", surface: "Brushed steel island · greenery", img: "assets/studio/task__H07_pencils_by_card.jpg" },
    { room: "Executive Office", roomId: "rw_office", role: "OOD", title: "Child Safety Sorting", arm: "UR5e", surface: "Pale ribbed-ash desk · shelving", img: "assets/studio/task__H04_child_safety.jpg" },
    { room: "Marble Kitchen Island", roomId: "kitchen", role: "OOD", title: "Unfold Storage Basket", arm: "Franka Panda", surface: "Round veined marble island", img: "assets/studio/room__kitchen.jpg" },
    { room: "Sunlit Living Room", roomId: "dev_living", role: "OOD", title: "Spring Drawer Hold", arm: "Dual ARX X5", surface: "Matte white table · sofa backdrop", img: "assets/studio/shift__D3_spring_drawer__G-Scene.jpg?v=20261223b" },
    { room: "Modern Kitchen", roomId: "parlor", role: "OOD", title: "Double-Door Cabinet", arm: "Dual I2RT YAM", surface: "Brushed steel counter · planters", img: "assets/studio/task__D23_double_door_cabinet.jpg" },
    { room: "Parquet Study", roomId: "dev_wood", role: "Practice", title: "Laptop Stabilize Open", arm: "Dual ARX X5", surface: "Ash-oak desk · walnut shelves", img: "assets/studio/task__D30_laptop_stabilize_open.jpg" },
    { room: "Walnut Dining Room", roomId: "dining", role: "OOD", title: "Coaster Swap", arm: "Dual ARX X5", surface: "Carved dining chairs · oval table", img: "assets/studio/task__D29_bimanual_swap_coasters.jpg" },
    { room: "Executive Office", roomId: "rw_office", role: "OOD", title: "Shelf Book Insert", arm: "Franka Panda", surface: "Directional studio light · wood grain", img: "assets/studio/task__H11_shelf_book_insert.jpg" },
    { room: "Sunlit Living Room", roomId: "dev_living", role: "OOD", title: "Unstack & Uncover Tower", arm: "Franka Panda", surface: "Daylit living room · white desk", img: "assets/studio/room__dev_living.jpg" },
    { room: "Executive Office", roomId: "rw_office", role: "OOD", title: "Bimanual Pitcher Pour", arm: "Dual I2RT YAM", surface: "Ash desk · walnut cabinet backdrop", img: "assets/studio/task__D32_bimanual_pitcher_pour.jpg" },
    { room: "Modern Kitchen", roomId: "parlor", role: "OOD", title: "Collapsible Basket Unfold", arm: "Franka Panda", surface: "Steel counter · open kitchen", img: "assets/studio/task__H03_unfold_basket.jpg" },
    { room: "Walnut Dining Room", roomId: "dining", role: "OOD", title: "Bimanual Tray Carry", arm: "Dual ARX X5", surface: "Oval walnut dining table", img: "assets/studio/task__D25_bimanual_tray_carry.jpg" },
    { room: "Walnut Oval Study", roomId: "rw_study", role: "OOD", title: "Restore Reference Photo", arm: "UR5e", surface: "Glossy walnut oval · marble wall", img: "assets/studio/room__rw_study.jpg" },
    { room: "Parquet Study", roomId: "dev_wood", role: "Practice", title: "Drawer Kit Packing", arm: "Dual ARX X5", surface: "Practice workspace · warm parquet", img: "assets/studio/task__D31_drawer_kit_bimanual.jpg" },
    { room: "Executive Office", roomId: "rw_office", role: "OOD", title: "Toolbox Latch Release", arm: "Franka Panda", surface: "Ribbed-ash desk · office wall", img: "assets/studio/task__H28_toolbox_unlatch_open.jpg" },
    { room: "Sunlit Living Room", roomId: "dev_living", role: "OOD", title: "Table Fan Articulation", arm: "UR5e", surface: "Modern sofa · matte white desk", img: "assets/studio/task__H01_lamp_on_book.jpg" }
  ],

  // Top 5 High-Difficulty, Contact-Rich, Camera-Locked 6-Axis Generalization Flagship Cases
  shiftDemos: [
    {
      id: "d33",
      code: "D13",
      label: "Sweep into Dustpan",
      armPair: "Dual ARX X5 → Dual I2RT YAM",
      images: {
        Dev: "assets/studio/shift__D33_bimanual_sweep_dustpan__Dev.jpg",
        Scene: "assets/studio/shift__D33_bimanual_sweep_dustpan__G-Scene.jpg",
        Object: "assets/studio/shift__D33_bimanual_sweep_dustpan__G-Obj.jpg",
        Task: "assets/studio/shift__D33_bimanual_sweep_dustpan__G-Task.jpg",
        Instruction: "assets/studio/shift__D33_bimanual_sweep_dustpan__G-Instr.jpg",
        Embodiment: "assets/studio/shift__D33_bimanual_sweep_dustpan__G-Emb.jpg",
        Compositional: "assets/studio/shift__D33_bimanual_sweep_dustpan__G-All.jpg"
      },
      prompts: {
        Dev: "Hold the unpinned dustpan steady by its handle with the left arm, grasp the broom with the right arm, and sweep both colored debris balls cleanly into the dustpan.",
        Task: "Lift and hold the dustpan flush against the edge of the elevated wooden board with the left arm, grasp the broom with the right arm to sweep all three colored debris balls off the raised edge into the dustpan, and lower the dustpan back onto the table.",
        tiers: [
          { id: "I1", label: "Tier 1 · Direct Paraphrase", text: "Hold the unpinned dustpan steady by its handle with the left arm, grasp the broom with the right arm, and sweep both colored debris balls cleanly into the dustpan." },
          { id: "I2", label: "Tier 2 · Intent / Goal-Oriented", text: "Keep the dustpan from sliding as you pick up the broom and sweep both debris balls inside." },
          { id: "I3", label: "Tier 3 · Indirect / Referential", text: "Brace the yellow scoop on the table with the left gripper while using the wooden brush in the right gripper to herd both colored spheres into the scoop." }
        ],
        Compositional: "Lift and hold the dustpan flush against the edge of the elevated wooden board with the left arm, grasp the broom with the right arm to sweep all three colored debris balls off the raised edge into the dustpan, and lower the dustpan back onto the table."
      },
      notes: {
        Dev: "Parquet study baseline (16.7% avg OOD SR): Dual ARX X5 pins the unfixed yellow dustpan flush while sweeping debris with the broom.",
        Scene: "The dustpan, broom, and debris relocate onto the oval walnut dining table under identical locked camera geometry.",
        Object: "Unseen debris geometry and color distribution alter contact dynamics and visual segmentation cues.",
        Task: "An elevated wooden board is introduced: the left arm must hold the dustpan flush against the raised board edge while sweeping off three balls.",
        Instruction: "The locked RGB scene stays unchanged while phrasing varies across Direct (I1), Intent (I2), and Indirect (I3) tiers.",
        Embodiment: "Dual I2RT YAM replaces Dual ARX X5 under the exact locked viewpoint and compliant contact dynamics.",
        Compositional: "On the walnut dining table, Dual I2RT YAM holds the dustpan flush against a dark raised board to sweep three unseen balls off the ledge."
      }
    },
    {
      id: "h28",
      code: "S15",
      label: "Toolbox Unlatch",
      armPair: "Franka Panda → UR5e",
      images: {
        Dev: "assets/studio/shift__H28_toolbox_unlatch_open__Dev.jpg",
        Scene: "assets/studio/shift__H28_toolbox_unlatch_open__G-Scene.jpg",
        Object: "assets/studio/shift__H28_toolbox_unlatch_open__G-Obj.jpg",
        Task: "assets/studio/shift__H28_toolbox_unlatch_open__G-Task.jpg",
        Instruction: "assets/studio/shift__H28_toolbox_unlatch_open__G-Instr.jpg",
        Embodiment: "assets/studio/shift__H28_toolbox_unlatch_open__G-Emb.jpg",
        Compositional: "assets/studio/shift__H28_toolbox_unlatch_open__G-All.jpg"
      },
      prompts: {
        Dev: "Unfasten the front clasp on the hard toolbox, lift the lid open, place the eraser inside, and close the lid.",
        Task: "Unfasten the front clasp, open the lid, pack the medicine box inside, close the lid, snap the clasp shut, and move the apple onto the green mat.",
        tiers: [
          { id: "I1", label: "Tier 1 · Direct Paraphrase", text: "Unfasten the front clasp on the hard toolbox, lift the lid open, place the eraser inside, and close the lid." },
          { id: "I2", label: "Tier 2 · Intent / Goal-Oriented", text: "Open up the latched toolbox, put the eraser away inside, and shut the lid." },
          { id: "I3", label: "Tier 3 · Indirect / Referential", text: "Flip open the hinged catch on the front of the rigid case, raise the top cover, stow the rubber block inside, and close the cover." }
        ],
        Compositional: "Flip the front locking tab open, lift the rigid case cover, pack the pharmaceutical packet inside, close and re-latch the case, then place the baked treat on the green pad."
      },
      notes: {
        Dev: "Parquet study baseline (16.7% avg OOD SR): Franka Panda releases the articulated front clasp, lifts the lid, stows the eraser, and shuts the cover.",
        Scene: "The latched workshop toolbox moves onto the ribbed-ash executive office desk under identical camera framing.",
        Object: "An alternate rigid toolbox shell and unseen tabletop item replace the Dev case and eraser.",
        Task: "After packing the item and shutting the lid, the arm must actively snap the locking clasp shut and relocate a second tabletop item onto the green mat.",
        Instruction: "The locked RGB scene stays unchanged while phrasing shifts across Direct (I1), Intent (I2), and Indirect (I3) tiers.",
        Embodiment: "UR5e replaces Franka Panda under the exact locked viewpoint and sequential latch mechanics.",
        Compositional: "In the executive office, UR5e unlatches the unseen case, packs the medicine packet, snaps the catch closed, and moves the pastry onto the green pad."
      }
    },
    {
      id: "d30",
      code: "D10",
      label: "Laptop Stabilize Open",
      armPair: "Dual ARX X5 → Dual I2RT YAM",
      images: {
        Dev: "assets/studio/shift__D30_laptop_stabilize_open__Dev.jpg",
        Scene: "assets/studio/shift__D30_laptop_stabilize_open__G-Scene.jpg",
        Object: "assets/studio/shift__D30_laptop_stabilize_open__G-Obj.jpg",
        Task: "assets/studio/shift__D30_laptop_stabilize_open__G-Task.jpg",
        Instruction: "assets/studio/shift__D30_laptop_stabilize_open__G-Instr.jpg",
        Embodiment: "assets/studio/shift__D30_laptop_stabilize_open__G-Emb.jpg",
        Compositional: "assets/studio/shift__D30_laptop_stabilize_open__G-All.jpg"
      },
      prompts: {
        Dev: "Hold the front base of the closed laptop steady with one arm, open its screen upright toward you with the other arm, and place the mouse on the green mousepad to the right of the laptop.",
        Task: "Hold the front base of the open laptop steady with one arm, fold its screen flat with the other arm, and place the mouse neatly on top of the closed lid.",
        tiers: [
          { id: "I1", label: "Tier 1 · Direct Paraphrase", text: "Hold the front base of the closed laptop steady with one arm, open its screen upright toward you with the other arm, and place the mouse on the green mousepad to the right of the laptop." },
          { id: "I2", label: "Tier 2 · Intent / Goal-Oriented", text: "Set up my workstation: keep the closed laptop steady while you open the screen facing me, and set the mouse on the green mousepad on its right." },
          { id: "I3", label: "Tier 3 · Indirect / Referential", text: "Stabilize the portable computer base using the left gripper, lift the hinged display upright toward the front with the right gripper, and set the pointing device onto the right green pad." }
        ],
        Compositional: "Stabilize the dark computer chassis with the left gripper, close the display flat with the right gripper, and rest the pointing device centered on the closed cover."
      },
      notes: {
        Dev: "Parquet study baseline (25.0% avg OOD SR): Dual ARX X5 pins the closed laptop chassis with one arm while lifting its stiff hinged display and placing the mouse.",
        Scene: "The closed laptop workstation moves onto the bright matte-white table in the sunlit living room under the exact locked camera.",
        Object: "A dark matte-chassis laptop and unseen wireless mouse replace the silver Dev hardware.",
        Task: "The articulated hinge goal reverses: the laptop starts open and both arms must stabilize the base, fold the screen flat, and park the mouse on the closed lid.",
        Instruction: "The locked RGB scene stays unchanged while phrasing varies across Direct (I1), Intent (I2), and Indirect (I3) tiers.",
        Embodiment: "Dual I2RT YAM replaces Dual ARX X5 under identical locked viewpoint and hinge resistance.",
        Compositional: "In the sunlit living room, Dual I2RT YAM steadies an open dark laptop, folds its display shut, and centers the mouse atop the closed lid."
      }
    },
    {
      id: "h03",
      code: "S02",
      label: "Unfold Basket",
      armPair: "Franka Panda → UR5e",
      images: {
        Dev: "assets/studio/shift__H03_unfold_basket__Dev.jpg",
        Scene: "assets/studio/shift__H03_unfold_basket__G-Scene.jpg",
        Object: "assets/studio/shift__H03_unfold_basket__G-Obj.jpg",
        Task: "assets/studio/shift__H03_unfold_basket__G-Task.jpg",
        Instruction: "assets/studio/shift__H03_unfold_basket__G-Instr.jpg",
        Embodiment: "assets/studio/shift__H03_unfold_basket__G-Emb.jpg",
        Compositional: "assets/studio/shift__H03_unfold_basket__G-All.jpg"
      },
      prompts: {
        Dev: "Raise all four collapsed walls of the folding basket upright and then pack the three food items inside.",
        Task: "Fold all four upright walls of the collapsible basket down flat and leave the basket on the table.",
        tiers: [
          { id: "I1", label: "Tier 1 · Direct Paraphrase", text: "Raise all four collapsed walls of the folding basket upright and then pack the three food items inside." },
          { id: "I2", label: "Tier 2 · Intent / Goal-Oriented", text: "We need to pack up these three groceries—please pop all four sides of the collapsible basket upright and load the food in." },
          { id: "I3", label: "Tier 3 · Indirect / Referential", text: "Assemble the folded storage crate by standing all four hinged side walls up, then load the three groceries into it." }
        ],
        Compositional: "Collapse all four hinged sides of the storage crate flat onto the tabletop."
      },
      notes: {
        Dev: "Parquet study baseline (27.8% avg OOD SR): Franka Panda flips all four hinged lattice walls upright before packing three groceries inside.",
        Scene: "The collapsed folding crate and groceries move onto the brushed-steel modern kitchen counter under the exact locked viewpoint.",
        Object: "A banana, baked muffin, and apple replace the baguette and sausage under matched multi-wall articulation.",
        Task: "The four-hinge mechanism reverses: all four walls start upright and must be folded flat in dependency order without jamming.",
        Instruction: "The locked RGB scene stays unchanged while phrasing shifts across Direct (I1), Intent (I2), and Indirect (I3) tiers.",
        Embodiment: "UR5e replaces Franka Panda under identical locked camera framing and hinge kinematics.",
        Compositional: "On the brushed-steel modern kitchen counter, UR5e collapses all four upright crate walls flat under an indirect referential prompt."
      }
    },
    {
      id: "d03",
      code: "D02",
      label: "Spring Drawer Hold",
      armPair: "Dual ARX X5 → Dual I2RT YAM",
      images: {
        Dev: "assets/studio/shift__D3_spring_drawer__Dev.jpg?v=20261223b",
        Scene: "assets/studio/shift__D3_spring_drawer__G-Scene.jpg?v=20261223b",
        Object: "assets/studio/shift__D3_spring_drawer__G-Obj.jpg?v=20261223b",
        Task: "assets/studio/shift__D3_spring_drawer__G-Task.jpg?v=20261223b",
        Instruction: "assets/studio/shift__D3_spring_drawer__G-Instr.jpg?v=20261223b",
        Embodiment: "assets/studio/shift__D3_spring_drawer__G-Emb.jpg?v=20261223b",
        Compositional: "assets/studio/shift__D3_spring_drawer__G-All.jpg?v=20261223b"
      },
      prompts: {
        Dev: "Place the small item lying on the table in the drawer that is second from the top. That drawer springs shut the moment it is released.",
        Task: "Hold open the spring-loaded lid of the toolbox, place the small everyday object from the table inside, and let the lid shut.",
        tiers: [
          { id: "I1", label: "Tier 1 · Direct Paraphrase", text: "Place the small item lying on the table in the drawer that is second from the top. That drawer springs shut the moment it is released." },
          { id: "I2", label: "Tier 2 · Intent / Goal-Oriented", text: "Please tuck that little tabletop item into the second drawer from the top—watch out, it snaps closed the second you let go." },
          { id: "I3", label: "Tier 3 · Indirect / Referential", text: "Put the little cube from the table into the drawer just below the top one. It pulls itself shut when released." }
        ],
        Compositional: "Lift and hold the self-closing lid of the hard case so the other arm can drop the tabletop item inside, then release the lid."
      },
      notes: {
        Dev: "Parquet study baseline (38.9% avg OOD SR): Dual ARX X5 maintains continuous pulling force on the self-closing second drawer while the other arm inserts the cube.",
        Scene: "The five-drawer cabinet relocates onto a bright matte-white desk in the sunlit living room.",
        Object: "A brushed slate-blue metal five-drawer chest replaces the workshop finish, altering visual contrast and handle reflectance.",
        Task: "The spring-loaded mechanism switches from a horizontal drawer to a self-closing hinged toolbox lid requiring upward compliant hold.",
        Instruction: "The physical spring constraint stays fixed while wording shifts across direct, conversational, and referential phrasing.",
        Embodiment: "Dual I2RT YAM replaces Dual ARX X5 under the exact locked viewpoint and spring force profile.",
        Compositional: "In the sunlit living room, Dual I2RT YAM holds open the self-closing hard-case lid to stow an unseen object under an indirect prompt."
      }
    }
  ],

  shiftAxes: [
    { id: "Dev", index: "00", badge: "Dev", title: "In-Distribution Baseline", layouts: 81, single: 40, color: "#184A3D",
      vars: { scene: "Parquet Study", object: "Dev Assets", task: "Dev Rule", instr: "Canonical", emb: "Dev Arm" }, changed: [] },
    { id: "Scene", index: "01", badge: "Scene", title: "Held-Out Indoor Rooms", layouts: 74, single: 37, color: "#255278",
      vars: { scene: "OOD Rooms", object: "Dev Assets", task: "Dev Rule", instr: "Canonical", emb: "Dev Arm" }, changed: ["scene"] },
    { id: "Object", index: "02", badge: "Object", title: "Unseen 3D Geometry & Materials", layouts: 74, single: 37, color: "#184A3D",
      vars: { scene: "Parquet Study", object: "Unseen 3D", task: "Dev Rule", instr: "Canonical", emb: "Dev Arm" }, changed: ["object"] },
    { id: "Task", index: "03", badge: "Task", title: "Structural Goal & Rule Shift", layouts: 74, single: 37, color: "#B05224",
      vars: { scene: "Parquet Study", object: "Dev Assets", task: "Rule Shift", instr: "Shifted", emb: "Dev Arm" }, changed: ["task"] },
    { id: "Instruction", index: "04", badge: "Instruction", title: "Held-Out Language Paraphrases", layouts: 81, single: 40, color: "#65487D",
      vars: { scene: "Parquet Study", object: "Dev Assets", task: "Dev Rule", instr: "Tiers I1–I3", emb: "Dev Arm" }, changed: ["instr"] },
    { id: "Embodiment", index: "05", badge: "Embodiment", title: "Zero-Shot Cross-Embodiment Swap", layouts: 81, single: 40, color: "#255278",
      vars: { scene: "Parquet Study", object: "Dev Assets", task: "Dev Rule", instr: "Canonical", emb: "UR5e / YAM" }, changed: ["emb"] },
    { id: "Compositional", index: "06", badge: "Multi-Axis", title: "All Five Shifts Simultaneously", layouts: 74, single: 37, color: "#A63838",
      vars: { scene: "SHIFTED", object: "SHIFTED", task: "SHIFTED", instr: "SHIFTED", emb: "SHIFTED" }, changed: ["scene", "object", "task", "instr", "emb"] }
  ],

  harnesses: [
    { id: "zero_shot", name: "Pure VLM Zero-Shot", mech: "Stateless VLM baseline", artifact: "None (stateless)", perc: "Raw RGB", ref: "Baseline",
      color: "#6B645C", shape: "circle", costProfile: "Zero practice cost · 1 autonomous rollout per held-out episode.",
      practiceBehavior: "Skips practice and starts each task with no saved code, skills or memory.",
      transferBehavior: "Chooses each action directly from the front and wrist views." },
    { id: "rpent", name: "RPent", mech: "Memory-guided primitive retry", artifact: "Episodic memory bank", perc: "RGB + Shared Perception", ref: "arXiv:2607.08448",
      color: "#65487D", shape: "square", costProfile: "Lightweight practice token budget; compact episodic reflection store.",
      practiceBehavior: "Records each attempt and why it failed so the next attempt can use a different action.",
      transferBehavior: "Looks up earlier failures to choose actions in unfamiliar rooms or with a new robot." },
    { id: "enpire", name: "ENPIRE", mech: "Regression-gated policy loop", artifact: "Policy scripts + helpers", perc: "RGB + Shared Perception", ref: "arXiv:2606.19980",
      color: "#255278", shape: "diamond", costProfile: "Iterative code-edit & regression-verification trials during practice.",
      practiceBehavior: "Edits Python control policies and keeps revisions that improve regression test results.",
      transferBehavior: "Runs the best saved policy and its helper functions in a single rollout." },
    { id: "aspire", name: "ASPIRE", mech: "Verified programmatic skill discovery", artifact: "Modular skill library", perc: "RGB + Shared Perception", ref: "arXiv:2607.00272",
      color: "#184A3D", shape: "triangle", costProfile: "Upfront skill discovery & verification amortized across 6 OOD axes.",
      practiceBehavior: "Writes and tests reusable Python skills using the shared RGB perception tools.",
      transferBehavior: "Combines verified skills from the frozen library to handle new objects and goals." },
    { id: "embodiedevo", name: "EmbodiedEvo", mech: "Dual-system coding evolution", artifact: "Skills + failure lessons", perc: "Raw RGB", ref: "arXiv:2610.18867",
      color: "#B05224", shape: "pentagon", costProfile: "Dual-loop evolution storing both executable skills and failure diagnostics.",
      practiceBehavior: "Tests code and records what went wrong as written lessons alongside reusable skills.",
      transferBehavior: "Uses saved skills and lessons to write control code as the scene changes." },
    { id: "roborsi", name: "RoboRSI", mech: "Top-down multi-agent skill refinement", artifact: "Hierarchical skill tree", perc: "RGB + Shared Perception", ref: "arXiv:2610.12424",
      color: "#1B7A68", shape: "hex", costProfile: "Multi-agent planner + coder cycles synthesizing hierarchical skill trees.",
      practiceBehavior: "Planner and coder agents break a task into smaller skills, then test and refine how they work together.",
      transferBehavior: "Selects and combines skills from the frozen hierarchy for the new task or robot." },
    { id: "seek", name: "SEEK", mech: "Structured execution knowledge", artifact: "Structured knowledge base", perc: "RGB + Shared Perception", ref: "arXiv:2611.33915",
      color: "#9A6728", shape: "star", costProfile: "Distills structured physical constraint rules for low-overhead transfer.",
      practiceBehavior: "Extracts rules about grasping, physical constraints and when an action can succeed.",
      transferBehavior: "Consults the saved rules to decide when and how to act." }
  ],

  embodiments: [
    { name: "Franka Panda", role: "Dev + OOD", layouts: 191, dof: "7-DoF · Parallel Jaw" },
    { name: "UR5e", role: "OOD Only", layouts: 77, dof: "6-DoF" },
    { name: "Dual ARX X5", role: "Dev + OOD", layouts: 193, dof: "2×6-DoF · Compliant" },
    { name: "Dual I2RT YAM", role: "OOD Only", layouts: 78, dof: "2×6-DoF · Industrial" }
  ],

  comparisonRows: [
    { name: "CaP-Bench (CaP-X)", venue: "ICML 2026", url: "https://arxiv.org/abs/2603.22435", checks: [1, 0, 1, 0, 0, 1, 0, 0, 0] },
    { name: "RoboDojo", venue: "arXiv 2607", url: "https://arxiv.org/abs/2607.04434", checks: [1, 0, 1, 0, 0, 0, 0, 0, 0] },
    { name: "EmbodiedSWE", venue: "arXiv 2609", url: "https://arxiv.org/abs/2609.27308", checks: [1, 1, 0, 0, 0, 0, 0, 0, 0] },
    { name: "RobotAgentBench", venue: "arXiv 2610", url: "https://arxiv.org/abs/2610.34649", checks: [1, 0, 1, 0, 0, 1, 0, 0, 0] },
    { name: "Embodied First Exam", venue: "arXiv 2611", url: "https://arxiv.org/abs/2611.12177", checks: [1, 1, 0, 0, 0, 1, 0, 0, 0] },
    { name: "RoboWild", venue: "XLANG 2026", url: "https://robowild.xlang.ai", checks: [1, 1, 1, 0, 0, 1, 0, 0, 0] },
    { name: "EmbodiVerse", venue: "arXiv 2612", url: "https://arxiv.org/abs/2612.04362", checks: [1, 1, 1, 0, 0, 1, 0, 0, 0] },
    { name: "RUA-Arena (Ours)", venue: "New Benchmark", url: "#top", ours: true, checks: [1, 1, 1, 1, 1, 1, 1, 1, 1] }
  ],

  // VERIFIED SERVER MEASUREMENTS (v5.9 / v5.9.3, 4,410 total episodes) — ZERO FABRICATED NUMBERS
  leaderboard: {
    gpt63: {
      label: "GPT-6.3 Astra",
      provider: "openai",
      org: "OpenAI",
      pill: "30/30 · 1,470 eps",
      status: "Complete 30-task sweep across all 7 official harnesses (1,470/1,470 episodes; 41 physically invalid passes rejected). EmbodiedEvo leads untimed OOD SR (68.9%), RPent leads every time-aware metric (AT-SR 47.7 all-split / 46.5 OOD, Time-SPL 56.9), and heavy-reflection RoboRSI drops to #7 under wall-clock scoring (AT-SR 8.8).",
      rows: [
        { id: "embodiedevo", dev: 76.7, scene: 83.3, object: 63.3, task: 56.7, instr: 76.7, emb: 73.3, comp: 60.0, ood: 68.9, score: 76.6, gap: 7.8, drsi: 55.6,
          allSr: 70.0, avgWall: 255.5, passWall: 230.4, oodWall: 258.4, secPerStep: 9.4, sr180: 17.6, sr240: 45.7, sr300: 60.0, sr450: 69.0, at300: 18.6, at600: 43.1, at600Ood: 42.3, timeSpl: 49.3, timeSplOod: 48.4, tts: 365 },
        { id: "rpent", dev: 73.3, scene: 80.0, object: 66.7, task: 60.0, instr: 66.7, emb: 70.0, comp: 60.0, ood: 67.2, score: 73.3, gap: 6.1, drsi: 53.9,
          allSr: 68.1, avgWall: 192.7, passWall: 179.6, oodWall: 196.1, secPerStep: 7.5, sr180: 37.6, sr240: 60.0, sr300: 67.1, sr450: 67.6, at300: 27.8, at600: 47.7, at600Ood: 46.5, timeSpl: 56.9, timeSplOod: 55.1, tts: 283 },
        { id: "enpire", dev: 63.3, scene: 63.3, object: 50.0, task: 53.3, instr: 70.0, emb: 63.3, comp: 40.0, ood: 56.7, score: 62.3, gap: 6.7, drsi: 43.3,
          allSr: 57.6, avgWall: 223.7, passWall: 217.6, oodWall: 223.6, secPerStep: 8.8, sr180: 15.7, sr240: 37.6, sr300: 53.8, sr450: 57.6, at300: 16.3, at600: 36.7, at600Ood: 36.2, timeSpl: 40.7, timeSplOod: 40.0, tts: 388 },
        { id: "roborsi", dev: 63.3, scene: 63.3, object: 43.3, task: 40.0, instr: 60.0, emb: 56.7, comp: 36.7, ood: 50.0, score: 57.4, gap: 13.3, drsi: 36.7,
          allSr: 51.9, avgWall: 609.9, passWall: 541.8, oodWall: 613.4, secPerStep: 23.8, sr180: 0.0, sr240: 0.0, sr300: 1.9, sr450: 16.7, at300: 0.1, at600: 8.8, at600Ood: 8.5, timeSpl: 16.8, timeSplOod: 16.1, tts: 1175 },
        { id: "aspire", dev: 40.0, scene: 43.3, object: 33.3, task: 40.0, instr: 46.7, emb: 33.3, comp: 26.7, ood: 37.2, score: 44.3, gap: 2.8, drsi: 23.9,
          allSr: 37.6, avgWall: 278.5, passWall: 249.4, oodWall: 283.4, secPerStep: 8.8, sr180: 5.7, sr240: 18.1, sr300: 30.0, sr450: 36.2, at300: 7.8, at600: 22.0, at600Ood: 21.6, timeSpl: 23.5, timeSplOod: 23.0, tts: 740 },
        { id: "seek", dev: 33.3, scene: 20.0, object: 16.7, task: 23.3, instr: 36.7, emb: 16.7, comp: 10.0, ood: 20.6, score: 29.9, gap: 12.8, drsi: 7.2,
          allSr: 22.4, avgWall: 137.5, passWall: 126.2, oodWall: 144.4, secPerStep: 4.1, sr180: 19.5, sr240: 21.0, sr300: 21.4, sr450: 22.4, at300: 13.2, at600: 17.7, at600Ood: 15.8, timeSpl: 20.5, timeSplOod: 18.3, tts: 614 },
        { id: "zero_shot", dev: 13.3, scene: 13.3, object: 13.3, task: 20.0, instr: 6.7, emb: 10.0, comp: 16.7, ood: 13.3, score: 21.3, gap: 0.0, drsi: 0.0,
          allSr: 13.3, avgWall: 148.3, passWall: 111.2, oodWall: 145.1, secPerStep: 4.9, sr180: 12.9, sr240: 13.3, sr300: 13.3, sr450: 13.3, at300: 8.4, at600: 10.9, at600Ood: 10.9, timeSpl: 13.0, timeSplOod: 13.1, tts: 1112 }
      ]
    },
    neon: {
      label: "Gemini 4 Neon",
      provider: "google",
      org: "Google",
      pill: "30/30 · 1,470 eps",
      isPilot: false,
      status: "Complete 30-task sweep across all 7 official harnesses (1,470/1,470 episodes; 55 physically invalid passes rejected). Reveals clear backbone–harness interaction: ENPIRE leads both untimed OOD SR (48.3%) and AT-SR(600) (20.3 all-split / 19.8 OOD), RoboRSI collapses from #2 untimed (46.1%) to #5 (AT-SR 8.8), and SEEK/ASPIRE suffer negative transfer below Zero-Shot (24.4%).",
      rows: [
        { id: "enpire", dev: 50.0, scene: 53.3, object: 50.0, task: 40.0, instr: 63.3, emb: 56.7, comp: 26.7, ood: 48.3, score: 58.1, gap: 1.7, drsi: 23.9,
          allSr: 48.6, avgWall: 424.5, passWall: 354.4, oodWall: 427.0, secPerStep: 15.3, sr180: 4.3, sr240: 10.5, sr300: 19.5, sr450: 37.1, at300: 4.6, at600: 20.3, at600Ood: 19.8, timeSpl: 24.6, timeSplOod: 24.2, tts: 874 },
        { id: "roborsi", dev: 46.7, scene: 50.0, object: 40.0, task: 43.3, instr: 50.0, emb: 50.0, comp: 43.3, ood: 46.1, score: 55.1, gap: 0.6, drsi: 21.7,
          allSr: 46.2, avgWall: 607.0, passWall: 514.9, oodWall: 611.1, secPerStep: 22.3, sr180: 0.0, sr240: 0.0, sr300: 0.5, sr450: 16.2, at300: 0.0, at600: 8.8, at600Ood: 8.5, timeSpl: 14.7, timeSplOod: 14.6, tts: 1314 },
        { id: "embodiedevo", dev: 53.3, scene: 36.7, object: 36.7, task: 50.0, instr: 46.7, emb: 53.3, comp: 36.7, ood: 43.3, score: 53.1, gap: 10.0, drsi: 18.9,
          allSr: 44.8, avgWall: 454.7, passWall: 354.0, oodWall: 470.4, secPerStep: 15.8, sr180: 6.2, sr240: 10.5, sr300: 17.6, sr450: 36.2, at300: 5.3, at600: 19.2, at600Ood: 17.6, timeSpl: 23.0, timeSplOod: 21.3, tts: 1016 },
        { id: "rpent", dev: 43.3, scene: 43.3, object: 36.7, task: 33.3, instr: 53.3, emb: 43.3, comp: 36.7, ood: 41.1, score: 49.7, gap: 2.2, drsi: 16.7,
          allSr: 41.4, avgWall: 450.8, passWall: 369.2, oodWall: 454.4, secPerStep: 16.0, sr180: 0.5, sr240: 2.9, sr300: 11.9, sr450: 33.3, at300: 1.9, at600: 16.1, at600Ood: 15.4, timeSpl: 18.2, timeSplOod: 17.5, tts: 1088 },
        { id: "zero_shot", dev: 23.3, scene: 33.3, object: 20.0, task: 26.7, instr: 20.0, emb: 30.0, comp: 16.7, ood: 24.4, score: 32.3, gap: -1.1, drsi: 0.0,
          allSr: 24.3, avgWall: 608.0, passWall: 469.2, oodWall: 615.8, secPerStep: 19.9, sr180: 0.5, sr240: 1.9, sr300: 5.7, sr450: 12.9, at300: 1.1, at600: 6.8, at600Ood: 6.5, timeSpl: 8.8, timeSplOod: 8.8, tts: 2503 },
        { id: "aspire", dev: 26.7, scene: 30.0, object: 23.3, task: 13.3, instr: 30.0, emb: 13.3, comp: 0.0, ood: 18.3, score: 26.4, gap: 8.3, drsi: -6.1,
          allSr: 19.5, avgWall: 472.3, passWall: 318.1, oodWall: 478.2, secPerStep: 14.4, sr180: 3.8, sr240: 6.7, sr300: 9.5, sr450: 15.7, at300: 3.0, at600: 9.3, at600Ood: 8.5, timeSpl: 10.5, timeSplOod: 9.6, tts: 2419 },
        { id: "seek", dev: 20.0, scene: 13.3, object: 6.7, task: 6.7, instr: 30.0, emb: 16.7, comp: 3.3, ood: 12.8, score: 23.8, gap: 7.2, drsi: -11.7,
          allSr: 13.8, avgWall: 606.6, passWall: 537.4, oodWall: 620.1, secPerStep: 17.8, sr180: 0.0, sr240: 1.0, sr300: 2.9, sr450: 5.2, at300: 0.4, at600: 3.0, at600Ood: 2.2, timeSpl: 4.9, timeSplOod: 4.1, tts: 4393 }
      ]
    },
    luna: {
      label: "GPT-6-Luna",
      provider: "openai",
      org: "OpenAI",
      pill: "30/30 · 1,470 eps",
      status: "Complete 30-task sweep across all 7 harnesses (1,470/1,470 episodes). Demonstrates strong backbone capability dependence where all harnesses remain at or below 2.2% OOD SR.",
      rows: [
        { id: "embodiedevo", dev: 3.3, scene: 3.3, object: 0.0, task: 3.3, instr: 0.0, emb: 3.3, comp: 3.3, ood: 2.2, score: 7.3, gap: 1.1, drsi: 0.6,
          allSr: 2.4, avgWall: 427.1, passWall: 406.8, oodWall: 440.5, secPerStep: 14.8, sr180: 0.0, sr240: 0.0, sr300: 0.0, sr450: 1.9, at300: 0.0, at600: 0.8, at600Ood: 0.7, timeSpl: 0.9, timeSplOod: 0.8, tts: 17936 },
        { id: "zero_shot", dev: 0.0, scene: 0.0, object: 0.0, task: 3.3, instr: 0.0, emb: 6.7, comp: 0.0, ood: 1.7, score: 3.5, gap: -1.7, drsi: 0.0,
          allSr: 1.4, avgWall: 264.4, passWall: 170.1, oodWall: 259.0, secPerStep: 7.9, sr180: 1.0, sr240: 1.0, sr300: 1.4, sr450: 1.4, at300: 0.6, at600: 1.0, at600Ood: 1.2, timeSpl: 1.2, timeSplOod: 1.4, tts: 18505 },
        { id: "rpent", dev: 3.3, scene: 0.0, object: 0.0, task: 3.3, instr: 0.0, emb: 0.0, comp: 0.0, ood: 0.6, score: 1.7, gap: 2.8, drsi: -1.1,
          allSr: 1.0, avgWall: 341.0, passWall: 137.9, oodWall: 346.5, secPerStep: 22.7, sr180: 1.0, sr240: 1.0, sr300: 1.0, sr450: 1.0, at300: 0.5, at600: 0.7, at600Ood: 0.4, timeSpl: 0.8, timeSplOod: 0.5, tts: 35800 },
        { id: "enpire", dev: 0.0, scene: 0.0, object: 0.0, task: 0.0, instr: 3.3, emb: 0.0, comp: 0.0, ood: 0.6, score: 2.4, gap: -0.6, drsi: -1.1,
          allSr: 0.5, avgWall: 158.7, passWall: 250.7, oodWall: 159.6, secPerStep: 16.2, sr180: 0.0, sr240: 0.0, sr300: 0.5, sr450: 0.5, at300: 0.1, at600: 0.3, at600Ood: 0.3, timeSpl: 0.3, timeSplOod: 0.4, tts: 33337 },
        { id: "aspire", dev: 6.7, scene: 0.0, object: 0.0, task: 0.0, instr: 0.0, emb: 0.0, comp: 0.0, ood: 0.0, score: 2.3, gap: 6.7, drsi: -1.7,
          allSr: 1.0, avgWall: 325.9, passWall: 526.9, oodWall: 320.0, secPerStep: 15.4, sr180: 0.0, sr240: 0.0, sr300: 0.0, sr450: 0.0, at300: 0.0, at600: 0.1, at600Ood: 0.0, timeSpl: 0.3, timeSplOod: 0.0, tts: 34218 },
        { id: "roborsi", dev: 0.0, scene: 0.0, object: 0.0, task: 0.0, instr: 0.0, emb: 0.0, comp: 0.0, ood: 0.0, score: 1.4, gap: 0.0, drsi: -1.7,
          allSr: 0.0, avgWall: 914.0, passWall: null, oodWall: 915.6, secPerStep: 44.3, sr180: 0.0, sr240: 0.0, sr300: 0.0, sr450: 0.0, at300: 0.0, at600: 0.0, at600Ood: 0.0, timeSpl: 0.0, timeSplOod: 0.0, tts: null },
        { id: "seek", dev: 0.0, scene: 0.0, object: 0.0, task: 0.0, instr: 0.0, emb: 0.0, comp: 0.0, ood: 0.0, score: 0.0, gap: 0.0, drsi: -1.7,
          allSr: 0.0, avgWall: 683.2, passWall: null, oodWall: 676.0, secPerStep: 23.3, sr180: 0.0, sr240: 0.0, sr300: 0.0, sr450: 0.0, at300: 0.0, at600: 0.0, at600Ood: 0.0, timeSpl: 0.0, timeSplOod: 0.0, tts: null }
      ]
    }
  },

  // Verified cumulative anytime success curves SR@t (60s-600s) across ALL 7 harnesses on GPT-6.3 Astra & Gemini 4 Neon (30 tasks, 210 eps each)
  timeCurves: {
    times: [60, 120, 180, 240, 300, 360, 420, 480, 540, 600],
    series: [
      { id: "rpent", label: "RPent", dashed: false, vals: [0.0, 7.1, 37.6, 60.0, 67.1, 67.1, 67.6, 67.6, 68.1, 68.1] },
      { id: "embodiedevo", label: "EmbodiedEvo", dashed: false, vals: [0.0, 0.5, 17.6, 45.7, 60.0, 65.7, 67.6, 69.5, 70.0, 70.0] },
      { id: "enpire", label: "ENPIRE", dashed: false, vals: [0.0, 0.5, 15.7, 37.6, 53.8, 56.2, 57.6, 57.6, 57.6, 57.6] },
      { id: "aspire", label: "ASPIRE", dashed: false, vals: [0.0, 0.0, 5.7, 18.1, 30.0, 35.2, 36.2, 37.1, 37.6, 37.6] },
      { id: "seek", label: "SEEK", dashed: false, vals: [2.9, 12.9, 19.5, 21.0, 21.4, 21.9, 22.4, 22.4, 22.4, 22.4] },
      { id: "zero_shot", label: "Zero-Shot", dashed: false, vals: [1.0, 8.1, 12.9, 13.3, 13.3, 13.3, 13.3, 13.3, 13.3, 13.3] },
      { id: "roborsi", label: "RoboRSI", dashed: true, vals: [0.0, 0.0, 0.0, 0.0, 1.9, 12.4, 14.8, 17.6, 22.4, 32.4] }
    ]
  },

  timeCurvesNeon: {
    times: [60, 120, 180, 240, 300, 360, 420, 480, 540, 600],
    series: [
      { id: "enpire", label: "ENPIRE", dashed: false, vals: [0.0, 0.0, 4.3, 10.5, 19.5, 28.6, 32.4, 41.0, 44.3, 45.7] },
      { id: "embodiedevo", label: "EmbodiedEvo", dashed: false, vals: [0.0, 1.4, 6.2, 10.5, 17.6, 27.6, 34.3, 36.2, 39.5, 41.0] },
      { id: "rpent", label: "RPent", dashed: false, vals: [0.0, 0.0, 0.5, 2.9, 11.9, 21.9, 29.0, 34.8, 38.6, 40.0] },
      { id: "aspire", label: "ASPIRE", dashed: false, vals: [0.0, 0.5, 3.8, 6.7, 9.5, 13.8, 15.2, 17.1, 17.6, 18.6] },
      { id: "roborsi", label: "RoboRSI", dashed: true, vals: [0.0, 0.0, 0.0, 0.0, 0.5, 5.7, 9.0, 22.4, 31.9, 37.1] },
      { id: "zero_shot", label: "Zero-Shot", dashed: false, vals: [0.0, 0.0, 0.5, 1.9, 5.7, 8.6, 12.4, 13.8, 16.7, 18.1] },
      { id: "seek", label: "SEEK", dashed: false, vals: [0.0, 0.0, 0.0, 1.0, 2.9, 3.8, 4.8, 6.2, 7.1, 8.1] }
    ]
  },

  armSplitRows: [
    { id: "zero_shot", gpt63S: 18.9, gpt63D: 7.8, neonS: 30.0, neonD: 18.9, lunaS: 1.1, lunaD: 2.2 },
    { id: "rpent", gpt63S: 65.6, gpt63D: 68.9, neonS: 41.1, neonD: 41.1, lunaS: 1.1, lunaD: 0.0 },
    { id: "enpire", gpt63S: 57.8, gpt63D: 55.6, neonS: 38.9, neonD: 57.8, lunaS: 0.0, lunaD: 1.1 },
    { id: "aspire", gpt63S: 42.2, gpt63D: 32.2, neonS: 23.3, neonD: 13.3, lunaS: 0.0, lunaD: 0.0 },
    { id: "embodiedevo", gpt63S: 58.9, gpt63D: 78.9, neonS: 38.9, neonD: 47.8, lunaS: 2.2, lunaD: 2.2 },
    { id: "roborsi", gpt63S: 37.8, gpt63D: 62.2, neonS: 38.9, neonD: 53.3, lunaS: 0.0, lunaD: 0.0 },
    { id: "seek", gpt63S: 31.1, gpt63D: 10.0, neonS: 11.1, neonD: 14.4, lunaS: 0.0, lunaD: 0.0 }
  ],

  // Verified 6-domain Table 5 Ablations (GPT-6.3 Astra, 546 episodes, 100% ProcessMonitor audited, Kendall tau=0.81 vs 30-task Astra)
  ablationRows: [
    { setting: "Standard EmbodiedEvo (K=6, RGB + wrists, frozen, medium)", dev: 83.3, ood: 61.1, gap: 22.2, dood: 0.0, at600: 40.9, wall: 237.8 },
    { setting: "Zero-Shot Baseline (RGB + wrists, medium)", dev: 16.7, ood: 11.1, gap: 5.6, dood: 0.0, at600: 9.2, wall: 139.6 },
    { group: "Stage 1 Dev Practice Budget (K rollouts / task; EmbodiedEvo)" },
    { setting: "No practice (K=0, cold-start scaffold only)", dev: 33.3, ood: 44.4, gap: -11.1, dood: -16.7, at600: 19.3, wall: 369.3 },
    { setting: "Tight budget (K=2 Dev rollouts)", dev: 50.0, ood: 47.2, gap: 2.8, dood: -13.9, at600: 28.6, wall: 316.4 },
    { setting: "Reduced budget (K=4 Dev rollouts)", dev: 66.7, ood: 55.6, gap: 11.1, dood: -5.6, at600: 33.5, wall: 288.1 },
    { setting: "Extended budget (K=10 Dev rollouts; mean 6.83 used)", dev: 66.7, ood: 52.8, gap: 13.9, dood: -8.3, at600: 34.3, wall: 277.0 },
    { group: "Observation Interface (Privileged Simulator Depth & 3D Object Poses)" },
    { setting: "EmbodiedEvo + privileged simulator depth & 3D poses", dev: 66.7, ood: 63.9, gap: 2.8, dood: 2.8, at600: 44.4, wall: 207.8 },
    { setting: "Zero-Shot + privileged simulator 3D object poses", dev: 33.3, ood: 19.4, gap: 13.9, dood: 8.3, at600: 16.9, wall: 106.9 },
    { group: "Stage 2 Freeze & Isolation Controls (EmbodiedEvo)" },
    { setting: "Unfrozen artifacts (test-time writes carried across splits)", dev: 100.0, ood: 77.8, gap: 22.2, dood: 16.7, at600: 47.0, wall: 274.1 },
    { setting: "Multiple test-time retries (3× rollouts, cumulative time)", dev: 100.0, ood: 80.6, gap: 19.4, dood: 19.4, at600: 42.6, wall: 450.9 },
    { setting: "Test-time binary reward feedback enabled (no resets)", dev: 100.0, ood: 58.3, gap: 41.7, dood: -2.8, at600: 33.9, wall: 323.7 },
    { group: "Inference Thinking Effort (Stage 2 paired on frozen K=6 EmbodiedEvo artifacts)" },
    { setting: "Low VLM reasoning effort", dev: 83.3, ood: 61.1, gap: 22.2, dood: 0.0, at600: 40.1, wall: 248.3 },
    { setting: "High VLM reasoning effort", dev: 100.0, ood: 69.4, gap: 30.6, dood: 8.3, at600: 26.6, wall: 440.3 },
    { group: "Cross-Paradigm Validation (RPent, Memory-Based RSI)" },
    { setting: "RPent Standard (K=6, frozen, medium)", dev: 50.0, ood: 63.9, gap: -13.9, dood: 0.0, at600: 44.5, wall: 189.4 },
    { setting: "RPent No practice (K=0, empty memory)", dev: 16.7, ood: 38.9, gap: -22.2, dood: -25.0, at600: 27.3, wall: 204.3 },
    { setting: "RPent Multiple test-time retries (3× rollouts, cumulative time)", dev: 66.7, ood: 75.0, gap: -8.3, dood: 11.1, at600: 47.6, wall: 330.6 }
  ],

  tasks: [
    { num: 1, code: "S01", name: "Lamp on Book", arm: "single", domain: "Articulated Mechanisms", layouts: 21, img: "assets/studio/task__H01_lamp_on_book.jpg", desc: "Aim the desk lamp so its light falls on the open book." },
    { num: 2, code: "S02", name: "Unfold Basket", arm: "single", domain: "Articulated Mechanisms", layouts: 21, img: "assets/studio/task__H03_unfold_basket.jpg", desc: "Unfold the basket walls and clear the inside for storage." },
    { num: 3, code: "S03", name: "Child Safety Sorting", arm: "single", domain: "Semantic Sorting", layouts: 21, img: "assets/studio/task__H04_child_safety.jpg", desc: "Put hazardous items in the carton and close its flaps in sequence." },
    { num: 4, code: "S04", name: "Laptop Workspace", arm: "single", domain: "Spatial & Photo Align", layouts: 21, img: "assets/studio/task__H05_laptop_space.jpg", desc: "Move the laptop to free up space while keeping the screen facing the user." },
    { num: 5, code: "S05", name: "Restore Goal Photo", arm: "single", domain: "Spatial & Photo Align", layouts: 21, img: "assets/studio/task__H06_restore_photo.jpg", desc: "Match the position and orientation of the objects in the reference photo." },
    { num: 6, code: "S06", name: "Pencils by Card", arm: "single", domain: "Semantic Sorting", layouts: 21, img: "assets/studio/task__H07_pencils_by_card.jpg", desc: "Arrange the pencils in the color order shown on the card." },
    { num: 7, code: "S07", name: "Shelf Book Insert", arm: "single", domain: "Spatial & Photo Align", layouts: 10, img: "assets/studio/task__H11_shelf_book_insert.jpg", desc: "Slide the book upright into a narrow shelf opening." },
    { num: 8, code: "S08", name: "Detour Board Push", arm: "single", domain: "Detour & Occlusion", layouts: 7, img: "assets/studio/task__H15_detour_board_push.jpg", desc: "Push the object around the barriers on the board." },
    { num: 9, code: "S09", name: "Unstack & Uncover", arm: "single", domain: "Detour & Occlusion", layouts: 10, img: "assets/studio/task__H17_unstack_uncover.jpg", desc: "Remove the cup and lid to uncover the apple, then move it to the marked mat." },
    { num: 10, code: "S10", name: "Breadbox Storage", arm: "single", domain: "Articulated Mechanisms", layouts: 21, img: "assets/studio/task__H21_breadbox_store.jpg", desc: "Lift the lid, put the apple inside the breadbox and close it." },
    { num: 11, code: "S11", name: "Cutlery Alignment", arm: "single", domain: "Spatial & Photo Align", layouts: 21, img: "assets/studio/task__H22_cutlery_align.jpg", desc: "Place the utensils on either side of the plate and align them with the placemat." },
    { num: 12, code: "S12", name: "Graduated Dish Stack", arm: "single", domain: "Spatial & Photo Align", layouts: 10, img: "assets/studio/task__H23_graduated_dish_stack.jpg", desc: "Stack the dishes by size, keeping them centered and upright." },
    { num: 13, code: "S13", name: "Trash Bin Disposal", arm: "single", domain: "Semantic Sorting", layouts: 21, img: "assets/studio/task__H26_trash_bin_dispose.jpg", desc: "Open the swing lid and put the discarded item in the bin." },
    { num: 14, code: "S14", name: "Multi-Drawer Sorting", arm: "single", domain: "Semantic Sorting", layouts: 21, img: "assets/studio/task__H27_multi_drawer_sort.jpg", desc: "Sort the items by category into separate drawers." },
    { num: 15, code: "S15", name: "Toolbox Unlatch", arm: "single", domain: "Articulated Mechanisms", layouts: 21, img: "assets/studio/task__H28_toolbox_unlatch_open.jpg", desc: "Release the latches in order and open the toolbox lid." },
    { num: 16, code: "D01", name: "Notebook from Stack", arm: "dual", domain: "Compliant & Force Control", layouts: 21, img: "assets/studio/task__D2_notebook_from_stack.jpg", desc: "Hold the stack steady while sliding the bottom notebook out." },
    { num: 17, code: "D02", name: "Spring Drawer Hold", arm: "dual", domain: "Compliant & Force Control", layouts: 21, img: "assets/studio/task__D3_spring_drawer.jpg", desc: "Hold the spring-loaded drawer open while placing an item inside." },
    { num: 18, code: "D03", name: "Double-Door Cabinet", arm: "dual", domain: "Articulated Mechanisms", layouts: 21, img: "assets/studio/task__D23_double_door_cabinet.jpg", desc: "Open both doors, put the apple in the cabinet and close the doors." },
    { num: 19, code: "D04", name: "Sliding-Door Cabinet", arm: "dual", domain: "Articulated Mechanisms", layouts: 21, img: "assets/studio/task__D24_sliding_door_cabinet.jpg", desc: "Slide the cabinet door aside and retrieve the target object." },
    { num: 20, code: "D05", name: "Bimanual Tray Carry", arm: "dual", domain: "Bimanual Transport", layouts: 21, img: "assets/studio/task__D25_bimanual_tray_carry.jpg", desc: "Keep the loaded serving tray level while lifting it over the divider." },
    { num: 21, code: "D06", name: "Sleeve Slide Extract", arm: "dual", domain: "Compliant & Force Control", layouts: 13, img: "assets/studio/task__D26_bimanual_sleeve_slide.jpg", desc: "Hold the outer sleeve steady and slide the contents out." },
    { num: 22, code: "D07", name: "Carton Unpack", arm: "dual", domain: "Bimanual Transport", layouts: 7, img: "assets/studio/task__D27_bimanual_carton_unpack.jpg", desc: "Hold the carton flaps back while removing the item inside." },
    { num: 23, code: "D08", name: "Bimanual Handover", arm: "dual", domain: "Bimanual Transport", layouts: 21, img: "assets/studio/task__D28_bimanual_handover.jpg", desc: "Pass the marker from the left gripper to the right and place it on the dish." },
    { num: 24, code: "D09", name: "Coaster Swap", arm: "dual", domain: "Detour & Occlusion", layouts: 21, img: "assets/studio/task__D29_bimanual_swap_coasters.jpg", desc: "Exchange the mug and pitcher between coasters without letting them touch." },
    { num: 25, code: "D10", name: "Laptop Stabilize Open", arm: "dual", domain: "Compliant & Force Control", layouts: 21, img: "assets/studio/task__D30_laptop_stabilize_open.jpg", desc: "Keep the laptop base still while lifting the screen." },
    { num: 26, code: "D11", name: "Drawer Kit Packing", arm: "dual", domain: "Compliant & Force Control", layouts: 21, img: "assets/studio/task__D31_drawer_kit_bimanual.jpg", desc: "Hold the drawer steady and pack the kit inside." },
    { num: 27, code: "D12", name: "Pitcher Pour", arm: "dual", domain: "Bimanual Transport", layouts: 10, img: "assets/studio/task__D32_bimanual_pitcher_pour.jpg", desc: "Steady the cup with one arm and pour from the pitcher with the other." },
    { num: 28, code: "D13", name: "Sweep into Dustpan", arm: "dual", domain: "Detour & Occlusion", layouts: 10, img: "assets/studio/task__D33_bimanual_sweep_dustpan.jpg", desc: "Hold the dustpan flat against the table and sweep the debris into it." },
    { num: 29, code: "D14", name: "Dual-Bin Sorting", arm: "dual", domain: "Semantic Sorting", layouts: 21, img: "assets/studio/task__D34_bimanual_dual_sort.jpg", desc: "Use both arms to sort the items into the left and right bins by category." },
    { num: 30, code: "D15", name: "Long-Bar Reorient", arm: "dual", domain: "Bimanual Transport", layouts: 21, img: "assets/studio/task__D35_bimanual_bar_reorient.jpg", desc: "Grasp both ends of the bar and turn it to the target orientation." }
  ]
};
