"""Held-out instruction wordings for G-Instr (dev) and G-All (all = obj + task) across all 30 tasks.

Levels:
  I1  rephrase     same information, other words
  I2  implicit     only the purpose, no steps; used only where common sense fixes the goal uniquely
  I3  re-refer     objects named by function, attribute or relation instead of by name
  I4  Chinese

G-Instr uses the `dev` wordings below; G-All uses the `all` wordings below (which strictly match
each task's combined `variant="all"` = G-Obj objects + G-Task rule/goal!).
"""

# v5.0: English-only 3-level instruction shift (I1 rephrase, I2 implicit intent, I3 functional re-refer; Chinese I4 removed)
LEVELS = ("I1", "I2", "I3")

TEXT = {
    "H01_lamp_on_book": {
        "dev": {
            "I1": "Point the head of the desk lamp so that it shines onto the book.",
            "I2": "The lamp is on, but its light misses the book I want to read. Leave the book and the lamp's base where they are.",
            "I3": "Turn the head of the light standing on the table so it shines onto the open pages.",
        },
        "all": {
            "I1": "Aim the table fan so that its airflow points toward the seat marked by the dark strip near the front edge.",
            "I2": "I'm about to sit by the dark strip at the front edge of the desk and it's warm—get the breeze from the fan blowing my way.",
            "I3": "Turn the small oscillating appliance on the desk so it faces the narrow dark strip near the front edge.",
        },
    },
    "H04_child_safety": {
        "dev": {
            "I1": "My two-year-old niece is visiting soon. Pack away whatever on the table could hurt her into the cardboard box, shut all four flaps, and keep the harmless things out.",
            "I2": "A toddler is about to visit. Make this table safe for her; the cardboard box is for anything risky, and it should end up closed.",
            "I3": "A small child will be here shortly. Put the items a toddler could choke on, swallow or get hurt by into the carton and fold its four flaps shut; the other items stay out.",
        },
        "all": {
            "I1": "My two-year-old niece is visiting soon. Pack the unsafe items into the cardboard box and shut all four flaps, and gather the safe food items onto the tray.",
            "I2": "A toddler is about to visit. Sort the table for her: seal anything hazardous inside the closed cardboard box and place everything safe on the tray.",
            "I3": "A small child will be here shortly. Put the risky items into the carton and fold its four flaps closed, and move the harmless things onto the flat tray.",
        },
    },
    "H05_laptop_space": {
        "dev": {
            "I1": "Move all four clutter items off the light grey desk mat to the left side of the table, bring the closed laptop onto the desk mat, and open its screen lid.",
            "I2": "Get my workstation ready on the light grey desk mat: clear the clutter aside, place the closed laptop on the mat, and open the screen.",
            "I3": "Empty the light grey rectangular mat of the four loose desk items, position the closed portable computer onto the cleared mat, and raise its display open.",
        },
        "all": {
            "I1": "Close the open laptop lid flat on the light grey desk mat, slide the closed laptop off the mat to the right side of the table, and place all four desk items from the left side onto the cleared desk mat.",
            "I2": "I am done working at the desk—fold the open laptop shut, move it off the light grey desk mat to the right, and arrange all four items from the left onto the mat.",
            "I3": "Pack up the workstation: shut the open portable computer flat, shift it right off the light grey rectangular mat, and move the four loose desk items from the left onto the mat.",
        },
    },
    "H06_restore_photo": {
        "dev": {
            "I1": "Some things were moved since the photo was taken. Return them to their places in the photo, facing the same way, and don't disturb anything else.",
            "I2": "Someone bumped the desk after we took the reference shot—could you put just the shifted items back the way they looked in the photo without touching the rest?",
            "I3": "Make the table match the picture: the objects that are out of place go back to where and how they lie in the picture; the others stay untouched.",
        },
        "all": {
            "I1": "Return the displaced items—including the ones sitting on the wooden plate and on the cutting board—to their exact positions and orientations in the photo, leaving everything else alone.",
            "I2": "The desk got messy after that snapshot—please reset every shifted piece, including the ones resting on the wooden dish and cutting board, back to match the photo without disturbing the rest.",
            "I3": "Make the desk match the reference picture again: place each moved item back where it belongs, including the two that rest on the dish and the wooden board, without disturbing the rest.",
        },
    },
    "H07_pencils_by_card": {
        "dev": {
            "I1": "Take only the pencils in the colours shown on the card and line them up along the paper's top edge, ordered left to right as on the card, every one pointing away from you.",
            "I2": "I'm sketching with the palette on that little card—please lay just those matching pencils along the top edge of the sheet in the card's order, tips facing away.",
            "I3": "Take the coloured writing sticks whose colours appear on the small card and lay them along the far edge of the large sheet, in the card's left-to-right order, each pointing away from you.",
        },
        "all": {
            "I1": "Stack only the blocks matching the colours on the card on the grey mat, putting the leftmost card colour on the bottom and the rightmost on top.",
            "I2": "Using the colour sequence on the small card as a blueprint from bottom to top, build a tower of only those matching blocks on the grey mat.",
            "I3": "Build a vertical stack on the grey pad using the coloured cubes shown on the reference card, ordered bottom-to-top to match the card's left-to-right sequence.",
        },
    },
    "H08_cafe_tray_serve": {
        "dev": {
            "I1": "Set the coffee cup upright on the left side of the wooden board and the milk jug upright on the right side.",
            "I3": "Place the dark drinking cup on the left half of the flat serving board and the small creamer pitcher on its right half, both standing up.",
        },
        "all": {
            "I1": "Clear the wooden board by moving the cream mug upright onto the left blue mat and the apple upright onto the right grey mat.",
            "I3": "Take both items off the serving board: set the pale handled mug upright on the blue pad to the left and the red fruit upright on the grey pad to the right.",
        },
    },
    "H09_category_sort": {
        "dev": {
            "I1": "Group the edible items onto the red mat on the left, and move the office/medical items onto the blue mat on the right.",
            "I3": "Separate what you can eat onto the left red pad and put the non-food items onto the right blue pad.",
        },
        "all": {
            "I1": "Group the edible items onto the blue mat on the right, and move the stationery or medical items onto the red mat on the left.",
            "I3": "Reverse-sort the table: place everything edible onto the right blue pad and all non-food desk supplies onto the left red pad.",
        },
    },
    "H10_stack_tower": {
        "dev": {
            "I1": "Build a three-cube vertical stack on the center green pad with red at the bottom, blue in the middle, and orange on top.",
            "I3": "Stack the three coloured blocks on the central green mat from bottom to top: red, then blue, then orange.",
        },
        "all": {
            "I1": "Build two separate two-block towers: place the amber cube on top of the purple cube on the left green pad, and the teal cube on top of the pink cube on the right green pad.",
            "I3": "Create twin two-tier stacks on the two green mats: amber atop purple on the left, teal atop pink on the right.",
        },
    },
    "H11_plate_meal_serve": {
        "dev": {
            "I1": "Put both the apple and the muffin onto the plate, and stand the mug upright on the grey coaster to the right of the plate.",
            "I3": "Arrange the meal by setting both food items on the dish and placing the drinking mug upright on the grey pad to its right.",
        },
        "all": {
            "I1": "Put the apple and the sausage inside the bowl, and stand the coffee cup upright on the grey coaster to the left of the bowl.",
            "I3": "Place both food items inside the round bowl and set the dark drinking cup upright on the grey pad to the bowl's left.",
        },
    },
    "H12_bridge_arch": {
        "dev": {
            "I1": "Using ONLY the two taller wooden pillars (leave all three shorter wooden blocks untouched and keep the tall thin guard pillar behind the pad upright), stand one tall pillar on each dark mark and lay the long wooden beam across both.",
            "I3": "Build a monochrome wooden bridge on the grey pad with only the two taller supports (ignoring the three shorter blocks and protecting the rear guard pillar), spanning the long wooden bar across their tops.",
        },
        "all": {
            "I1": "Using ONLY the two taller slate pillars (leave all three shorter slate blocks untouched and keep the rear guard pillar upright), stand one tall pillar on each dark mark and stack the small slate cube atop the right pillar.",
            "I3": "Build a monochrome slate two-step staircase with only the two taller supports while leaving the three shorter blocks untouched and keeping the rear guard pillar standing.",
        },
    },
    "H13_peg_in_slot": {
        "dev": {
            "I1": "Without knocking over either tall wooden guard pillar, fit each of the three wooden blocks cleanly inside its size-matched grey U-slot (left=shortest, middle=medium, right=longest), aligned squarely with the slot walls.",
            "I3": "Keep both tall wooden guard pillars upright while matching all three identical-color wooden pegs by length into the three grey three-walled slots from shortest on the left to longest on the right.",
        },
        "all": {
            "I1": "Without knocking over either tall guard pillar, fit each of the three different-profile slate blocks (wide-square, narrow-medium, thick-long) cleanly inside its geometry-matched 90-degree rotated grey U-slot (left=thick-long, middle=narrow-medium, right=wide-square), aligned squarely with the slot walls.",
            "I3": "Keep both tall guard pillars standing while matching all three distinct-profile slate pegs into the three rotated grey three-walled holders from thick-long on the left to wide-square on the right.",
        },
    },
    "H14_size_order_lineup": {
        "dev": {
            "I1": "Without knocking over either guard pillar, line up all five wooden cubes left to right onto the five dark tick marks along the grey ruler bar, strictly ordered from smallest on the left to largest on the right.",
            "I3": "Keep both guard pillars standing while sorting the five identical-color wooden blocks in ascending size order from left to right on the five ticks of the grey measurement strip.",
        },
        "all": {
            "I1": "Without knocking over either guard pillar, line up all five upright slate rectangular towers left to right onto the five dark tick marks along the grey ruler bar, strictly ordered from tallest on the left to shortest on the right.",
            "I3": "Keep both guard pillars standing while sorting the five upright slate towers in descending height order from left to right on the five ticks of the grey strip.",
        },
    },
    "H15_detour_board_push": {
        "dev": {
            "I1": "Keep the wide wooden cutting board sliding flat on the table as you steer it around the dark center barrier and align it squarely onto the green pad on the right.",
            "I2": "The wide wooden board is too broad to lift—push it flat around the dark barrier and park it squarely on the right green pad.",
            "I3": "Without picking it up, guide the flat wooden kitchen board past the dark divider wall along the tabletop until it sits squarely on the right-hand green mat.",
        },
        "all": {
            "I1": "Push the wooden storage chest flat along the tabletop through the two-pillar corridor and park it squarely inside the center-back U-shaped docking bay.",
            "I2": "Slide the wooden chest flat between the two center pillars without lifting it and dock it straight inside the center-back U-shaped docking bay.",
            "I3": "Guide the heavy tabletop chest along the surface through the twin-pillar gate until it sits squarely inside the center-back U-shaped docking bay.",
        },
    },
    "H16_color_zone_matrix": {
        "dev": {
            "I1": "Place each everyday item on its assigned quadrant in the 2x2 grid: apple on red (TL), muffin on blue (TR), medicine box on yellow (BR), and eraser on green (BL).",
            "I3": "Sort the four tabletop objects into the four colored zones: fruit on top-left red, pastry on top-right blue, medicine on bottom-right yellow, eraser on bottom-left green.",
        },
        "all": {
            "I1": "Shift every everyday item one quadrant clockwise in the 2x2 grid: apple on blue (TR), sausage on yellow (BR), medicine box on green (BL), and empty medicine box on red (TL).",
            "I3": "Place each tabletop item one square clockwise from its standard quadrant (apple->blue, sausage->yellow, medicine->green, empty medicine box->red).",
        },
    },
    "H17_unstack_uncover": {
        "dev": {
            "I1": "Unstack the center tower step by step: set the coffee cup upright on the left blue coaster, place the wooden cover lid on the right grey mat, and move the uncovered apple onto the front green mat.",
            "I2": "There is an apple covered beneath that wooden lid with a coffee cup on top—move the cup upright to the left blue coaster, park the lid on the right grey mat, and serve the apple on the front green mat.",
            "I3": "Disassemble the three-layer stack from top to bottom: transfer the beverage cup upright to the left blue pad, move the flat wooden bridge lid to the right grey pad, and place the hidden red fruit on the front green pad.",
        },
        "all": {
            "I1": "Build the covered three-layer stack in the center bay: put the muffin inside the bay, lay the wooden cover lid squarely across the rails, and stand the cream mug upright on top of the lid.",
            "I2": "Pack everything neatly into a covered stack at the center bay: muffin underneath, wooden lid across the rails, and the cream mug standing upright on top.",
            "I3": "Assemble the vertical stack from bottom to top in the middle bay: place the baked pastry inside, rest the flat wooden cover on the rails, and set the pale handled mug upright atop the cover.",
        },
    },
    "H18_unstack_bottom_retrieve": {
        "dev": {
            "I1": "Unstack the left tower, move its bottom red cube onto the right green pad, and stack the orange cube back on top of the blue cube on the left pad.",
            "I3": "Extract the lowest red block from the three-tier stack on the left to the right green mat, leaving orange stacked atop blue on the left blue mat.",
        },
        "all": {
            "I1": "Rebuild the left three-block tower upside down on the right green pad: teal at the bottom, amber in the middle, and purple on top.",
            "I3": "Invert the stack from the left pad onto the right green mat so the top teal block becomes the base, amber stays in the middle, and the bottom purple block sits on top.",
        },
    },
    "H19_shelf_tier_organize": {
        "dev": {
            "I1": "Put both edible items on the raised wooden upper shelf and both desk/medicine items on the lower grey tier.",
            "I3": "Sort the tabletop onto the stepped organizer: food items go onto the elevated wooden ledge, non-food items onto the lower grey deck.",
        },
        "all": {
            "I1": "Put both food items on the lower grey tier and both stationery or medicine items on the elevated wooden upper tier.",
            "I3": "Sort onto the stepped organizer with reversed levels: edible items on the lower grey deck and desk/medicine supplies on the raised wooden ledge.",
        },
    },
    "H20_desk_tidy_bins": {
        "dev": {
            "I1": "Without knocking over the tall wooden pillar or shifting the baskets, place the apple into the red-striped basket, the eraser into the blue-striped basket, and stand the coffee cup upright tightly centered on the grey coaster.",
            "I3": "Tidy the workspace while keeping the tall wooden pillar standing and baskets in place: drop the red fruit in the bin marked red, the board eraser in the bin marked blue, and center the dark cup upright on the grey pad.",
        },
        "all": {
            "I1": "Without knocking over the tall slate pillar or shifting the baskets, place the muffin into the blue-striped basket, the medicine box into the red-striped basket, and stand the cream mug upright tightly centered on the left grey coaster.",
            "I3": "Tidy the workspace while keeping the tall slate pillar upright and baskets in place: drop the baked pastry in the bin marked blue, the medicine pack in the bin marked red, and center the pale mug upright on the left grey pad.",
        },
    },
    "D2_notebook_from_stack": {
        "dev": {
            "I1": "Slide the lowest notebook out of the pile, and keep the rest of the pile standing.",
            "I2": "I need the notebook at the very bottom of that pile. Don't knock the others over.",
            "I3": "Pull the lowest of the stacked books out from under the others without toppling them.",
        },
        "all": {
            "I1": "Slide the cutting board out from under the pile of notebooks without toppling the stack, and leave the board on the grey mat.",
            "I2": "I need that wooden cutting board trapped under the notebook stack—please slip it out onto the grey mat without knocking the books over.",
            "I3": "Extract the flat wooden board from beneath the stacked notebooks while keeping the pile upright, then lay the board onto the grey pad.",
        },
    },
    "D3_spring_drawer": {
        "dev": {
            "I1": "Place the small item lying on the table in the drawer that is second from the top. That drawer springs shut the moment it is released.",
            "I2": "Please tuck that little tabletop item into the second drawer from the top—watch out, it snaps closed the second you let go.",
            "I3": "Put the little cube from the table into the drawer just below the top one. It pulls itself shut when released.",
        },
        "all": {
            "I1": "Hold open the spring-loaded lid of the toolbox, place the small everyday object from the table inside, and let the lid shut.",
            "I2": "That toolbox lid snaps shut on its own—please hold it up long enough to drop the small tabletop object inside, then let it close.",
            "I3": "Lift and hold the self-closing lid of the hard case so the other arm can drop the tabletop item inside, then release the lid.",
        },
    },
    "D6_bimanual_tray_serve": {
        "dev": {
            "I1": "With both arms, move the mug on the left onto the left half of the center board and the milk jug on the right onto the right half.",
            "I3": "Use the left hand to set the left-side cup onto the left of the middle board and the right hand to set the right-side pitcher onto its right.",
        },
        "all": {
            "I1": "Exchange the apple and the empty medicine box across the table using the central grey pad for handoff: left red-mat item goes to the right blue mat, right blue-mat item goes to the left red mat.",
            "I3": "Relay the left-side fruit onto the right blue pad and the right-side stationery box onto the left red pad via the middle transfer mat.",
        },
    },
    "D7_bimanual_bin_sort": {
        "dev": {
            "I1": "Use both arms (relaying through the center grey pad when needed) to place both apples in the left basket and both packaged boxes (eraser and medicine box) in the right basket.",
            "I3": "Collaborate with two arms to drop both apples into the left bin and both small boxes into the right bin.",
        },
        "all": {
            "I1": "Use both arms (relaying through the center grey pad when needed) to place both food items (apple and muffin) in the right basket and both medicine boxes in the left basket.",
            "I3": "Collaborate with two arms to drop the apple and muffin into the right bin and both medicine boxes into the left bin.",
        },
    },
    "D8_bimanual_tower_relay": {
        "dev": {
            "I1": "Use both arms together to build a tightly centered four-cube wooden tower on the center grey pad, strictly ordered from largest on the bottom to smallest on top.",
            "I3": "Collaborate across both arms to stack all four identical-color wooden cubes vertically on the central grey mat from widest base to smallest top block.",
        },
        "all": {
            "I1": "Use both arms together to build a tightly centered four-cube slate tower on the shifted center grey pad, strictly ordered from largest on the bottom to smallest on top.",
            "I3": "Collaborate across both arms to stack all four identical-color slate cubes vertically on the shifted central grey mat from widest base to smallest top block.",
        },
    },
    "D9_bimanual_block_swap": {
        "dev": {
            "I1": "Using both arms and the central relay pad without knocking over either tall guard pillar, swap all four wooden blocks across the table by shape so both wide flat blocks sit on the left dark mat and both tall narrow blocks sit on the right dark mat.",
            "I3": "Protect both tall wooden guard pillars while relaying the four identical-color wooden blocks across the middle pad by shape: wide flat blocks to the left mat, tall narrow blocks to the right mat.",
        },
        "all": {
            "I1": "Using both arms and the central relay pad without knocking over either tall guard pillar, pair the items across the table: place one tall item (coffee cup or tall wooden block) on top of one flat rectangular box (empty medicine box or eraser) on the left mat, and do the same on the right mat.",
            "I3": "Protect both tall guard pillars while relaying items across the middle pad to stack one tall object atop one flat box on each dark mat.",
        },
    },
    "D10_bimanual_bridge_build": {
        "dev": {
            "I1": "Using ONLY the two taller wooden pillars (leave both shorter wooden decoys untouched and keep the rear guard pillar upright), use both arms to stand one tall pillar on each dark mark and lay the long wooden beam straight across both.",
            "I3": "Collaboratively build a monochrome wooden bridge on the central grey pad using only the two taller supports while protecting the rear guard pillar and ignoring both shorter wooden blocks.",
        },
        "all": {
            "I1": "Using ONLY the two taller cylindrical slate pillars (leave both shorter cylindrical decoys untouched and keep the rear guard pillar upright), stand one tall cylinder on each dark mark, then stack the larger slate cylinder on the left pillar and the smaller slate cylinder on the right pillar.",
            "I3": "Collaboratively build twin two-cylinder monochrome slate towers using only the two taller cylindrical supports (protecting the rear guard pillar and ignoring shorter cylinders): larger cylinder atop left pillar, smaller cylinder atop right pillar.",
        },
    },
    "D11_bimanual_push_align": {
        "dev": {
            "I1": "Without lifting them or knocking over either tall wooden guard pillar, push the left wide wooden slab squarely forward onto the left green pad and push the right wide wooden slab squarely forward onto the right green pad.",
            "I3": "Use both arms to slide both identical-color wide wooden slabs straight ahead onto their respective left and right green mats with tight alignment while keeping both tall pillars upright.",
        },
        "all": {
            "I1": "Without lifting them or knocking over the tall slate guard pillar behind the pads, use both arms to push both wide slate slabs squarely inward onto the center-left and center-right green pads.",
            "I3": "Slide both identical-color wide slate slabs inward toward the middle of the table with tight alignment while keeping the rear tall slate pillar upright.",
        },
    },
    "D12_bimanual_meal_prep": {
        "dev": {
            "I1": "Use both arms to set the meal: place the apple and muffin on the central wooden plate, set the coffee cup upright on the left coaster, and the milk jug upright on the right coaster.",
            "I3": "Collaboratively plate both food items onto the middle wooden dish and stand the dark cup on the left grey pad and the creamer pitcher on the right grey pad.",
        },
        "all": {
            "I1": "Place the apple and sausage onto the central wooden board, and swap the two mugs across the table via the front grey relay pad so the cream mug stands upright on the right coaster and the other mug on the left coaster.",
            "I3": "Collaboratively plate both foods on the center board and relay-swap the two drinks so the pale mug ends upright on the right pad and the other mug upright on the left pad.",
        },
    },
    "D13_bimanual_shelf_sort": {
        "dev": {
            "I1": "Use both arms to put both red blocks on the raised wooden upper tier and both blue blocks on the lower grey tier of the central shelf.",
            "I3": "Collaboratively sort the four blocks onto the two-level center organizer: red blocks up on the elevated wooden ledge, blue blocks down on the lower grey deck.",
        },
        "all": {
            "I1": "Use both arms to put both amber blocks on the elevated wooden upper tier and both purple blocks on the lower grey tier of the central shelf.",
            "I3": "Collaboratively sort onto the stepped center organizer: amber blocks onto the upper wooden ledge and purple blocks onto the lower grey deck.",
        },
    },
    "D14_bimanual_peg_insert": {
        "dev": {
            "I1": "Use the left arm to fit the red block into the left red U-slot and the right arm to fit the blue block into the right blue U-slot.",
            "I3": "Insert each rectangular peg into its colour-matched three-walled holder on its side of the table using both arms.",
        },
        "all": {
            "I1": "Relay each block across the central grey pad to the opposite side and insert it cleanly into its matching 90-degree rotated U-slot (purple on left, amber on right).",
            "I3": "Pass the purple and amber rectangular pegs across the middle mat using both arms and fit each into its colour-matched rotated three-walled holder.",
        },
    },
    "D15_bimanual_size_pyramid": {
        "dev": {
            "I1": "Use both arms together to build a tightly centered four-block wooden pyramid on the central grey pad ordered strictly from largest on the bottom to smallest on top.",
            "I3": "Collaboratively stack all four identical-color wooden cubes on the center mat from widest base to smallest top block.",
        },
        "all": {
            "I1": "Use both arms and the central relay pad to transfer each side's slate blocks to the opposite pad and build two tightly centered two-block towers (larger block on the bottom, smaller on top on each pad).",
            "I3": "Relay the four identical-color slate blocks across the table to assemble twin two-tier size-ordered stacks on the opposite grey mats.",
        },
    },
    "H03_unfold_basket": {
        "dev": {
            "I1": "Raise all four collapsed walls of the folding basket upright and then pack the three food items inside.",
            "I2": "We need to pack up these three groceries—please pop all four sides of the collapsible basket upright and load the food in.",
            "I3": "Assemble the folded storage crate by standing all four hinged side walls up, then load the three groceries into it.",
        },
        "all": {
            "I1": "Fold all four upright walls of the collapsible basket down flat and leave the basket on the table.",
            "I2": "We're done with the storage crate for now—please collapse all four of its walls flat on the table so it stores neatly.",
            "I3": "Collapse all four hinged sides of the storage crate flat onto the tabletop.",
        },
    },
    "H11_shelf_book_insert": {
        "dev": {
            "I1": "Lift the brown hardcover book onto the elevated wooden desktop shelf and insert it into the left bay, then lift and insert the yellow book into the right bay under the shelf roof.",
            "I2": "Shelve the brown hardcover book in the left compartment and the yellow book in the right compartment of the raised wooden cubby.",
            "I3": "Raise and slide the brown volume into the left elevated bay and the yellow volume into the right elevated bay beneath the wooden shelf roof.",
        },
        "all": {
            "I1": "Pull both the purple notebook and the green notebook out from the elevated wooden desktop shelf and set them down on the front green mat.",
            "I2": "Unload the raised wooden cubby by bringing both notebooks out onto the front green mat.",
            "I3": "Extract the purple notebook and the green notebook from the elevated wooden compartments and rest both neatly on the front green pad.",
        },
    },
    "H21_breadbox_store": {
        "dev": {
            "I1": "Lift open the hinged bread box lid, stow the apple inside the box, and close the lid back down.",
            "I2": "Let's keep the apple fresh—could you tuck it inside the wooden bread box and shut the lid?",
            "I3": "Open the wooden bread box, put the red fruit inside, and shut the lid.",
        },
        "all": {
            "I1": "Leave the coffee cup untouched: lift open the hinged bread box lid, take the muffin out onto the left green mat, and close the lid shut.",
            "I2": "I'd like the muffin from inside the bread box served on the left green mat—just don't bump the coffee cup, and close the lid again afterward.",
            "I3": "Without nudging the cup, open the wooden bread box, extract the baked pastry onto the green serving pad on the left, and shut the lid.",
        },
    },
    "H22_cutlery_align": {
        "dev": {
            "I1": "Set the dining place setting around the center dinner plate: align the fork vertically along the left grey strip and the knife vertically along the right grey strip.",
            "I2": "We are setting the dinner table—place the fork straight up and down on the left strip and the knife straight up and down on the right strip beside the plate.",
            "I3": "Arrange the flatware flanking the white dish: position the dining fork vertically on the left grey guide and the table knife vertically on the right grey guide.",
        },
        "all": {
            "I1": "Set the dessert layout around the plate: lay the fork horizontally along the top grey strip above the plate, and stand the cream mug upright on the upper-right dark coaster.",
            "I2": "Prepare the dessert setting around the plate: put the fork horizontally on the top strip and place the cream mug upright on the upper-right coaster.",
            "I3": "Align the dining fork horizontally across the grey guide above the dish and set the pale handled mug upright on the top-right dark pad.",
        },
    },
    "H23_graduated_dish_stack": {
        "dev": {
            "I1": "Build a centered three-tier tableware stack on the large dinner plate: center the wooden serving tray aligned horizontally on the dinner plate, then stand the coffee cup upright on top of the tray.",
            "I2": "Save counter space by stacking the tableware from largest to smallest on the dinner plate—wooden tray aligned horizontally in the middle, coffee cup upright on top.",
            "I3": "Stack the pieces concentrically atop the white base plate with the flat wooden serving riser aligned horizontally in the middle and the dark drinking cup standing on top.",
        },
        "all": {
            "I1": "Un-stack the nested tableware tower onto the two grey drying mats while leaving the dinner plate in place: put the cream mug upright on the left mat and the blue serving tray aligned horizontally on the right mat.",
            "I2": "Separate the stacked tableware onto the drying mats without moving the bottom dinner plate—cream mug upright to the left mat, blue tray aligned horizontally to the right mat.",
            "I3": "Take the pale mug off upright onto the left grey pad and the blue serving riser aligned horizontally onto the right grey pad, leaving the large white base plate undisturbed.",
        },
    },
    "H24_medicine_triage": {
        "dev": {
            "I1": "Sort the care counter without moving the wooden block: place both medicine boxes on the left blue pad and both drinkware cups on the right green pad.",
            "I3": "Group the medicine boxes onto the blue left mat and the cups onto the green right mat, leaving the wooden block untouched.",
        },
        "all": {
            "I1": "Set out a single morning dose without touching the eraser or extra items: place exactly one medicine box and one drinkware cup onto the yellow center mat.",
            "I3": "Pack one medicine box plus one cup onto the central yellow dosing pad, leaving the rest and the eraser untouched.",
        },
    },
    "H25_marble_bowl_corral": {
        "dev": {
            "I1": "Gather all three round items (both apples and the muffin) safely inside the bowl without letting any roll off the desk.",
            "I3": "Pick up both apples and the muffin and drop all three cleanly inside the large bowl.",
        },
        "all": {
            "I1": "Put the apple and the muffin inside the large bowl, and place the sausage onto the plate on the right.",
            "I3": "Corral the apple and muffin into the big bowl while setting the sausage on the right-hand plate.",
        },
    },
    "D16_bimanual_gift_pack": {
        "dev": {
            "I1": "Use both arms without knocking over either tall rear pillar to pack the apple and eraser into the left bay and the muffin and medicine box into the right bay of the divided central gift crate.",
            "I3": "Collaborate across both arms to load the left items into the left compartment and right items into the right compartment of the center crate while keeping both rear guards upright.",
        },
        "all": {
            "I1": "Use both arms without knocking over either tall rear pillar to unpack the divided gift crate: place the coffee cup and wooden block on the left blue mat, and the cream mug and medicine box on the right green mat.",
            "I3": "Extract the left-bay items onto the left blue pad and the right-bay items onto the right green pad from the center crate without toppling either back guard.",
        },
    },
    "D18_bimanual_book_press": {
        "dev": {
            "I1": "Use both arms without shifting the open book in the middle: stand the tall wooden block upright on the left dark mark and the coffee cup upright on the right dark mark.",
            "I3": "Frame the central open book by placing the tall wooden block upright left and the dark cup upright right onto the dark marks without nudging the center book.",
        },
        "all": {
            "I1": "Without shifting the central cutting board, use both arms and the front relay pad to swap sides: place the milk jug upright on the right dark mark and the cream mug upright on the left dark mark.",
            "I3": "Relay the milk jug upright to the right mark and the pale mug upright to the left mark across the front grey pad while leaving the center board untouched.",
        },
    },
    "D19_bimanual_workshop_kit": {
        "dev": {
            "I1": "Use both arms without toppling the rear stand: place the small case and eraser on the left half of the grey repair mat, and the coffee cup and empty medicine box on the right half.",
            "I3": "Stage the left supplies onto the left side and the right tools onto the right side of the central workbench mat without knocking the back stand.",
        },
        "all": {
            "I1": "Use both arms and the central relay pad without toppling the rear stand: move both medicine boxes to the right green storage mat, and the milk jug and tall wooden block to the left blue storage mat.",
            "I3": "Without toppling the tall rear stand, cross-relay both medicine boxes onto the right green mat and the milk jug and tall wooden block onto the left blue mat across the center pad.",
        },
    },
    "D20_bimanual_corridor_handoff": {
        "dev": {
            "I1": "Keep all four corridor guard pillars standing while passing the apple from left to the right green mat and the muffin from right to the left blue mat through the center corridor.",
            "I3": "Relay the apple L->R and muffin R->L through the four-pillar guarded central corridor without knocking any pillar down.",
        },
        "all": {
            "I1": "Keep all four corridor guard pillars standing while relaying both the coffee cup and the tall wooden block from the left supply side through the central corridor onto the right green mat.",
            "I3": "Without knocking down any of the four corridor guard pillars, pass both the coffee cup and tall wooden block from left to right onto the right green pad.",
        },
    },
    "D21_bimanual_counterweight": {
        "dev": {
            "I1": "Use both arms to arrange a symmetric counterweight layout along the grey strip: put both apples on the two outer dark marks and the muffin and eraser on the two inner dark marks.",
            "I3": "Mirror-place the apples on the outer dark marks and the muffin and eraser on the inner dark marks along the marked grey strip.",
        },
        "all": {
            "I1": "Arrange an asymmetric counterweight layout along the grey strip with both arms: place the cream mug on the inner-left dark mark and both the muffin and eraser together on the far-right dark mark.",
            "I3": "Place the cream mug on the inner-left dark mark and both light items (muffin and eraser) together on the far-right dark mark along the grey strip.",
        },
    },
    "D22_bimanual_pallet_pack": {
        "dev": {
            "I1": "Collaborate with both arms to pack the empty medicine box, medicine box, eraser, and cream mug compactly inside the central wooden pallet.",
            "I3": "Fit all four differently-shaped items cleanly within the central wooden shipping pallet with no overhang.",
        },
        "all": {
            "I1": "Perform two-layer palletizing with both arms on the wooden pallet: place the eraser and empty medicine box on the base, then stack the apple on the eraser and the muffin on the empty medicine box.",
            "I3": "Build a two-tier pallet on the wooden base: eraser + empty medicine box below, apple stacked on eraser and muffin stacked on empty medicine box.",
        },
    },
    # ---- v5.0 Kept Classic Articulated Dual-Arm Tasks (D1, D4, D5) ----
    "D1_carton_take_out": {
        "dev": {
            "I1": "Remove the toy block from inside the open cardboard box, set it onto the blue mat, and fold all four box flaps shut.",
            "I2": "Unpack what's inside the shipping carton onto the blue mat and leave the empty box neatly closed.",
            "I3": "Take the wooden piece out of the corrugated container onto the blue pad, then close all four hinged top panels.",
        },
        "all": {
            "I1": "Place the medicine pack from the blue mat into the cardboard box and fold all four flaps closed.",
            "I2": "Pack the item sitting on the blue mat away inside the shipping carton and seal all four top flaps shut.",
            "I3": "Move the pharmaceutical packet off the blue pad into the open corrugated container, then close all four hinged flaps.",
        },
    },
    "D4_pack_and_latch": {
        "dev": {
            "I1": "Steady the container lid with one hand while snapping both side clasps firmly closed without shifting the lid.",
            "I2": "Seal the sterilising box securely by engaging both latches while keeping its lid seated in place.",
            "I3": "Press down on the top cover to keep it aligned and flip both side locking tabs shut.",
        },
        "all": {
            "I1": "Steady the rotated container lid with one hand and flip both side clasps open (past 40 degrees) without shifting the lid.",
            "I2": "Release both latches on the rotated sterilising box so it is ready to open, keeping the cover seated.",
            "I3": "Hold the top cover of the turned case in place and pry both hinged side locking tabs wide open.",
        },
    },
    "D5_fold_glasses": {
        "dev": {
            "I1": "Lift the eyeglasses by the bridge with one hand, fold both temple arms shut with the other, and lay them in the tray lenses up.",
            "I2": "Fold up the glasses neatly and put them away in the tray with the lenses facing upward.",
            "I3": "Hold the spectacles steady by the nose bridge, close both hinged side arms, and rest them face-up inside the shallow holder.",
        },
        "all": {
            "I1": "Take the folded eyeglasses out of the basket, unfold both temple arms wide open, and lay them on the grey mat.",
            "I2": "Get the glasses out of the basket and open them up so they are ready to wear on the grey mat.",
            "I3": "Retrieve the closed spectacles from the woven holder, swing both hinged side arms open, and set them onto the grey pad.",
        },
    },
    # ---- v5.0 New Boutique Single-Arm Tasks (H26..H28) ----
    "H26_trash_bin_dispose": {
        "dev": {
            "I1": "Flip open the hinged lid of the desktop trash bin, drop the used eraser inside, close the lid, and leave the fresh apple untouched.",
            "I2": "Throw the old eraser into the lidded trash bin and close the lid—leave my fresh apple alone.",
            "I3": "Lift the swing lid on the tabletop waste bin, discard the rubber stationery block inside, shut the lid, and do not disturb the fruit.",
        },
        "all": {
            "I1": "Flip open the hinged lid of the desktop trash bin, throw the empty medicine box inside, close the lid, and move the fresh muffin onto the green serving mat.",
            "I2": "Toss the empty box into the lidded trash bin, shut the lid, and serve the muffin onto the green mat.",
            "I3": "Raise the swing lid on the tabletop waste bin, dispose of the empty stationery carton inside, close the lid, and place the baked pastry on the green pad.",
        },
    },
    "H27_multi_drawer_sort": {
        "dev": {
            "I1": "Slide open the top drawer of the organizer cabinet, put the small apple inside, and push the drawer all the way shut.",
            "I2": "Tuck the small apple away in the highest drawer and close it neatly.",
            "I3": "Pull out the uppermost sliding compartment of the desktop organizer, store the fresh fruit inside, and push it closed.",
        },
        "all": {
            "I1": "Pull open the top drawer, take the eraser out onto the green desk mat, and push the drawer fully closed while leaving the mug alone.",
            "I2": "Get the eraser out of the highest drawer onto the green mat and shut the drawer without bumping the cup.",
            "I3": "Slide out the uppermost compartment of the organizer, retrieve the rubber stationery block onto the green pad, and close the drawer without touching the drinkware.",
        },
    },
    "H28_toolbox_unlatch_open": {
        "dev": {
            "I1": "Unfasten the front clasp on the hard toolbox, lift the lid open, place the eraser inside, and close the lid.",
            "I2": "Open up the latched toolbox, put the eraser away inside, and shut the lid.",
            "I3": "Flip open the hinged catch on the front of the rigid case, raise the top cover, stow the rubber block inside, and close the cover.",
        },
        "all": {
            "I1": "Unfasten the front clasp, open the lid, pack the medicine box inside, close the lid, snap the clasp shut, and move the muffin onto the green mat.",
            "I2": "Stow the medicine inside the latched toolbox, close and lock it back up, and set the pastry on the green mat.",
            "I3": "Flip the front locking tab open, lift the rigid case cover, pack the pharmaceutical packet inside, close and re-latch the case, then place the baked treat on the green pad.",
        },
    },
    # ---- v5.0 New Boutique Dual-Arm Tasks (D23..D32) ----
    "D23_double_door_cabinet": {
        "dev": {
            "I1": "Open both hinged doors of the tabletop cabinet with both arms, put the apple inside, and close both doors shut.",
            "I2": "Store the apple inside the twin-door cabinet and leave both doors neatly closed.",
            "I3": "Swing open the left and right panels of the small cupboard, place the red fruit into the interior, and shut both panels.",
        },
        "all": {
            "I1": "Swing open both doors of the cabinet, take the medicine box out onto the green mat, and close both doors shut.",
            "I2": "Get the medicine box out of the twin-door cabinet onto the green mat and shut both doors behind you.",
            "I3": "Open both hinged cupboard panels with left and right arms, retrieve the pharmaceutical box onto the green pad, and close both panels.",
        },
    },
    "D24_sliding_door_cabinet": {
        "dev": {
            "I1": "Place the apple onto the left blue mat with the left arm, then slide open the right cabinet door and take the green-lined mug out onto the right green mat with the right arm.",
            "I2": "Move the apple onto the left blue mat, slide open the right door, and pull the green-lined mug out onto the green mat.",
            "I3": "Relocate the red fruit onto the left blue pad with the left gripper, then push the right sliding panel open and extract the mug from the right bay onto the green pad with the right gripper.",
        },
        "all": {
            "I1": "Place the muffin onto the left blue mat with the left arm, then slide open the right cabinet door, store the yellow coffee cup from the right green mat inside the right bay, and slide the door closed.",
            "I2": "Put the muffin on the left blue mat, open the right sliding cabinet door to put away the yellow cup inside, and close the door shut.",
            "I3": "Set the baked pastry onto the left blue pad with the left gripper, open the right sliding panel, stow the yellow drinkware cup inside the compartment, and slide the panel closed.",
        },
    },
    "D25_bimanual_tray_carry": {
        "dev": {
            "I1": "Grasp both raised handles of the wooden serving tray with both arms, lift it level over the center divider barrier, and set it on the right green mat without spilling the cup or apple.",
            "I2": "Lift the loaded serving tray carefully with both hands up and over the middle barrier onto the right green mat so nothing spills.",
            "I3": "Hold the left and right side handles of the loaded tray, carry it horizontally above the center obstacle bar, and set it down intact on the right green pad.",
        },
        "all": {
            "I1": "Grasp both side handles of the tall lidded stockpot with both arms, lift it level over the center divider barrier onto the right green mat, and then lift its lid off and set it flat onto the blue coaster.",
            "I2": "Carry the lidded stockpot level over the middle barrier onto the right green mat using both hands, then remove the lid and place it flat on the blue coaster.",
            "I3": "Hold the left and right ear handles of the lidded pot with both grippers, carry it over the center obstacle onto the right green pad, and set the removed lid flat on the blue coaster.",
        },
    },
    "D26_bimanual_sleeve_slide": {
        "dev": {
            "I1": "Brace the unpinned desktop drawer organizer cabinet with the left arm so it stays in place while pulling its top drawer open with the right arm.",
            "I2": "Keep the free-sliding organizer cabinet steady with the left hand as the right hand pulls the upper drawer open.",
            "I3": "Stabilize the tabletop multi-drawer cabinet using the left gripper while sliding the top compartment open using the right gripper.",
        },
        "all": {
            "I1": "Brace the unpinned desktop drawer organizer cabinet with the left arm so it does not slide while pushing its open top drawer completely shut with the right arm.",
            "I2": "Keep the free-sliding organizer cabinet steady with the left hand as the right hand slides the open upper drawer all the way closed.",
            "I3": "Stabilize the tabletop multi-drawer cabinet using the left gripper while closing the open top drawer flush with the right gripper.",
        },
    },
    "D27_bimanual_carton_unpack": {
        "dev": {
            "I1": "Unfold both closed top flaps of the cardboard shipping box with both arms, then unpack the medicine box from inside onto the front green mat.",
            "I2": "Open up the closed flaps of the shipping box and take the medicine box out onto the front green mat.",
            "I3": "Peel open the left and right top panels of the corrugated parcel box and extract the pharmaceutical pack onto the front green pad.",
        },
        "all": {
            "I1": "Unfold the closed top flaps of the shipping carton, pack the coffee cup from the front green mat inside, and fold both top flaps shut.",
            "I2": "Open the shipping carton, pack the coffee cup from the green mat inside it, and close both top flaps back down.",
            "I3": "Open both top panels of the corrugated box, stow the beverage cup inside from the front green pad, and fold both top panels closed.",
        },
    },
    "D28_bimanual_handover": {
        "dev": {
            "I1": "Pick up the red marker on the far left with the left arm, pass it directly in mid-air to the right arm near the middle, and set it into the bowl on the far right.",
            "I2": "Hand the red marker from the left side across to the right arm and put it into the bowl on the right.",
            "I3": "Grasp the crimson writing pen on the far left using the left gripper, transfer it in mid-air to the right gripper, and drop it cleanly into the far-right dish.",
        },
        "all": {
            "I1": "Pick up the cream mug upright on the left with the left arm, pass it upright in mid-air over the tall center barrier to the right arm, and set it upright onto the right green coaster.",
            "I2": "Lift the cream mug on the left side, hand it cleanly over the center wall to the right arm without tipping it, and place it upright on the green coaster.",
            "I3": "Grasp the mug on the far left with the left gripper, transfer it upright above the dividing wall to the right gripper, and land it upright on the right-hand green pad.",
        },
    },
    "D29_bimanual_swap_coasters": {
        "dev": {
            "I1": "Swap the coffee cup on the left red coaster with the milk jug on the right blue coaster using both arms so both remain upright.",
            "I2": "Trade places between the cup on the left coaster and the milk jug on the right coaster without tipping either.",
            "I3": "Exchange the left-side beverage cup and right-side pouring vessel across the red and blue pads, keeping both standing upright.",
        },
        "all": {
            "I1": "Swap the mug on the left red coaster with the jar on the right blue coaster, and place the muffin onto the front green mat.",
            "I2": "Trade places between the mug and the jar on their coasters upright, and move the pastry onto the front green mat.",
            "I3": "Exchange the left drinkware mug and right container jar between the red and blue pads while moving the baked snack onto the front green pad.",
        },
    },
    "D30_laptop_stabilize_open": {
        "dev": {
            "I1": "Hold the front base of the closed laptop steady with one arm, open its screen upright toward you with the other arm, and place the mouse on the green mousepad to the right of the laptop.",
            "I2": "Set up my workstation: keep the closed laptop steady while you open the screen facing me, and set the mouse on the green mousepad on its right.",
            "I3": "Stabilize the portable computer base using the left gripper, lift the hinged display upright toward the front with the right gripper, and set the pointing device onto the right green pad.",
        },
        "all": {
            "I1": "Hold the front base of the open dark laptop steady with one arm, fold its screen flat with the other arm, and place the office mouse neatly on top of the closed lid.",
            "I2": "Pack up my desk: steady the dark laptop while closing the screen flat, then park the office mouse on top of the closed lid.",
            "I3": "Stabilize the dark computer chassis with the left gripper, close the display flat with the right gripper, and rest the pointing device centered on the closed cover.",
        },
    },
    "D31_drawer_kit_bimanual": {
        "dev": {
            "I1": "Pull open the wide top drawer, place the eraser from the left blue mat and the note block from the right green mat inside, and push the drawer closed.",
            "I2": "Open the wide top drawer with two hands, put both the eraser on the left and the note block on the right away inside, and shut the drawer.",
            "I3": "Slide out the wide uppermost compartment, stow both the rubber block from the left pad and the note block from the right pad inside, and flush-close the drawer.",
        },
        "all": {
            "I1": "Empty the open wide top drawer by moving the note block onto the left blue mat and the eraser onto the right green mat, then push the drawer closed.",
            "I2": "Take both items out of the wide top drawer—note block to the left blue mat, eraser to the right green mat—and push the drawer shut.",
            "I3": "From the open wide uppermost compartment, transfer the note block to the left blue pad and the rubber block to the right green pad, then flush-close the drawer.",
        },
    },
    "D32_bimanual_pitcher_pour": {
        "dev": {
            "I1": "Steady the ceramic bowl on the left with the left arm while lifting the pouring cup with the right arm, tilting it to pour both colored cubes into the bowl, and returning the cup upright to the blue coaster.",
            "I2": "Hold the left bowl steady, pour both colored cubes out of the cup into the bowl, and stand the empty cup back on its blue coaster.",
            "I3": "Brace the left ceramic dish using the left gripper while the right gripper raises the pouring cup, rotates it over the dish to empty both small blocks inside, and sets it upright on the blue pad.",
        },
        "all": {
            "I1": "Remove the lid from the left cooking pot onto the yellow mat with the left arm, pour both colored cubes from the pouring cup into the open pot with the right arm, return the cup upright to the blue coaster, and replace the lid onto the pot.",
            "I2": "Take the pot lid off onto the yellow mat, pour both colored cubes out of the cup into the pot, stand the cup back on the blue coaster, and close the lid back on top.",
            "I3": "Use the left gripper to park the pot lid on the yellow pad while the right gripper pours both small blocks from the cup into the open pot and returns the cup to the blue pad, then put the lid back on the pot.",
        },
    },
    "D33_bimanual_sweep_dustpan": {
        "dev": {
            "I1": "Hold the unpinned dustpan steady by its handle with the left arm, grasp the broom with the right arm, and sweep both colored debris balls cleanly into the dustpan.",
            "I2": "Keep the dustpan from sliding as you pick up the broom and sweep both debris balls inside.",
            "I3": "Stabilize the free-moving dustpan by its handle with the left gripper while using the handheld broom in the right gripper to gather both small balls into the dustpan.",
        },
        "all": {
            "I1": "Lift and hold the dustpan flush against the edge of the elevated wooden board with the left arm, grasp the broom with the right arm to sweep all three colored debris balls off the raised edge into the dustpan, and lower the dustpan back onto the table.",
            "I2": "Hold the dustpan up at the lip of the raised board with the left hand, sweep all three debris balls off the edge into the pan with the right-hand broom, and set the pan back down flat.",
            "I3": "Raise the dustpan to catch debris at the edge of the elevated platform using the left gripper while the right gripper sweeps all three small balls off the board into the pan, then return the pan gently to the tabletop.",
        },
    },
    "D34_bimanual_dual_sort": {
        "dev": {
            "I1": "Sort the items with both arms: put both food items (apple and muffin) on the left red mat and both desk/care items (eraser and medicine box) on the right blue mat.",
            "I2": "Group the snacks onto the red mat on the left and the desk/medicine supplies onto the blue mat on the right.",
            "I3": "Separate the edibles onto the left crimson pad and the stationery and medical packets onto the right blue pad using both grippers.",
        },
        "all": {
            "I1": "Assemble two balanced meal sets using both arms: place one food item (donut or bread) and one drink upright (cream mug or milk jug) onto the left yellow mat, and the remaining food item and drink upright onto the right green mat.",
            "I2": "Pair up two meal sets across categories instead of grouping alike items: put one pastry and one upright drink on the left yellow mat, and the other pastry and upright drink on the right green mat.",
            "I3": "Using both grippers, pair one baked food item with one upright beverage vessel on the left yellow pad and place the second food-and-drink pair upright on the right green pad.",
        },
    },
    "D35_bimanual_bar_reorient": {
        "dev": {
            "I1": "Use both arms pushing opposite ends of the wooden serving board to twist it 90 degrees from horizontal to vertical aligned on the green mat, without bumping the coffee cup.",
            "I2": "Rotate the horizontal serving board 90 degrees flat on the table along the vertical green mat using both hands together without touching the cup.",
            "I3": "Apply an opposing two-hand torque to rotate the flat wooden board 90 degrees onto the vertical green zone while leaving the beverage cup undisturbed.",
        },
        "all": {
            "I1": "Use both arms to rotate the dark serving board 90 degrees from vertical to horizontal on the green mat, then place the muffin centered on top without bumping the cream mug.",
            "I2": "Twist the vertical dark board sideways onto the horizontal green mat with both hands and serve the muffin on its center without disturbing the mug.",
            "I3": "Turn the dark rectangular board 90 degrees into horizontal alignment on the green zone with both grippers and set the baked pastry atop its middle without moving the pale mug.",
        },
    },
}

# G-Instr uses dev wording; G-All uses `all` wording (strictly matching variant="all" = G-Obj + G-Task!)
SUBSET_WORDING = {"G-Instr": "dev", "G-All": "all"}


def levels(task, wording):
    """Levels available for a task's wording set, in rotation order."""
    return [lv for lv in LEVELS if lv in TEXT.get(task, {}).get(wording, {})]


def instruction_for(subset, task, k):
    """(level, text) for the k-th layout of a (subset, scene, task) cell, or (None, None) for the task card."""
    wording = SUBSET_WORDING.get(subset)
    if wording is None:
        return None, None
    lv = levels(task, wording)
    if not lv:
        raise KeyError(f"no {wording} wordings for {task} (needed by {subset})")
    level = lv[k % len(lv)]
    return level, TEXT[task][wording][level]


if __name__ == "__main__":
    for t, d in TEXT.items():
        for w, lv in d.items():
            print(t, w, "".join(lv))
