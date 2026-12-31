NAMES = (
    "nose", "upper_jaw", "lower_jaw", "mouth_end_right", "mouth_end_left",
    "right_eye", "right_earbase", "right_earend", "right_antler_base", "right_antler_end",
    "left_eye", "left_earbase", "left_earend", "left_antler_base", "left_antler_end",
    "neck_base", "neck_end", "throat_base", "throat_end",
    "back_base", "back_end", "back_middle", "tail_base", "tail_end",
    "front_left_thai", "front_left_knee", "front_left_paw",
    "front_right_thai", "front_right_knee", "front_right_paw",
    "back_left_paw", "back_left_thai", "back_right_thai",
    "back_left_knee", "back_right_knee", "back_right_paw",
    "belly_bottom", "body_middle_right", "body_middle_left",
)
# SuperAnimal 3.0.2 project config has an empty skeleton. Define an explicit
# deterministic graph based on the official names, editable here as a single schema.
EDGES = (
    ("nose", "upper_jaw"), ("nose", "lower_jaw"),
    ("upper_jaw", "mouth_end_right"), ("upper_jaw", "mouth_end_left"),
    ("lower_jaw", "mouth_end_right"), ("lower_jaw", "mouth_end_left"),
    ("mouth_end_right", "right_eye"), ("mouth_end_left", "left_eye"),
    ("right_eye", "right_earbase"), ("left_eye", "left_earbase"),
    ("right_earbase", "right_earend"), ("left_earbase", "left_earend"),
    ("right_earbase", "right_antler_base"), ("left_earbase", "left_antler_base"),
    ("right_antler_base", "right_antler_end"), ("left_antler_base", "left_antler_end"),
    ("right_eye", "neck_base"), ("left_eye", "neck_base"),
    ("lower_jaw", "throat_base"), ("throat_base", "throat_end"),
    ("neck_base", "neck_end"), ("throat_end", "neck_end"),
    ("neck_end", "back_base"), ("back_base", "back_middle"), ("back_middle", "back_end"),
    ("back_end", "tail_base"), ("tail_base", "tail_end"),
    ("back_base", "front_left_thai"), ("back_base", "front_right_thai"),
    ("front_left_thai", "front_left_knee"), ("front_left_knee", "front_left_paw"),
    ("front_right_thai", "front_right_knee"), ("front_right_knee", "front_right_paw"),
    ("back_end", "back_left_thai"), ("back_end", "back_right_thai"),
    ("back_left_thai", "back_left_knee"), ("back_left_knee", "back_left_paw"),
    ("back_right_thai", "back_right_knee"), ("back_right_knee", "back_right_paw"),
    ("front_left_thai", "body_middle_left"), ("body_middle_left", "back_left_thai"),
    ("front_right_thai", "body_middle_right"), ("body_middle_right", "back_right_thai"),
    ("body_middle_left", "belly_bottom"), ("body_middle_right", "belly_bottom"),
)
# BGR colors, fixed by anatomical group and side.
def color(name):
    if "antler" in name: return (140,140,140)
    if name.startswith(("front_", "back_left_", "back_right_")):
        return (92,207,46) if "left_" in name else (100,80,245)
    if name.startswith(("neck_", "throat_")): return (240,123,165)
    if name.startswith(("tail_",)): return (40,175,245)
    if name.startswith(("back_", "belly_", "body_")): return (235,209,35)
    return (40,186,255)

