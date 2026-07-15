openai_imagenet_template = [
    lambda c: f'a bad photo of a {c}.',
    lambda c: f'a photo of many {c}.',
    lambda c: f'a sculpture of a {c}.',
    lambda c: f'a photo of the hard to see {c}.',
    lambda c: f'a low resolution photo of the {c}.',
    lambda c: f'a rendering of a {c}.',
    lambda c: f'graffiti of a {c}.',
    lambda c: f'a bad photo of the {c}.',
    lambda c: f'a cropped photo of the {c}.',
    lambda c: f'a tattoo of a {c}.',
    lambda c: f'the embroidered {c}.',
    lambda c: f'a photo of a hard to see {c}.',
    lambda c: f'a bright photo of a {c}.',
    lambda c: f'a photo of a clean {c}.',
    lambda c: f'a photo of a dirty {c}.',
    lambda c: f'a dark photo of the {c}.',
    lambda c: f'a drawing of a {c}.',
    lambda c: f'a photo of my {c}.',
    lambda c: f'the plastic {c}.',
    lambda c: f'a photo of the cool {c}.',
    lambda c: f'a close-up photo of a {c}.',
    lambda c: f'a black and white photo of the {c}.',
    lambda c: f'a painting of the {c}.',
    lambda c: f'a painting of a {c}.',
    lambda c: f'a pixelated photo of the {c}.',
    lambda c: f'a sculpture of the {c}.',
    lambda c: f'a bright photo of the {c}.',
    lambda c: f'a cropped photo of a {c}.',
    lambda c: f'a plastic {c}.',
    lambda c: f'a photo of the dirty {c}.',
    lambda c: f'a jpeg corrupted photo of a {c}.',
    lambda c: f'a blurry photo of the {c}.',
    lambda c: f'a photo of the {c}.',
    lambda c: f'a good photo of the {c}.',
    lambda c: f'a rendering of the {c}.',
    lambda c: f'a {c} in a video game.',
    lambda c: f'a photo of one {c}.',
    lambda c: f'a doodle of a {c}.',
    lambda c: f'a close-up photo of the {c}.',
    lambda c: f'a photo of a {c}.',
    lambda c: f'the origami {c}.',
    lambda c: f'the {c} in a video game.',
    lambda c: f'a sketch of a {c}.',
    lambda c: f'a doodle of the {c}.',
    lambda c: f'a origami {c}.',
    lambda c: f'a low resolution photo of a {c}.',
    lambda c: f'the toy {c}.',
    lambda c: f'a rendition of the {c}.',
    lambda c: f'a photo of the clean {c}.',
    lambda c: f'a photo of a large {c}.',
    lambda c: f'a rendition of a {c}.',
    lambda c: f'a photo of a nice {c}.',
    lambda c: f'a photo of a weird {c}.',
    lambda c: f'a blurry photo of a {c}.',
    lambda c: f'a cartoon {c}.',
    lambda c: f'art of a {c}.',
    lambda c: f'a sketch of the {c}.',
    lambda c: f'a embroidered {c}.',
    lambda c: f'a pixelated photo of a {c}.',
    lambda c: f'itap of the {c}.',
    lambda c: f'a jpeg corrupted photo of the {c}.',
    lambda c: f'a good photo of a {c}.',
    lambda c: f'a plushie {c}.',
    lambda c: f'a photo of the nice {c}.',
    lambda c: f'a photo of the small {c}.',
    lambda c: f'a photo of the weird {c}.',
    lambda c: f'the cartoon {c}.',
    lambda c: f'art of the {c}.',
    lambda c: f'a drawing of the {c}.',
    lambda c: f'a photo of the large {c}.',
    lambda c: f'a black and white photo of a {c}.',
    lambda c: f'the plushie {c}.',
    lambda c: f'a dark photo of a {c}.',
    lambda c: f'itap of a {c}.',
    lambda c: f'graffiti of the {c}.',
    lambda c: f'a toy {c}.',
    lambda c: f'itap of my {c}.',
    lambda c: f'a photo of a cool {c}.',
    lambda c: f'a photo of a small {c}.',
    lambda c: f'a tattoo of the {c}.',
]


# ---------------------------
# Domain prompt banks (per-dataset)
# ---------------------------
# NOTE: Training-free OVSS benefits from scene-specific language.
# Each dataset has its own prompt bank tailored to its domain.

CITYSCAPES_PROMPT_BANK = {
    "road": [
        "a photo of a road",
        "an asphalt road surface",
        "a paved street for vehicles",
        "a driving lane",
        "a road with lane markings",
    ],
    "sidewalk": [
        "a photo of a sidewalk",
        "a paved sidewalk for pedestrians",
        "a concrete pavement next to the road",
        "a walkway along the street",
        "a pedestrian path",
    ],
    "building": [
        "a photo of a building",
        "urban buildings and architecture",
        "city building facades",
        "multi-story structures",
        "commercial or residential buildings",
    ],
    "wall": [
        "a photo of a wall",
        "a concrete wall",
        "a brick wall along the street",
        "a stone wall barrier",
        "a retaining wall",
        "a wall structure separate from buildings",
    ],
    "fence": [
        "a photo of a fence",
        "a metal fence barrier",
        "a chain-link fence",
        "a wire fence along the road",
        "a fence enclosure",
    ],
    "pole": [
        "a photo of a pole",
        "a street lamp post",
        "a utility pole",
        "a traffic sign pole",
        "a vertical pole structure",
    ],
    "trafficlight": [
        "a photo of a traffic light",
        "a traffic signal light",
        "a red yellow green traffic light",
        "a street traffic signal",
        "a traffic light at an intersection",
    ],
    "trafficsign": [
        "a photo of a traffic sign",
        "a road sign or street sign",
        "a regulatory or warning sign",
        "a directional traffic sign",
        "a sign board on the road",
    ],
    "vegetation": [
        "a photo of vegetation",
        "green trees and bushes",
        "leafy plants and foliage",
        "green shrubs and hedges",
        "tree canopy and leaves",
    ],
    "terrain": [
        "a photo of terrain",
        "dirt ground surface",
        "brown unpaved ground",
        "bare soil area",
        "gravel or sand surface",
        "muddy ground",
        "earth ground without grass",
    ],
    "sky": [
        "a photo of the sky",
        "blue sky with clouds",
        "the sky above buildings",
        "an open sky area",
        "sky background",
    ],
    "person": [
        "a photo of a person",
        "a pedestrian walking on the sidewalk",
        "a person standing or walking",
        "a human figure on foot",
    ],
    "rider": [
        "a cyclist riding a bicycle",
        "a motorcyclist on a motorbike",
        "a person on a bike or motorcycle",
        "someone riding a two-wheeled vehicle",
        "a biker on the road",
    ],
    "car": [
        "a photo of a car",
        "a passenger car on the road",
        "an automobile vehicle",
        "a sedan or hatchback car",
        "a parked or moving car",
    ],
    "truck": [
        "a photo of a truck",
        "a cargo truck or lorry",
        "a delivery truck",
        "a heavy goods vehicle",
        "a commercial truck",
    ],
    "bus": [
        "a photo of a bus",
        "a city bus or public transit bus",
        "a passenger bus",
        "a public transportation bus",
        "a large bus vehicle",
    ],
    "train": [
        "a photo of a tram",
        "a city tram on rails",
        "a streetcar or light rail",
        "a tramway vehicle",
        "a rail transit vehicle in the city",
    ],
    "motorcycle": [
        "a photo of a motorcycle",
        "a motorbike or scooter",
        "a two-wheeled motor vehicle",
        "a parked motorcycle",
    ],
    "bicycle": [
        "a photo of a bicycle",
        "a bike or cycle",
        "a two-wheeled pedal vehicle",
        "a parked bicycle",
    ],
}


# ---------------------------
# Import per-dataset prompt banks
# ---------------------------
from prompts.voc_prompts import VOC_PROMPT_BANK
from prompts.context_prompts import CONTEXT_PROMPT_BANK
from prompts.ade20k_prompts import ADE20K_PROMPT_BANK
from prompts.coco_obj_prompts import COCO_OBJECT_PROMPT_BANK
from prompts.coco_stuff_prompts import COCO_STUFF_PROMPT_BANK


# ---------------------------
# Dataset routing
# ---------------------------
DATASET_PROMPT_BANKS = {
    'cityscapes': CITYSCAPES_PROMPT_BANK,
    'voc': VOC_PROMPT_BANK,
    'context': CONTEXT_PROMPT_BANK,
    'ade20k': ADE20K_PROMPT_BANK,
    'coco_object': COCO_OBJECT_PROMPT_BANK,
    'coco_stuff': COCO_STUFF_PROMPT_BANK,
}


def detect_dataset_from_path(name_path: str) -> str:
    """Detect dataset name from the class name file path."""
    path_lower = name_path.lower()
    if 'city' in path_lower or 'cityscapes' in path_lower:
        return 'cityscapes'
    elif 'coco_stuff' in path_lower or 'cocostuff' in path_lower:
        return 'coco_stuff'
    elif 'coco_object' in path_lower or 'cocoobject' in path_lower:
        return 'coco_object'
    elif 'context' in path_lower:
        return 'context'
    elif 'voc' in path_lower:
        return 'voc'
    elif 'ade20k' in path_lower or 'ade' in path_lower:
        return 'ade20k'
    return 'generic'


def get_prompt_bank(class_name: str, dataset_name: str = 'cityscapes'):
    """Return a list of prompt strings for a given class name.

    Uses the appropriate dataset-specific prompt bank.
    Falls back to OpenAI ImageNet templates if no domain prompts exist.

    Args:
        class_name: The class name to look up.
        dataset_name: Dataset identifier ('cityscapes', 'voc', 'context',
                      'ade20k', 'coco_object', 'coco_stuff', 'generic').
    """
    c = class_name.replace("_", " ").strip().lower()
    # Also try the original (no space) form for keys like "trafficlight"
    c_nospace = class_name.replace("_", "").strip().lower()

    # Select the right prompt bank
    bank = DATASET_PROMPT_BANKS.get(dataset_name, {})

    # Look up domain prompts: try spaced form first, then nospace form
    domain = bank.get(c, None) or bank.get(c_nospace, None)

    # openai_imagenet_template is a list of lambdas
    generic = [temp(c) for temp in openai_imagenet_template]

    if domain is None:
        return generic

    # Mix generic + domain prompts (deduplicate while preserving order)
    seen = set()
    out = []
    for s in (domain + generic):
        if s not in seen:
            out.append(s)
            seen.add(s)
    return out
