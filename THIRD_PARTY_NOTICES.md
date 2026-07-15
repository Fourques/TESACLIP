# Third-party notices

TESACLIP builds on and adapts components from the following open-source
projects. Their original licenses continue to apply to the corresponding
portions of this repository.

## OpenAI CLIP

- Project: <https://github.com/openai/CLIP>
- License: MIT
- Local files: `clip/`

## NACLIP

- Project: <https://github.com/sinahmr/NACLIP>
- License: MIT
- TESACLIP reuses the training-free OVSS evaluation structure and modifies the
  CLIP attention path for its text-enhanced inference pipeline.

## Pixel-Adaptive Mask Refinement (PAMR)

- Project: <https://github.com/visinf/1-stage-wseg>
- License: Apache License 2.0 (see `LICENSES/Apache-2.0.txt`)
- Local file: `pamr.py`

Dataset annotations and pretrained model weights are not redistributed by
this repository. Users must obtain them from their original providers and
comply with the applicable terms.
