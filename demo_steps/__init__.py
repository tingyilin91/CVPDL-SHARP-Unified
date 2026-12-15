"""SHARP_DEMO steps ported into the unified pipeline.

Core geometry lives in numpy-only modules so it can be unit-tested without a GPU:
  geometry      shared projection helpers (OpenCV camera: x right, y down, z forward)
  scene_parse   step 2: VLM + SAM scene layout, JSON parsing, geometric sanity checks
  shape_depth   step 3: ellipse / RANSAC-plane depth fix per surface + far-field layer
  camera_path   step 4: pivot-centred horizontal arc about the gravity axis (fixed +-12 deg)
  rubber_sheet  step 5: cut Gaussians stretched across depth discontinuities
  reveal        step 6: predict revealed back-layer pixels and outpaint margins
  canvas_inpaint step 7: whole-canvas completion (A outpaint / B object removed), seed pick
  layer_lift    step 8: revealed pixels take the depth of the surface behind, 1 Gaussian/pixel
Heavy models (Qwen, SAM 2.1, FLUX, GeoCalib, Depth Anything v2) sit behind small
interfaces in `models.py`; `layered_pipeline.py` wires everything to SHARP's Gaussians3D.
"""

# Point-source tags shared with the existing pipeline (0=G0, 1=FG Stage 1, 2=BG recursive Stage 2)
TAG_G0 = 0
TAG_FG = 1
TAG_BG_RECURSIVE = 2
TAG_GENERATED = 3
TAG_FAR_FIELD = 4
