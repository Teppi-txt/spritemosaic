# spritemosaic

## Overview
> The project does not have a GUI or a command line interface yet. Settings are changed in the code, and runs are started from `main.py`.

**spritemosaic** recreates a target image out of smaller sprites and images. Each sprite can be placed at any position, size and rotation, and sprites overlap, so the picture is built iteratively.

It is an extension of [shapemosaic](https://github.com/Teppi-txt/shapemosaic), which did the same with plain polygons. This version is written in Python and relies on NumPy + OpenCV for the core stack and Numba for multithreading and performance.

## Background
**shapemosaic**, the previous iteration of this project, used the same general algorithm to recreate images with generic shapes rather than sprites. This project uses similar ideas from **shapemosaic** such as scanning over bounding boxes, scoring by improvement and difference masks to weight placements.

## Features
- Sprite drawn with free position, scale and rotation
- Renders from the original sprite files at a higher resolution than the search
- Start a render from a pre-existing image
- Export render as video
- Live preview with error heatmap
- Sprite caching prevents mass loading of sprites, and detects when sprites are changed

## Getting started

Install the dependencies:

```
pip install numpy opencv-python numba
```

Put your files in the `data` folder:

```
data/
    sprites/    # sprite images, can be in nested folders
    targets/    # start path of target images
    output/     # results
```

Replace the paths in `main.py`, then run:

```
python main.py
```

## Usage tips
- Use sprites with transparent backgrounds, as opaque ones are rendered as full rectangles
- Sprites with less detail result in cleaner renders, since thin outlines/intricate details don't scale well
- Use sprite sets with a wide range of hues, since the program can't color shift any sprites
- Choose target images with clean color regions, and avoid gradients or thin details
- Choose target images where busy sections have distinct hues rather than similar hues

## How it works
1. Generate a difference map between the canvas and target to decide where to try new sprites.
2. Based on the difference map, generate random square regions of varying sizes and locations
3. For each region, choose a sprite and rotation. Sprites are weighted by the similarity between their average color and the average color of the region on the target.
4. Each sprite is scored by how much it would improve the image, prioritising hue over brightness.
5. The best candidates are kept and clones are created, which are shifted slightly in position, size and rotation.
6. The winner is chosen and drawn, which starts another search from step 1.

## Optimisations
*Coming soon.*

## Planned
- Command line interface
- Saving renders as a custom file to re-render a run at any size
- Better balance of detail between busy and flat areas
- Bias sprite rotations towards edges in the image
- Pre-shrunk sprite copies for better anti aliasing
- GPU scoring

## Example renders
<!--
<p align="center">
  <img width="475" alt="Target image" src="docs/images/target.png" />
  <img width="475" alt="Sprite mosaic of the target" src="docs/images/render.png" />
</p>
-->
*Coming soon.*

## Levels of detail

<!--
<p align="center">
  <img width="400" alt="250 sprites" src="docs/images/250.png" />
  <img width="400" alt="1000 sprites" src="docs/images/1000.png" />
  <img width="400" alt="2500 sprites" src="docs/images/2500.png" />
  <img width="400" alt="5000 sprites" src="docs/images/5000.png" />
</p>
-->
*Coming soon.*

## Additional Tools
Included in the /tools directory are two python scripts which help with preparing sprites for use with the program. 

- **split_sprites.py** recursively seperates sprite sheets commonly used in games by transparency, separating the individual sprites into their own files.
- **delete_small_sprites.py** recursively deletes all sprites with one dimension under the specified argument, used to remove small particle-like sprites which are generally not recognisable in a render.
