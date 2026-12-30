# spritemosaic

## Overview
> The project does not have a GUI or a command line interface yet. Settings are changed in the code, and runs are started from `main.py`.

**spritemosaic** recreates a target image out of smaller sprites and images. Each sprite can be placed at any position, size and rotation, and sprites overlap, so the picture is built iteratively.

It is an extension of [shapemosaic](https://github.com/Teppi-txt/shapemosaic), which did the same with plain polygons. This version is written in Python and relies on NumPy + OpenCV for the core stack and Numba for multithreading and performance.

## Background
**shapemosaic**, the previous iteration of this project, used the same general algorithm to recreate images with generic shapes rather than sprites. This project uses similar ideas from **shapemosaic** such as scanning over bounding boxes, scoring by improvement and difference masks to weight placements.

## Features
- Generate [renders](#example-renders) from sprites drawn with free position, scale and rotation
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
### Runtime
- Scoring functions uses Numba's machine code precompilation and multi-threading
- Evaluation is only computed over bounding boxes, and uses a simplified square bounding box compared to** shapemosaic**
- Sprites with similar average color are split into precomputed color buckets to speed up sprite selection
- Region colors come from a summed-area table, which allows constant time average color lookup
- Sprite directories are converted into an atlas and cached on disk, which prevents a second load on repeated runs with the same directory
- The target image and canvas are downscaled during search

### Output quality:
- Random positions are biased towards areas with more error
- Error computation penalizes wrong hues more than wrong brightness, which better mimics how people percieve images
- The search target is sharpened to keep edges between similar colors
- The error function uses bilinear sampling, which gives smooth edges and matches how sprites are drawn
- Chosen sprites are drawn at full detail onto an upscaled canvas

## Planned
- Command line interface
- Saving renders as a custom file to re-render a run at any size
- Better balance of detail between busy and flat areas
- Bias sprite rotations towards edges in the image
- Pre-shrunk sprite copies for better anti aliasing
- GPU scoring

## Example renders

<p align="center">
  <img width="400" alt="Target image" src="https://github.com/user-attachments/assets/91a80bd3-d569-4a13-9e20-2fee364bd079" />
  <img width="400" alt="Sprite mosaic of the target" src="https://github.com/user-attachments/assets/846044b6-ffbf-4153-93cc-b0b185e112fd" />
    <br />
  Rendered using the <a href="https://github.com/PokeAPI/sprites">PokeAPI</a> sprite set, original artwork by <a href="https://kat-tsai.com/">Kat Tsai</a>
</p>

<p align="center">
  <img width="400" alt="Target image" src="https://github.com/user-attachments/assets/05c72127-0494-4fd5-bfc8-1d26732c1816" />
  <img width="400" alt="Sprite mosaic of the target" src="https://github.com/user-attachments/assets/71c8b550-8c46-46f8-8650-5787f4915034" />
    <br />
    <br />
<img width="400" alt="Target image" src="https://github.com/user-attachments/assets/15973250-b04a-4098-b895-a770e1c8ac68" />
  <img width="400" alt="Sprite mosaic of the target" src="https://github.com/user-attachments/assets/51f59c56-dbdd-4df8-854e-6fa76dff276f" />
    <br />
  Rendered using the Celeste sprite set, original artworks by <a href="https://www.instagram.com/fengzhan_yun/">Mina FZ</a> and <a href="https://www.instagram.com/p/C9FfCKXpLVN/">@mrn0093</a>
</p>

## Video Renders

https://github.com/user-attachments/assets/8ec4b564-cea5-4cf5-99eb-94064dd0079f

<p align="center">
  <sub>Timelapse rendered using the video renderer</sub>
</p>

## Additional Tools
Included in the /tools directory are two python scripts which help with preparing sprites for use with the program. 

- **split_sprites.py** recursively seperates sprite sheets commonly used in games by transparency, separating the individual sprites into their own files.
- **delete_small_sprites.py** recursively deletes all sprites with one dimension under the specified argument, used to remove small particle-like sprites which are generally not recognisable in a render.
