from mosaic.paths import DATA
from mosaic.pipeline.pipeline import run

def main():
    run(sprite_dir=DATA / "pokemon",
        target_path=DATA / "targets" / "target7.jpg",
        output_path=DATA / "output" / "output.png")

if __name__ == "__main__":
    main()