from mosaic.paths import DATA
from mosaic.pipeline.pipeline import run

def main():
    run(sprite_dir=DATA / "hk",
        target_path=DATA / "targets" / "target17.jpg",
        output_path=DATA / "output" / "output.png")

if __name__ == "__main__":
    main()