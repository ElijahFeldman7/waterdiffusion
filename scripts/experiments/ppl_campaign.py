"""Score completed independent campaign stages with one resident quality model."""
import argparse

from scripts.experiments.common import add_options, directory, load_frame, ppl, settings, splits
from scripts.experiments.quality import GRID
from scripts.experiments.scheduler import ARMS
from scripts.experiments.temperature import methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    args = parser.parse_args()
    settings(args)
    prompts = splits(args)
    paths = []
    for temp in args.temperature or (0.5, 0, 0.3, 0.7):
        pilot = directory(args, "temperature", "pilot", temp)
        load_frame(pilot, prompts["pilot"], methods(temp))
        paths.append(pilot)
        if temp in (0, 0.5):
            dev = directory(args, "quality", "dev", temp)
            load_frame(dev, prompts["dev"], GRID)
            paths.append(dev)
        if temp == 0.5:
            scheduler = directory(args, "scheduler", "pilot", temp)
            load_frame(scheduler, prompts["pilot"], ARMS)
            paths.append(scheduler)
    ppl(args, paths)


if __name__ == "__main__":
    main()
