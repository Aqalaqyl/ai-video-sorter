"""Start the Video Sorter window."""

import logging


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from video_sorter.gui import run

    run()


if __name__ == "__main__":
    main()
