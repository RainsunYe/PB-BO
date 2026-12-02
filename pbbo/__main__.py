import sys

from .cli import main


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] not in {"search", "train", "evaluate", "-h", "--help"}:
        args = ["search", *args]
    main(args)
