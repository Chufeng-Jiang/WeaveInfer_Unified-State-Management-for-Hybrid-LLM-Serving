"""Support python -m weaveinfer as well as the installed console entry point."""
from weaveinfer.serving.cli import main

if __name__ == "__main__":
    main()
