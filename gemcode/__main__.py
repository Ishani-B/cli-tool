# allows `python -m gemcode` to work the same as the `gemcode` console script
from gemcode.cli import app

if __name__ == "__main__":
    app()
