import sys

from poethepoet.app import PoeThePoet

from themis.meta.constants import ROOT_PATH


def main() -> None:
    app = PoeThePoet(cwd=ROOT_PATH, program_name="themis")
    sys.exit(app(cli_args=sys.argv[1:]))


if __name__ == "__main__":
    main()
