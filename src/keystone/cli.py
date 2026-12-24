"""Command line: `keystone train` and `keystone serve`."""

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="keystone", description="House price estimates")
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train", help="download data, compare models, save the best one")
    t.add_argument("--device", choices=["cuda", "cpu"], help="default: cuda when available")
    s = commands.add_parser("serve", help="start the web service")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    if args.command == "train":
        from keystone.experiment import run

        run(args.device)
    else:
        import uvicorn

        if not Path("models/keystone.joblib").exists():
            raise SystemExit("No trained model found. Run `keystone train` first.")
        uvicorn.run("keystone.service:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
