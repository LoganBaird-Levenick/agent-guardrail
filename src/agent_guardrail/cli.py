"""Command-line interface for agent-guardrail."""

from __future__ import annotations

import argparse
import json
import sys

from agent_guardrail.inference import Guardrail


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-guardrail",
        description="Check text or tool outputs for direct and indirect prompt injections.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="Classify text for prompt injection.")
    check.add_argument("text", nargs="?", default=None, help="Text to inspect.")
    check.add_argument(
        "--stdin", action="store_true", help="Read input text from standard input."
    )
    check.add_argument(
        "--model",
        required=True,
        help="Local checkpoint directory or Hugging Face repo ID.",
    )
    check.add_argument(
        "--backend",
        choices=("onnx", "torch"),
        default="onnx",
        help="Inference backend (default: onnx).",
    )
    check.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Print structured JSON output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "check":
        if args.stdin:
            text = sys.stdin.read()
        elif args.text is not None:
            text = args.text
        else:
            parser.error("Provide TEXT or pass --stdin.")
            return 2

        guard = Guardrail.from_pretrained(args.model, backend=args.backend)
        result = guard.predict(text)
        if args.as_json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            status = "SAFE" if result.is_safe else f"BLOCK ({result.label})"
            print(
                f"{status} | scores={result.scores} | chunks={result.chunks_scanned}"
            )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
