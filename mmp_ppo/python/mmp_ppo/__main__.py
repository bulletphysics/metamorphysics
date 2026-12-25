"""CLI introspection entrypoint (`python -m mmp_ppo --describe`) for researchers & coding agents."""
import argparse
import json
from . import describe


def main():
    p = argparse.ArgumentParser(prog="mmp_ppo", description="Unified plain-CUDA PPO (Bullet 4 / Metamorphysics)")
    p.add_argument("--describe", action="store_true", help="Print JSON capability & build summary")
    args = p.parse_args()
    if args.describe or True:
        print(json.dumps(describe(), indent=2))


if __name__ == "__main__":
    main()
