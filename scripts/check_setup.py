"""Check that your keys work:   python -m scripts.check_setup
Uses a temporary Hindsight bank (deleted afterwards), so the team's memory is never touched."""
import sys

from app import health

if __name__ == "__main__":
    print("RunMemory setup check\n")
    result = health.run(full="--quick" not in sys.argv)
    for s in result["steps"]:
        print(f"  {'✓' if s['ok'] else '✗'} {s['name']:<32} {s['detail']}  ({s['seconds']}s)")
    print("\nAll good. Run the app and demo away." if result["ok"] else
          "\nSomething needs fixing: read the ✗ lines above. Paste them to Claude if you're stuck.")
    sys.exit(0 if result["ok"] else 1)
