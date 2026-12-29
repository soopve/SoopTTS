"""Explicitly download only the eight pinned Base files from the original publisher."""
import argparse
from prepare import FILES, REVISION, WEIGHTS, verify_file

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify existing files offline.")
    args = parser.parse_args()
    if not args.check_only:
        from huggingface_hub import snapshot_download
        snapshot_download("FireRedTeam/FireRedTTS3", revision=REVISION,
                          allow_patterns=list(FILES), local_dir=WEIGHTS)
    for name, target in FILES.items():
        verify_file(WEIGHTS / name, target)
    print("Verified eight Base assets against", REVISION)

if __name__ == "__main__":
    main()
