# python merge_jsonls.py folderA folderB -o output -r

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

def read_jsonl(path: Path) -> List[str]:
    """Reads a JSONL file and returns its lines as a list of strings."""
    try:
        with path.open("r", encoding="utf-8") as f:
            lines = []
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:  # Skip empty lines
                    continue
                # Validate that each line is valid JSON
                try:
                    json.loads(line)
                    lines.append(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON at line {line_num} of '{path}': {e}")
            return lines
    except OSError as e:
        raise OSError(f"Could not read '{path}': {e}") from e


def collect_jsonl_files(
    folders: List[Path],
    recursive: bool = False
) -> Dict[str, List[Path]]:
    """
    Returns a dictionary: file_name.jsonl -> [paths in order of entry]
    Note: collision is based on the file name (basename).
    """
    mapping: Dict[str, List[Path]] = {}
    patterns = ["*.jsonl"]
    for folder in folders:
        if not folder.is_dir():
            raise NotADirectoryError(f"'{folder}' is not a valid folder")
        iterator = folder.rglob if recursive else folder.glob
        for pattern in patterns:
            for path in iterator(pattern):
                if path.is_file():
                    key = path.name  # collision by file name
                    mapping.setdefault(key, []).append(path)
    return mapping


def merge_and_save(
    mapping: Dict[str, List[Path]],
    output_folder: Path
) -> Tuple[int, List[str]]:
    """
    Merges JSONL lines by file name and saves to output_folder.
    Returns: (num_files_saved, [errors]).
    """
    output_folder.mkdir(parents=True, exist_ok=True)
    errors: List[str] = []
    saved = 0

    for name, paths in mapping.items():
        merged: List[str] = []
        files_processed = 0
        
        for path in paths:
            try:
                lines = read_jsonl(path)
                merged.extend(lines)
                files_processed += 1
            except Exception as e:
                errors.append(str(e))
        
        # If no file was successfully processed, skip saving
        if files_processed == 0:
            continue

        destination = output_folder / name
        try:
            with destination.open("w", encoding="utf-8") as f:
                for line in merged:
                    f.write(line + "\n")
            saved += 1
        except OSError as e:
            errors.append(f"Could not write '{destination}': {e}")

    return saved, errors


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merges JSONL files with the same name coming from multiple folders. "
            "The result is saved in the output folder with the same file name."
        )
    )
    parser.add_argument(
        "input_folders",
        nargs="+",
        help="Paths of the input folders (minimum 2)."
    )
    parser.add_argument(
        "-o", "--output",
        required=True,
        help="Output folder where the merged JSONLs will be written."
    )
    parser.add_argument(
        "-r", "--recursive",
        action="store_true",
        help="Searches for .jsonl files recursively in subfolders."
    )
    args = parser.parse_args(argv)

    return args


def main(argv: List[str]) -> int:
    args = parse_args(argv)

    folders = [Path(p).resolve() for p in args.input_folders]
    output_folder = Path(args.output).resolve()

    try:
        mapping = collect_jsonl_files(folders, recursive=args.recursive)
    except Exception as e:
        print(f"Error collecting files: {e}", file=sys.stderr)
        return 2

    if not mapping:
        print("No .jsonl files were found in the specified folders.", file=sys.stderr)
        return 1

    saved, errors = merge_and_save(mapping, output_folder)

    print(f"Files written: {saved}")
    if errors:
        print("Some errors occurred:", file=sys.stderr)
        for e in errors:
            print(f" - {e}", file=sys.stderr)
        # Exit code 0 if something was saved; 1 if nothing was saved
        return 0 if saved > 0 else 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))