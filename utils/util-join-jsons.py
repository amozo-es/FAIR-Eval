# python merge_json_lists.py folderA folderB -o output -r --pretty

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

def read_json_list(path: Path) -> List:
    """Reads a JSON file and returns its content ensuring it is a list."""
    try:
        with path.open("r", encoding="utf-8") as f:
            content = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in '{path}': {e}") from e
    except OSError as e:
        raise OSError(f"Could not read '{path}': {e}") from e

    if not isinstance(content, list):
        raise ValueError(f"Expected a list in '{path}', but found {type(content).__name__}")
    return content


def collect_json_files(
    folders: List[Path],
    recursive: bool = False
) -> Dict[str, List[Path]]:
    """
    Returns a dictionary: file_name.json -> [paths in order of entry]
    Note: collision is based on the file name (basename).
    """
    mapping: Dict[str, List[Path]] = {}
    patterns = ["*.json"]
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
    output_folder: Path,
    pretty: bool = False
) -> Tuple[int, List[str]]:
    """
    Merges lists by file name and saves to output_folder.
    Returns: (num_files_saved, [errors]).
    """
    output_folder.mkdir(parents=True, exist_ok=True)
    errors: List[str] = []
    saved = 0

    for name, paths in mapping.items():
        merged: List = []
        for path in paths:
            try:
                lst = read_json_list(path)
                merged.extend(lst)
            except Exception as e:
                errors.append(str(e))
        # If there were errors on all paths, skip saving
        if not merged and len(errors) > 0 and all(str(path) in " ".join(errors) for path in paths):
            continue

        destination = output_folder / name
        try:
            with destination.open("w", encoding="utf-8") as f:
                if pretty:
                    json.dump(merged, f, ensure_ascii=False, indent=2)
                    f.write("\n")
                else:
                    json.dump(merged, f, ensure_ascii=False, separators=(",", ":"))
            saved += 1
        except OSError as e:
            errors.append(f"Could not write '{destination}': {e}")

    return saved, errors


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merges JSON files (lists) with the same name coming from multiple folders. "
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
        help="Output folder where the merged JSONs will be written."
    )
    parser.add_argument(
        "-r", "--recursive",
        action="store_true",
        help="Searches for .json files recursively in subfolders."
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Formatted output (indented)."
    )
    args = parser.parse_args(argv)

    return args


def main(argv: List[str]) -> int:
    args = parse_args(argv)

    folders = [Path(p).resolve() for p in args.input_folders]
    output_folder = Path(args.output).resolve()

    try:
        mapping = collect_json_files(folders, recursive=args.recursive)
    except Exception as e:
        print(f"Error collecting files: {e}", file=sys.stderr)
        return 2

    if not mapping:
        print("No .json files were found in the specified folders.", file=sys.stderr)
        return 1

    saved, errors = merge_and_save(mapping, output_folder, pretty=args.pretty)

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

