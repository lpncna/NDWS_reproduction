import json
from pathlib import Path
from typing import Annotated

import typer


def main(
    files: Annotated[list[Path], typer.Argument()],
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("result.json"),
):
    all_records = []

    for file_path in files:
        with file_path.open("r", encoding="utf-8") as f:
            records = json.load(f)
        all_records.extend(records)

    all_records.sort(key=lambda r: r.get("auc_pr", 0.0), reverse=True)

    with out.open("w", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False, indent=2)

    print(f"\n{'Model':<28} {'AUC-PR':>8} {'Precision':>10} {'Recall':>8}")
    print("-" * 84)
    for r in all_records:
        print(
            f"{r.get('model', ''):<28} "
            f"{r.get('auc_pr', 0.0) * 100:>7.1f}% "
            f"{r.get('precision', 0.0) * 100:>9.1f}% "
            f"{r.get('recall', 0.0) * 100:>7.1f}%"
        )
    print(f"\nReport saved in: {out}")


if __name__ == "__main__":
    typer.run(main)
