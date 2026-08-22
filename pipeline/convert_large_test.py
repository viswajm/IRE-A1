import argparse
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import polars as pl

def convert_mind_large_test(tsv_path: Path = Path("data/raw/mind/large_test/behaviors.tsv"),
                            out_parquet: Path = Path("data/raw/mind/large_test/behaviors.parquet")):
    if not tsv_path.exists():
        print(f"[INFO] {tsv_path} not found.")
        print("To submit to MIND leaderboard on Codabench, download MINDlarge_test.zip first:")
        print("  wget https://mind201910.blob.core.windows.net/mind/MINDlarge_test.zip (or HF)")
        print("Skipping large test conversion for now.")
        return False

    if out_parquet.exists() and out_parquet.stat().st_size > 0:
        print(f"[INFO] {out_parquet} already exists. Skipping conversion.")
        return True

    print(f"Converting {tsv_path} -> {out_parquet} in streaming batches...")
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    cols = ["impression_id", "user_id", "time", "history", "impressions"]
    reader = pl.read_csv_batched(
        str(tsv_path),
        separator="\t",
        has_header=False,
        new_columns=cols,
        batch_size=50000,
    )

    writer = None
    total_rows = 0

    while True:
        batches = reader.next_batches(1)
        if not batches:
            break
        batch_df = batches[0]
        total_rows += len(batch_df)
        table = batch_df.to_arrow()
        if writer is None:
            writer = pq.ParquetWriter(str(out_parquet), table.schema)
        writer.write_table(table)
        print(f"Processed {total_rows} rows...", end="\r")

    if writer:
        writer.close()
    print(f"\n[MIND] Successfully converted {total_rows} impressions to {out_parquet}")
    return True

def main():
    convert_mind_large_test()

if __name__ == "__main__":
    main()
