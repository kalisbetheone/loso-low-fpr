"""Extract the IPv6 flows of LSPR23 (ls23pr_flows.zip, 10.6 GB unpacked) as text columns, without unpacking the file.

    python -m tools.ext_lspr6 [data/ext/lspr23/ls23pr_flows.zip data/ext/lspr23/ipv6.parquet]
"""
import sys
import zipfile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

DROP = ["Flow ID", "SigID revision", "Category", "Severity", "Anomaly_event", "Segment_src", "Segment_dst", "Expoid_src", "Expoid_dst", "mTimestampLast"]


def main(src="data/ext/lspr23/ls23pr_flows.zip", out="data/ext/lspr23/ipv6.parquet"):
    with zipfile.ZipFile(src).open("ls23pr_v1.csv") as f:
        cols = [h for h in f.readline().decode().strip().split(",") if h not in DROP]
    r = pcsv.open_csv(zipfile.ZipFile(src).open("ls23pr_v1.csv"), read_options=pcsv.ReadOptions(block_size=1 << 26),
                      convert_options=pcsv.ConvertOptions(include_columns=cols, column_types={h: pa.string() for h in cols}))
    t = pa.Table.from_batches([b.filter(pc.match_substring(b["SrcIP"], ":")) for b in r])
    pq.write_table(t, out, compression="zstd")
    print(len(t), "IPv6 rows")


if __name__ == "__main__":
    main(*sys.argv[1:])
