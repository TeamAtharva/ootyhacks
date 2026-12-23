"""Read an uploaded Parquet table with a size limit, so a small file cannot fill the memory."""
import pyarrow as pa
import pyarrow.parquet as pq

MAX_ROWS = 2_000_000
MAX_COLUMNS = 500
MAX_BYTES = 500_000_000  # uncompressed


def read_parquet(path, columns=None):
    """Return a DataFrame. Raises ValueError if the table is over a limit."""
    with pq.ParquetFile(path) as file:
        meta = file.metadata
        size = sum(meta.row_group(i).total_byte_size for i in range(meta.num_row_groups))
        if meta.num_rows > MAX_ROWS or meta.num_columns > MAX_COLUMNS or size > MAX_BYTES:
            raise ValueError("the parquet table is too large")
        # the footer can lie, so count again while reading
        batches, rows, total = [], 0, 0
        for batch in file.iter_batches(batch_size=10_000, columns=columns):
            rows, total = rows + batch.num_rows, total + batch.nbytes
            if rows > MAX_ROWS or total > MAX_BYTES:
                raise ValueError("the parquet table is too large")
            batches.append(batch)
        schema = batches[0].schema if batches else file.schema_arrow
    return pa.Table.from_batches(batches, schema=schema).to_pandas()
