"""Read an uploaded Parquet table with a size limit, so a small file cannot fill the memory."""
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

MAX_ROWS = 2_000_000
MAX_COLUMNS = 100
MAX_BYTES = 500_000_000  # uncompressed
BATCH = 1_000


def _is_text(kind):
    return (pa.types.is_string(kind) or pa.types.is_large_string(kind)
            or pa.types.is_binary(kind) or pa.types.is_large_binary(kind))


def _is_plain(kind):
    """Numbers, true/false, timestamps and text only; other types can cost far more memory than they show."""
    return (pa.types.is_integer(kind) or pa.types.is_floating(kind) or pa.types.is_boolean(kind)
            or pa.types.is_timestamp(kind) or _is_text(kind)
            or (pa.types.is_dictionary(kind) and _is_text(kind.value_type)))


def read_parquet(path, columns=None):
    """Return a DataFrame. Raises ValueError if the table is over a limit or not flat."""
    with pq.ParquetFile(path) as file:
        meta, schema = file.metadata, file.schema_arrow
    if not all(_is_plain(f.type) for f in schema):
        raise ValueError("the parquet table must hold only numbers, true/false, times and text")
    size = sum(meta.row_group(i).total_byte_size for i in range(meta.num_row_groups))
    cells = meta.num_rows * meta.num_columns
    if meta.num_rows > MAX_ROWS or meta.num_columns > MAX_COLUMNS or size > MAX_BYTES or cells * 8 > MAX_BYTES:
        raise ValueError("the parquet table is too large")
    text = [f.name for f in schema if _is_text(f.type)]
    # text is read as a dictionary, so a repeated value is counted before it is copied out
    with pq.ParquetFile(path, read_dictionary=text) as file:
        batches, rows, total = [], 0, 0
        for batch in file.iter_batches(batch_size=BATCH, columns=columns):
            rows += batch.num_rows
            for column in batch.columns:
                if pa.types.is_dictionary(column.type):
                    lengths = pc.binary_length(column.dictionary).take(column.indices)
                    total += (pc.sum(lengths).as_py() or 0) + 60 * len(column) + column.dictionary.nbytes
                else:
                    total += column.nbytes
            if rows > MAX_ROWS or total > MAX_BYTES:
                raise ValueError("the parquet table is too large")
            batches.append(batch)
    if not batches:
        frame = schema.empty_table()
        return (frame.select(columns) if columns else frame).to_pandas()
    table = pa.Table.from_batches(batches)
    plain = pa.schema([schema.field(name) for name in table.column_names])
    return table.cast(plain).to_pandas()
