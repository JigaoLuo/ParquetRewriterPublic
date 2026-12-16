use arrow_array::{
    ArrayRef, BooleanArray, Decimal128Array, FixedSizeBinaryArray, Float32Array, Float64Array,
    Int32Array, Int64Array, RecordBatch, StringArray,
};
use arrow_schema::{Field, Schema};
use parquet::{
    arrow::{ArrowSchemaConverter, ArrowWriter},
    basic::Compression,
    file::properties::WriterProperties,
};
use parquet_column_grained_rewriter::{encode_column, Candidate, WRITE_BATCH_ROWS};
use std::sync::Arc;

const ROWS: usize = 150_000;

/// One column of every physical type the Arrow writer produces, with repeated,
/// sorted and null values. The decimal is written as INT32.
fn columns() -> Vec<(Field, ArrayRef)> {
    let ints = (0..ROWS as i64).map(|i| (i % 7 != 0).then_some(i * i % 1000));
    let arrays: Vec<(&str, ArrayRef)> = vec![
        ("bool", Arc::new(BooleanArray::from_iter((0..ROWS).map(|i| Some(i % 3 == 0))))),
        ("int32", Arc::new(Int32Array::from_iter(ints.clone().map(|v| v.map(|v| v as i32))))),
        ("int64", Arc::new(Int64Array::from_iter((0..ROWS as i64).map(|i| Some(i * 3))))),
        ("float", Arc::new(Float32Array::from_iter(ints.clone().map(|v| v.map(|v| v as f32 / 4.0))))),
        ("double", Arc::new(Float64Array::from_iter(ints.clone().map(|v| v.map(|v| v as f64 / 100.0))))),
        ("string", Arc::new(StringArray::from_iter(ints.clone().map(|v| v.map(|v| format!("value-{v}")))))),
        (
            "fixed",
            Arc::new(
                FixedSizeBinaryArray::try_from_iter((0..ROWS as u32).map(|i| (i % 500).to_be_bytes()))
                    .unwrap(),
            ),
        ),
        (
            "decimal",
            Arc::new(
                Decimal128Array::from_iter(ints.map(|v| v.map(|v| v as i128)))
                    .with_precision_and_scale(7, 2)
                    .unwrap(),
            ),
        ),
    ];
    arrays
        .into_iter()
        .map(|(name, array)| (Field::new(name, array.data_type().clone(), true), array))
        .collect()
}

#[test]
fn every_candidate_writes_every_type() {
    for (field, array) in columns() {
        for candidate in Candidate::ALL {
            let chunks = encode_column(&field, &[array.clone()], candidate, Compression::UNCOMPRESSED, None)
                .unwrap_or_else(|e| panic!("{candidate} on {}: {e}", field.name()));
            assert_eq!(chunks.len(), 1);
            let metadata = &chunks[0].close().metadata;
            assert_eq!(metadata.num_values(), ROWS as i64, "{candidate} on {}", field.name());
            assert!(metadata.compressed_size() > 0);
        }
    }
}

/// The size of a column is the size `ArrowWriter` gives it in a file that is
/// written from the same batches.
#[test]
fn chunk_has_the_size_arrow_writer_writes() {
    for (field, array) in columns() {
        let schema = Arc::new(Schema::new(vec![field.clone()]));
        let descr = ArrowSchemaConverter::new().convert(&schema).unwrap();
        for candidate in Candidate::ALL {
            let props = candidate.apply(WriterProperties::builder(), &descr).build();
            let mut writer = ArrowWriter::try_new(Vec::new(), schema.clone(), Some(props)).unwrap();
            let batch = RecordBatch::try_new(schema.clone(), vec![array.clone()]).unwrap();
            let batches: Vec<_> = (0..ROWS)
                .step_by(WRITE_BATCH_ROWS)
                .map(|offset| batch.slice(offset, WRITE_BATCH_ROWS.min(ROWS - offset)))
                .collect();
            for batch in &batches {
                writer.write(batch).unwrap();
            }
            let file = writer.close().unwrap();
            let expected = file.row_group(0).column(0).compressed_size();

            let column: Vec<_> = batches.iter().map(|batch| batch.column(0).clone()).collect();
            let chunks =
                encode_column(&field, &column, candidate, Compression::UNCOMPRESSED, None).unwrap();
            let size = chunks[0].close().metadata.compressed_size();
            assert_eq!(size, expected, "{candidate} on {}", field.name());
        }
    }
}
