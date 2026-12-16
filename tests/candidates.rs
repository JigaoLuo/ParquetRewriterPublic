use arrow_array::{
    ArrayRef, BooleanArray, Decimal128Array, FixedSizeBinaryArray, Float32Array, Float64Array,
    Int32Array, Int64Array, StringArray,
};
use arrow_schema::Field;
use parquet::basic::Compression;
use parquet_column_grained_rewriter::{encode_column, Candidate};
use std::sync::Arc;

const ROWS: usize = 50_000;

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
            let chunks = encode_column(&field, &array, candidate, Compression::UNCOMPRESSED, None)
                .unwrap_or_else(|e| panic!("{candidate} on {}: {e}", field.name()));
            assert_eq!(chunks.len(), 1);
            let metadata = &chunks[0].close().metadata;
            assert_eq!(metadata.num_values(), ROWS as i64, "{candidate} on {}", field.name());
            assert!(metadata.compressed_size() > 0);
        }
    }
}
