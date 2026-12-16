use crate::candidates::Candidate;
use arrow_array::ArrayRef;
use arrow_schema::{Field, Schema};
use parquet::{
    arrow::{
        arrow_writer::{compute_leaves, ArrowColumnChunk, ArrowWriter},
        ArrowSchemaConverter,
    },
    basic::Compression,
    errors::Result,
    file::properties::WriterProperties,
};
use rayon::prelude::*;
use std::{collections::HashMap, mem::Discriminant, sync::Arc};

/// The results of analyzing a single column for the best candidate/compression.
pub struct ColumnOptimizationResult {
    /// All combinations of candidate and compression and the size of their column chunk.
    pub all_results: Vec<(Candidate, HashMap<Discriminant<Compression>, usize>)>,
    pub best_candidate: Candidate,
    pub best_compression: Compression,
    pub min_size: usize,
}

/// The sizes of one column: for each candidate, the size with each compression.
pub type ColumnSizes = [(Candidate, HashMap<Discriminant<Compression>, usize>)];

/// A trait for defining a strategy to find the best candidate/compression for a column.
pub trait ColumnOptimizer {
    /// Returns the name of the optimizer.
    fn name(&self) -> &'static str;

    /// Chooses the best combination from the sizes of all of them.
    fn choose(
        &self,
        field: &Field,
        all_results: &ColumnSizes,
        compressions_to_test: &[Compression],
    ) -> ((Candidate, Compression), usize);

    /// Finds the best configuration for a given column.
    fn find_best_config(
        &self,
        field: &Field,
        column_array: &ArrayRef,
        candidates: &[Candidate],
        compressions_to_test: &[Compression],
        page_row_limit: Option<usize>,
    ) -> Result<ColumnOptimizationResult> {
        let all_results = enumerate_all_combinations(
            field,
            column_array,
            candidates,
            compressions_to_test,
            page_row_limit,
        )?;
        let ((best_candidate, best_compression), min_size) =
            self.choose(field, &all_results, compressions_to_test);

        Ok(ColumnOptimizationResult {
            all_results,
            best_candidate,
            best_compression,
            min_size,
        })
    }
}

/// The smallest of all combinations.
fn smallest(
    all_results: &ColumnSizes,
    compressions_to_test: &[Compression],
) -> ((Candidate, Compression), usize) {
    all_results
        .iter()
        .flat_map(|(candidate, sizes)| {
            // We need to find the original `Compression` value for the best config.
            sizes.iter().map(move |(disc, size)| {
                let compression = *compressions_to_test
                    .iter()
                    .find(|c| std::mem::discriminant(*c) == *disc)
                    .unwrap(); // This is safe as the map is built from this vec
                ((*candidate, compression), *size)
            })
        })
        .min_by_key(|&(_, size)| size)
        .unwrap_or(((Candidate::Plain, Compression::UNCOMPRESSED), usize::MAX))
}

/// An optimizer that exhaustively checks every combination of candidate and compression.
pub struct BruteForceOptimizer;
impl ColumnOptimizer for BruteForceOptimizer {
    fn name(&self) -> &'static str {
        "BruteForceOptimizer"
    }

    fn choose(
        &self,
        _field: &Field,
        all_results: &ColumnSizes,
        compressions_to_test: &[Compression],
    ) -> ((Candidate, Compression), usize) {
        smallest(all_results, compressions_to_test)
    }
}

/// An optimizer that uses a threshold to decide if compression is worthwhile.
pub struct ThresholdOptimizer {
    pub encoding_threshold: f64,
    pub compression_threshold: f64,
}

impl ColumnOptimizer for ThresholdOptimizer {
    fn name(&self) -> &'static str {
        "ThresholdOptimizer"
    }

    fn choose(
        &self,
        field: &Field,
        all_results: &ColumnSizes,
        compressions_to_test: &[Compression],
    ) -> ((Candidate, Compression), usize) {
        let mut final_candidates = Vec::new();

        // Find the baseline size using PLAIN candidate, uncompressed.
        let plain_uncompressed_size = all_results
            .iter()
            .find(|(c, _)| *c == Candidate::Plain)
            .and_then(|(_, sizes)| sizes.get(&std::mem::discriminant(&Compression::UNCOMPRESSED)))
            .cloned()
            .unwrap_or(usize::MAX);

        for (candidate, compression_sizes) in all_results {
            let encoded_uncompressed_size = compression_sizes
                .get(&std::mem::discriminant(&Compression::UNCOMPRESSED))
                .cloned()
                .unwrap_or(usize::MAX);

            // Step 1: Check if the candidate itself is worthwhile compared to PLAIN.
            if encoded_uncompressed_size
                >= (plain_uncompressed_size as f64 * (1.0 - self.encoding_threshold / 100.0))
                    as usize
            {
                if *candidate != Candidate::Plain {
                    // Don't log for the baseline itself
                    log::trace!(
                            "[{}] Col '{}': Candidate {} did not meet the {:.1}% size reduction threshold over PLAIN. Consider the compression is useful, but the candidate is not.",
                            self.name(), field.name(), candidate, self.encoding_threshold
                        );
                }
                // NOTE: Consider the compression is useful, but the candidate is not.
                // continue; // Skip to the next candidate
            }

            // Step 2: For this worthy candidate, check which compressions are worthwhile.
            let worthy_compressions: Vec<_> = compression_sizes
                .iter()
                .filter(|&(_, &size)| {
                    size <= (encoded_uncompressed_size as f64
                        * (1.0 - self.compression_threshold / 100.0))
                        as usize
                })
                .collect();

            if worthy_compressions.is_empty() {
                log::trace!(
                        "[{}] Col '{}': For candidate {:?}, no compression met the {:.1}% threshold. Using UNCOMPRESSED.",
                        self.name(), field.name(), candidate, self.compression_threshold
                    );
                // If no compression is "worth it", the candidate is the uncompressed version of this candidate.
                final_candidates.push((
                    (*candidate, Compression::UNCOMPRESSED),
                    encoded_uncompressed_size,
                ));
            } else {
                // Add all "worthy" compressions as candidates
                for (disc, size) in worthy_compressions {
                    let compression = *compressions_to_test
                        .iter()
                        .find(|c| std::mem::discriminant(*c) == *disc)
                        .unwrap();
                    final_candidates.push(((*candidate, compression), *size));
                }
            }
        }

        if final_candidates.is_empty() {
            log::trace!(
                    "[{}] Col '{}': No candidate/compression combination offered a benefit. Defaulting to PLAIN/UNCOMPRESSED.",
                    self.name(),
                    field.name()
                );
            // Ensure there's always at least the default option
            final_candidates.push((
                (Candidate::Plain, Compression::UNCOMPRESSED),
                plain_uncompressed_size,
            ));
        }

        // From all candidates, pick the absolute best one.
        final_candidates
            .into_iter()
            .min_by_key(|&(_, size)| size)
            .unwrap() // Safe due to the push above
    }
}

/// An optimizer that only tests a specific subset of encodings.
pub struct LightweightOptimizer;

impl ColumnOptimizer for LightweightOptimizer {
    fn name(&self) -> &'static str {
        "LightweightOptimizer"
    }

    fn choose(
        &self,
        _field: &Field,
        all_results: &ColumnSizes,
        compressions_to_test: &[Compression],
    ) -> ((Candidate, Compression), usize) {
        // The filtering of compressions happens before this function is called.
        // Therefore, its implementation is identical to the BruteForceOptimizer.
        smallest(all_results, compressions_to_test)
    }
}

/// Helper function to exhaustively test all candidate/compression combinations for a column.
///
/// This can be reused by different `ColumnOptimizer` implementations.
fn enumerate_all_combinations(
    field: &Field,
    column_array: &ArrayRef,
    candidates: &[Candidate],
    compressions_to_test: &[Compression],
    page_row_limit: Option<usize>,
) -> Result<Vec<(Candidate, HashMap<Discriminant<Compression>, usize>)>> {
    // Candidates that write this column the same way are measured once: the
    // later one takes the size of the earlier one, its twin.
    let schema = Schema::new(vec![field.clone()]);
    let columns = ArrowSchemaConverter::new().convert(&schema)?;
    let twin = |i: usize, compression: Compression| {
        let physical_type = match columns.columns() {
            [column] => column.physical_type(),
            _ => return None,
        };
        let key = |c: Candidate| c.size_key(physical_type, compression);
        (0..i).find(|&j| key(candidates[j]) == key(candidates[i]))
    };

    let mut results: Vec<_> = candidates
            .into_par_iter()
            .enumerate()
            .map(|(i, &candidate)| {
                let mut compression_sizes = HashMap::new();
                for &compression in compressions_to_test {
                    if twin(i, compression).is_some() {
                        continue;
                    }
                    match estimate_column_chunk_size(field, column_array, candidate, compression, page_row_limit) {
                        Ok(size) => {
                            compression_sizes.insert(std::mem::discriminant(&compression), size);
                        }
                        Err(e) => {
                            log::warn!(
                                "Could not estimate size for column '{}' with candidate={:?} and compression={:?}. Skipping. Reason: {}",
                                field.name(),
                                candidate,
                                compression,
                                e
                            );
                        }
                    }
                }
                (candidate, compression_sizes)
            })
            .collect();

    for i in 0..results.len() {
        for &compression in compressions_to_test {
            let key = std::mem::discriminant(&compression);
            let size = twin(i, compression).and_then(|j| results[j].1.get(&key).copied());
            if let Some(size) = size {
                results[i].1.insert(key, size);
            }
        }
    }
    Ok(results)
}

/// The bytes of the column in the file: its column chunk, without footer or indexes.
fn estimate_column_chunk_size(
    field: &Field,
    column_array: &ArrayRef,
    candidate: Candidate,
    compression: Compression,
    page_row_limit: Option<usize>,
) -> Result<usize> {
    let chunks = encode_column(field, column_array, candidate, compression, page_row_limit)?;
    Ok(chunks.iter().map(|c| c.close().metadata.compressed_size() as usize).sum())
}

/// The rows given to a column writer in one call. Where the pages of a chunk
/// end depends on it, so a chunk gets the size it has in a file that
/// `ArrowWriter` writes in batches of this many rows.
const WRITE_BATCH_ROWS: usize = 65_536;

/// Writes a column as one candidate with one compression into column chunks, one per leaf.
/// The size of a combination and the output file both come from here.
pub fn encode_column(
    field: &Field,
    column_array: &ArrayRef,
    candidate: Candidate,
    compression: Compression,
    page_row_limit: Option<usize>,
) -> Result<Vec<ArrowColumnChunk>> {
    let schema = Arc::new(Schema::new(vec![field.clone()]));
    let columns = ArrowSchemaConverter::new().convert(&schema)?;

    let mut props_builder = candidate
        .apply(WriterProperties::builder(), &columns)
        .set_compression(compression);
    if let Some(limit) = page_row_limit {
        // --page-count: only the row count ends a page.
        props_builder = props_builder
            .set_data_page_row_count_limit(limit)
            .set_data_page_size_limit(usize::MAX);
    }

    // Column writers come from a file writer, which gives them their properties.
    let (_, factory) = ArrowWriter::try_new(std::io::sink(), schema, Some(props_builder.build()))?
        .into_serialized_writer()?;
    let mut writers = factory.create_column_writers(0)?;
    for offset in (0..column_array.len()).step_by(WRITE_BATCH_ROWS) {
        let rows = WRITE_BATCH_ROWS.min(column_array.len() - offset);
        let batch = column_array.slice(offset, rows);
        for (writer, leaf) in writers.iter_mut().zip(compute_leaves(field, &batch)?) {
            writer.write(&leaf)?;
        }
    }
    writers.into_iter().map(|w| w.close()).collect()
}
