//! The encoding configurations a column can be written with.

use parquet::{
    basic::{Compression, Encoding, Type},
    file::properties::{WriterPropertiesBuilder, WriterVersion},
    schema::types::SchemaDescriptor,
};
use std::{fmt, str::FromStr};

/// One way to write a column: its data pages, its dictionary and its encoding.
///
/// | name      | pages | dictionary | encoding                                                    |
/// |-----------|-------|------------|-------------------------------------------------------------|
/// | `plain`   | V2    | off        | PLAIN                                                       |
/// | `v1`      | V1    | 1 MiB      | PLAIN once the dictionary is full                           |
/// | `v2`      | V2    | 1 MiB      | then DELTA_BINARY_PACKED, DELTA_BYTE_ARRAY or RLE, by type  |
/// | `v2alp`   | V2    | 1 MiB      | as `v2`, ALP for FLOAT and DOUBLE                           |
/// | `enc1`    | V2    | off        | DELTA_BINARY_PACKED, ALP, DELTA_LENGTH_BYTE_ARRAY, by type  |
/// | `enc2`    | V2    | off        | BYTE_STREAM_SPLIT, DELTA_BYTE_ARRAY for BYTE_ARRAY          |
/// | `dictbig` | V2    | 1 GiB      | as `v2alp`                                                  |
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Candidate {
    Plain,
    V1,
    V2,
    V2Alp,
    Enc1,
    Enc2,
    DictBig,
}

impl Candidate {
    pub const ALL: [Candidate; 7] = [
        Candidate::Plain,
        Candidate::V1,
        Candidate::V2,
        Candidate::V2Alp,
        Candidate::Enc1,
        Candidate::Enc2,
        Candidate::DictBig,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Candidate::Plain => "plain",
            Candidate::V1 => "v1",
            Candidate::V2 => "v2",
            Candidate::V2Alp => "v2alp",
            Candidate::Enc1 => "enc1",
            Candidate::Enc2 => "enc2",
            Candidate::DictBig => "dictbig",
        }
    }

    /// The encoding set for a column of a physical type. `None` leaves the
    /// choice to the writer. With a dictionary, it is the encoding of the
    /// pages written after the dictionary is full.
    fn encoding(self, physical_type: Type) -> Option<Encoding> {
        use Candidate::*;
        use Type::*;
        match (self, physical_type) {
            (Plain, _) => Some(Encoding::PLAIN),
            (V2Alp | DictBig, FLOAT | DOUBLE) => Some(Encoding::ALP),
            (Enc1, INT32 | INT64) => Some(Encoding::DELTA_BINARY_PACKED),
            (Enc1, FLOAT | DOUBLE) => Some(Encoding::ALP),
            (Enc1, BYTE_ARRAY) => Some(Encoding::DELTA_LENGTH_BYTE_ARRAY),
            (Enc1, FIXED_LEN_BYTE_ARRAY) => Some(Encoding::DELTA_BYTE_ARRAY),
            (Enc1, BOOLEAN) => Some(Encoding::RLE),
            (Enc2, INT32 | INT64 | FLOAT | DOUBLE | FIXED_LEN_BYTE_ARRAY) => {
                Some(Encoding::BYTE_STREAM_SPLIT)
            }
            (Enc2, BYTE_ARRAY) => Some(Encoding::DELTA_BYTE_ARRAY),
            (Enc1 | Enc2, _) => Some(Encoding::PLAIN),
            _ => None,
        }
    }

    /// The size a dictionary may reach before the rest of the chunk is
    /// written without it. `None` without a dictionary.
    fn dictionary_limit(self) -> Option<usize> {
        match self {
            Candidate::Plain | Candidate::Enc1 | Candidate::Enc2 => None,
            Candidate::DictBig => Some(1 << 30),
            _ => Some(1 << 20),
        }
    }

    /// What decides the size of a column of a physical type. Two candidates
    /// with the same key write column chunks of the same size, so one of them
    /// is enough to measure.
    pub fn size_key(self, physical_type: Type, compression: Compression) -> impl PartialEq {
        let encoding = match self.encoding(physical_type) {
            // BYTE_STREAM_SPLIT only reorders the bytes of PLAIN.
            Some(Encoding::BYTE_STREAM_SPLIT) if compression == Compression::UNCOMPRESSED => {
                Some(Encoding::PLAIN)
            }
            encoding => encoding,
        };
        (self == Candidate::V1, self.dictionary_limit(), encoding)
    }

    /// Sets the writer properties to write `columns` this way.
    pub fn apply(
        self,
        mut builder: WriterPropertiesBuilder,
        columns: &SchemaDescriptor,
    ) -> WriterPropertiesBuilder {
        if self != Candidate::V1 {
            builder = builder.set_writer_version(WriterVersion::PARQUET_2_0);
        }
        builder = match self.dictionary_limit() {
            Some(limit) => builder.set_dictionary_page_size_limit(limit),
            None => builder.set_dictionary_enabled(false),
        };
        for column in columns.columns() {
            if let Some(encoding) = self.encoding(column.physical_type()) {
                builder = builder.set_column_encoding(column.path().clone(), encoding);
            }
        }
        builder
    }
}

impl fmt::Display for Candidate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Candidate {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let name = s.trim().to_lowercase();
        Candidate::ALL
            .into_iter()
            .find(|c| c.name() == name)
            .ok_or_else(|| format!("unknown candidate '{}'", s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_parse_back() {
        for candidate in Candidate::ALL {
            assert_eq!(candidate.name().parse(), Ok(candidate));
        }
        assert_eq!(" V2Alp".parse(), Ok(Candidate::V2Alp));
        assert!("v3".parse::<Candidate>().is_err());
    }

    #[test]
    fn candidates_of_the_same_size() {
        use Candidate::*;
        let none = Compression::UNCOMPRESSED;
        let same = |a: Candidate, b: Candidate, t, c| a.size_key(t, c) == b.size_key(t, c);
        // ALP is only for floating point.
        assert!(same(V2, V2Alp, Type::INT64, none));
        assert!(!same(V2, V2Alp, Type::DOUBLE, none));
        // The dictionaries differ in their limit.
        assert!(!same(V2Alp, DictBig, Type::INT64, none));
        // BYTE_STREAM_SPLIT has the size of PLAIN until it is compressed.
        assert!(same(Plain, Enc2, Type::INT32, none));
        assert!(!same(Plain, Enc2, Type::INT32, Compression::SNAPPY));
        assert!(!same(Plain, Enc2, Type::BYTE_ARRAY, none));
        assert!(!same(V1, V2, Type::INT32, none));
    }
}
