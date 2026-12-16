//! The encoding configurations a column can be written with.

use parquet::{
    basic::{Encoding, Type},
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

    /// Sets the writer properties to write `columns` this way.
    pub fn apply(
        self,
        mut builder: WriterPropertiesBuilder,
        columns: &SchemaDescriptor,
    ) -> WriterPropertiesBuilder {
        if self != Candidate::V1 {
            builder = builder.set_writer_version(WriterVersion::PARQUET_2_0);
        }
        builder = match self {
            Candidate::Plain | Candidate::Enc1 | Candidate::Enc2 => {
                builder.set_dictionary_enabled(false)
            }
            Candidate::DictBig => builder.set_dictionary_page_size_limit(1 << 30),
            _ => builder,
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
}
