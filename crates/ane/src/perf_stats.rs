use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PerfStats {
    pub hw_execution_time_ns: u64,
    pub counter_bytes: Box<[u8]>,
    pub counter_words: Box<[u64]>,
    pub counters: BTreeMap<String, u64>,
}

const KNOWN_COUNTER_NAMES: [&str; 24] = [
    "kANE_AF_TO_L2_DATA",
    "kANE_AF_TO_KM_DATA",
    "kANE_L2_TO_AF_DATA",
    "kANE_L2_TO_NE_DATA",
    "kANE_NE_TO_L2_DATA",
    "kANE_INT8_CYCLES",
    "kANE_FP16_CYCLES:",
    "kANE_L2_READ_STALL_CYCLES",
    "kANE_L2_WRITE_STALL_CYCLES",
    "kANE_KM_STALL_CYCLES",
    "kANE_NE_NOMINAL_CYCLES",
    "kANE_NE_THROTTLE_CYCLES",
    "kANE_L2_THROTTLE_CYCLES",
    "kANE_NE_COMPUTE_CYCLES",
    "kANE_NE_INPUT_STALL_CYCLES",
    "kANE_NE_OUTPUT_STALL_CYCLES",
    "kANE_NE_KERNEL_STALL_CYCLES",
    "kANE_DMA_READWRITE_BYTES",
    "kANE_DMA_READ_BYTES",
    "kANE_DPE_ENERGY",
    "kANE_L2_NOMINAL_CYCLES",
    "kANE_L2PE_COMPUTE_CYCLES",
    "kANE_L2PE_INPUT_STALL_CYCLES",
    "kANE_L2PE_OUTPUT_STALL_CYCLES",
];

pub(crate) fn decode_perf_stats(hw_execution_time_ns: u64, counter_bytes: Box<[u8]>) -> PerfStats {
    let counter_words = decode_counter_words(&counter_bytes);
    let counters = build_counter_map(&counter_words);

    PerfStats {
        hw_execution_time_ns,
        counter_bytes,
        counter_words,
        counters,
    }
}

fn decode_counter_words(bytes: &[u8]) -> Box<[u64]> {
    bytes
        .chunks_exact(8)
        .map(|chunk| {
            u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ])
        })
        .collect::<Vec<_>>()
        .into_boxed_slice()
}

fn build_counter_map(words: &[u64]) -> BTreeMap<String, u64> {
    words
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            let name = KNOWN_COUNTER_NAMES
                .get(index)
                .map(|name| (*name).to_owned())
                .unwrap_or_else(|| format!("kANE_COUNTER_{index}"));
            (name, value)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{build_counter_map, decode_perf_stats};

    #[test]
    fn perf_stats_decode_uses_le_words() {
        let bytes = vec![1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0].into_boxed_slice();

        let stats = decode_perf_stats(42, bytes.clone());

        assert_eq!(stats.hw_execution_time_ns, 42);
        assert_eq!(&*stats.counter_bytes, &*bytes);
        assert_eq!(&*stats.counter_words, &[1, 2]);
        assert_eq!(stats.counters["kANE_AF_TO_L2_DATA"], 1);
        assert_eq!(stats.counters["kANE_AF_TO_KM_DATA"], 2);
    }

    #[test]
    fn perf_stats_unknown_counter_falls_back_to_indexed_name() {
        let map = build_counter_map(&vec![7; 26]);

        assert_eq!(map["kANE_COUNTER_24"], 7);
        assert_eq!(map["kANE_COUNTER_25"], 7);
    }
}
