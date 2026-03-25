use objc2::rc::Retained;
use objc2::runtime::NSObject;
use objc2::{extern_class, extern_conformance, msg_send, ClassType};
use objc2_foundation::{NSData, NSObjectProtocol};

use crate::perf_stats::{decode_perf_stats, PerfStats};

extern_class!(
    #[unsafe(super(NSObject))]
    #[name = "_ANEPerformanceStats"]
    #[derive(Debug, PartialEq, Eq, Hash)]
    pub(crate) struct ANEPerformanceStats;
);

extern_conformance!(
    unsafe impl NSObjectProtocol for ANEPerformanceStats {}
);

impl ANEPerformanceStats {
    /// Create a blank performance stats object.
    /// The ANE runtime populates it during evaluation when perfStatsMask is set.
    pub fn new() -> Option<Retained<ANEPerformanceStats>> {
        let zero: u64 = 0;
        unsafe { msg_send![Self::class(), statsWithHardwareExecutionNS: zero] }
    }

    /// Hardware execution time in nanoseconds, measured by the ANE hardware.
    /// Returns 0 if perf stats were not populated (perfStatsMask not set on model).
    pub fn hw_execution_time(&self) -> u64 {
        unsafe { msg_send![self, hwExecutionTime] }
    }

    pub fn perf_counter_data(&self) -> Box<[u8]> {
        let data: Option<Retained<NSData>> = unsafe { msg_send![self, perfCounterData] };
        nsdata_to_boxed_bytes(data)
    }

    pub fn p_stats_raw_data(&self) -> Box<[u8]> {
        let data: Option<Retained<NSData>> = unsafe { msg_send![self, pStatsRawData] };
        nsdata_to_boxed_bytes(data)
    }

    pub fn snapshot(&self) -> PerfStats {
        let counter_bytes = self.perf_counter_data();
        let _pstats_raw_data = self.p_stats_raw_data();
        decode_perf_stats(self.hw_execution_time(), counter_bytes)
    }
}

fn nsdata_to_boxed_bytes(data: Option<Retained<NSData>>) -> Box<[u8]> {
    data.map(|data| data.to_vec().into_boxed_slice())
        .unwrap_or_default()
}
