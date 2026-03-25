use ane::{Error, Graph, NSQualityOfService, Shape, TensorData};

fn compile_elementwise_graph() -> Result<ane::Executable, Error> {
    let shape = Shape::spatial(64, 1, 64);
    let mut graph = Graph::new();
    let input = graph.placeholder(shape);
    let _output = graph.addition(input, input);
    graph.compile(NSQualityOfService::UserInteractive)
}

#[test]
fn run_cached_with_perf_stats_reports_hw_time_and_counter_shapes() {
    let executable = match compile_elementwise_graph() {
        Ok(executable) => executable,
        Err(Error::FrameworkLoad) => return,
        Err(error) => panic!("failed to compile ANE graph: {error}"),
    };

    let shape = Shape::spatial(64, 1, 64);
    let input = TensorData::with_f32(&vec![1.0; shape.total_elements()], shape);
    let output = TensorData::new(shape);

    let hw_only = match executable.run_cached_with_stats(&[&input], &[&output]) {
        Ok(hw_only) => hw_only,
        Err(Error::FrameworkLoad) => return,
        Err(error) => panic!("failed to collect hw-only stats: {error}"),
    };

    let perf = match executable.run_cached_with_perf_stats(&[&input], &[&output]) {
        Ok(perf) => perf,
        Err(Error::FrameworkLoad) => return,
        Err(error) => panic!("failed to collect rich perf stats: {error}"),
    };

    if hw_only == 0 {
        assert_eq!(perf.hw_execution_time_ns, 0);
    } else {
        assert!(perf.hw_execution_time_ns > 0);
    }

    assert_eq!(perf.counter_words.len(), perf.counter_bytes.len() / 8);
    if perf.counter_bytes.is_empty() {
        assert!(perf.counters.is_empty());
    } else {
        assert!(!perf.counters.is_empty());
    }
}
