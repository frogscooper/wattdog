fn main() {
    scx_cargo::BpfBuilder::new()
        .expect("failed to initialize BpfBuilder")
        .enable_intf("src/bpf/intf.h", "bpf_intf.rs")
        .enable_skel("src/bpf/wattdog.bpf.c", "bpf")
        .build()
        .expect("failed to build wattdog BPF scheduler");
}
