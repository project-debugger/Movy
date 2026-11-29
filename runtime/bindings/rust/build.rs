// Compiles the portable C core (runtime/c/movy.c) into this crate. Set MOVY_C_DIR to use a copy elsewhere
// (e.g. when vendoring this crate outside the Movy repository).
fn main() {
    let dir = std::env::var("MOVY_C_DIR").unwrap_or_else(|_| format!("{}/../../c", env!("CARGO_MANIFEST_DIR")));
    println!("cargo:rerun-if-changed={dir}/movy.c");
    println!("cargo:rerun-if-changed={dir}/movy.h");
    println!("cargo:rerun-if-env-changed=MOVY_C_DIR");
    cc::Build::new().file(format!("{dir}/movy.c")).include(&dir).std("c99").opt_level(2).warnings(false).compile("movy");
    if std::env::var("CARGO_CFG_TARGET_FAMILY").as_deref() == Ok("unix") {
        println!("cargo:rustc-link-lib=m");
    }
}
