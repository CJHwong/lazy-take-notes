//! Windows takes the window icon from the executable's resource ID 1. gpui
//! loads that resource for the window class, so the icon must be linked in.
//! Other platforms use their own packaging icon and skip this.

fn main() {
    println!("cargo:rerun-if-changed=../assets/app.rc");
    println!("cargo:rerun-if-changed=../assets/icon.ico");
    // The build script compiles for the host, and the dependency is declared
    // for a Windows target only, so the call is compiled out elsewhere.
    #[cfg(windows)]
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let _ = embed_resource::compile("../assets/app.rc", embed_resource::NONE);
    }
}
