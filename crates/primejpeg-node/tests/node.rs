use std::path::{Path, PathBuf};
use std::process::Command;

fn find_library(name: &str) -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    let candidates = exe.ancestors().flat_map(|a| {
        let nested = std::fs::read_dir(a)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path().join("out").join(name));
        [a.join(name), a.join("deps").join(name)]
            .into_iter()
            .chain(nested)
            .collect::<Vec<_>>()
    });
    candidates
        .filter(|p| p.exists())
        .max_by_key(|p| p.metadata().and_then(|m| m.modified()).ok())
        .unwrap_or_else(|| panic!("{name} is built before its tests"))
}

#[test]
fn node_test_suite() {
    if Command::new("node").arg("--version").output().is_err() {
        return;
    }
    let name = format!(
        "{}primejpeg_node{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let binary = find_library(&name);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut node = Command::new("node");
    node.current_dir(dir)
        .args(["--test", "test/test.mjs"])
        .env("PRIMEJPEG_NODE_BINARY", &binary);
    let out = node.output().unwrap();
    assert!(
        out.status.success(),
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}
