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

fn lib_dir() -> PathBuf {
    let name = format!(
        "{}primejpeg_capi{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    find_library(&name).parent().unwrap().to_path_buf()
}

fn sample() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/input/conformance/file1.jp2")
}

#[cfg(not(windows))]
fn compile(source: &Path, include: &Path, lib: &Path, out: &Path) -> Command {
    let mut cc = Command::new(std::env::var("CC").unwrap_or_else(|_| "cc".into()));
    cc.args(["-std=c99", "-Wall", "-Werror", "-I"])
        .arg(include)
        .arg(source)
        .arg("-o")
        .arg(out)
        .arg("-L")
        .arg(lib)
        .arg("-lprimejpeg_capi")
        .arg(format!("-Wl,-rpath,{}", lib.display()))
        .arg("-lpthread");
    cc
}

#[cfg(windows)]
fn compile(source: &Path, include: &Path, lib: &Path, out: &Path) -> Command {
    let target = format!("{}-pc-windows-msvc", std::env::consts::ARCH);
    let mut cl = cc::windows_registry::find(&target, "cl.exe").expect("MSVC (cl.exe)");
    cl.args([
        "/nologo",
        "/std:c11",
        "/W3",
        "/WX",
        "/D_CRT_SECURE_NO_WARNINGS",
        "/I",
    ])
    .arg(include)
    .arg(source)
    .arg(format!("/Fe{}", out.display()))
    .arg(format!("/Fo{}", out.with_extension("obj").display()))
    .arg(lib.join("primejpeg_capi.dll.lib"));
    cl
}

fn build(source: &str, name: &str) -> PathBuf {
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = std::env::temp_dir()
        .join(format!("{name}-{}", std::process::id()))
        .with_extension(std::env::consts::EXE_EXTENSION);
    let status = compile(
        &crate_dir.join(source),
        &crate_dir.join("include"),
        &lib_dir(),
        &out,
    )
    .status()
    .expect("a C compiler (set CC)");
    assert!(status.success(), "compiling {source} failed");
    out
}

fn run(exe: &Path) -> Command {
    let mut cmd = Command::new(exe);
    if cfg!(windows) {
        let path = std::env::var_os("PATH").unwrap_or_default();
        let dirs = std::iter::once(lib_dir()).chain(std::env::split_paths(&path));
        cmd.env("PATH", std::env::join_paths(dirs).unwrap());
    }
    cmd
}

#[test]
fn c_test_program_passes() {
    let exe = build("tests/c/test.c", "primejpeg-capi-test");
    let mut cmd = run(&exe);
    if sample().exists() {
        cmd.arg(sample());
    }
    let out = cmd.output().unwrap();
    let _ = std::fs::remove_file(&exe);
    assert!(
        out.status.success(),
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn c_example_builds_and_decodes() {
    let exe = build("examples/decode.c", "primejpeg-capi-example");
    if sample().exists() {
        let ppm = std::env::temp_dir().join(format!("primejpeg-capi-{}.ppm", std::process::id()));
        let ok = run(&exe)
            .arg(sample())
            .arg(&ppm)
            .arg("1")
            .status()
            .unwrap()
            .success();
        assert!(ok);
        assert!(std::fs::read(&ppm).unwrap().starts_with(b"P6\n384 256\n"));
        let _ = std::fs::remove_file(&ppm);
    }
    let _ = std::fs::remove_file(&exe);
}

#[test]
fn header_is_current() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let Ok(out) = Command::new("cbindgen")
        .current_dir(dir)
        .args([
            "--config",
            "cbindgen.toml",
            "--crate",
            "primejpeg-capi",
            "--quiet",
        ])
        .output()
    else {
        return;
    };
    if out.status.success() {
        let committed = std::fs::read(dir.join("include/primejpeg.h")).unwrap();
        assert!(
            out.stdout == committed,
            "include/primejpeg.h is stale: run scripts/gen-header.sh"
        );
    }
}
