//! The Java, .NET, Go and Swift bindings over the C library, run where their tools are installed.

use std::path::{Path, PathBuf};
use std::process::Command;

fn library() -> PathBuf {
    let name = format!(
        "{}primejpeg_capi{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let exe = std::env::current_exe().unwrap();
    let candidates = exe.ancestors().flat_map(|a| {
        let nested = std::fs::read_dir(a)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path().join("out").join(&name));
        [a.join(&name), a.join("deps").join(&name)]
            .into_iter()
            .chain(nested)
            .collect::<Vec<_>>()
    });
    candidates
        .filter(|p| p.exists())
        .max_by_key(|p| p.metadata().and_then(|m| m.modified()).ok())
        .unwrap_or_else(|| panic!("{name} is built before its tests"))
}

fn has(tool: &str, arg: &str) -> bool {
    Command::new(tool)
        .arg(arg)
        .output()
        .is_ok_and(|o| o.status.success())
}

fn bindings() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bindings")
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("primejpeg-bindings-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn passes(out: std::process::Output, what: &str) -> String {
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success() && text.contains("round trip exact"),
        "{what}: {text}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    text
}

#[test]
fn java_binding_round_trips() {
    let lib = library();
    if !has("javac", "-version") {
        return;
    }
    let out = scratch("java");
    let src = bindings().join("java/src/com/primejpeg");
    let built = Command::new("javac")
        .arg("-d")
        .arg(&out)
        .arg(src.join("PrimeJpeg.java"))
        .arg(src.join("Example.java"))
        .status()
        .unwrap();
    assert!(built.success());
    let run = Command::new("java")
        .arg("--enable-native-access=ALL-UNNAMED")
        .arg(format!("-Dprimejpeg.library={}", lib.display()))
        .arg("-cp")
        .arg(&out)
        .arg("com.primejpeg.Example")
        .output()
        .unwrap();
    passes(run, "java");
    let _ = std::fs::remove_dir_all(out);
}

#[test]
fn dotnet_bindings_round_trip_from_csharp_and_visual_basic() {
    let lib = library();
    if !has("dotnet", "--version") {
        return;
    }
    for project in ["Example/Example.csproj", "VbExample/VbExample.vbproj"] {
        let out = scratch(project.split('/').next().unwrap());
        let built = Command::new("dotnet")
            .args(["build", "-c", "Release", "-o"])
            .arg(&out)
            .arg("--artifacts-path")
            .arg(out.join("art"))
            .arg(bindings().join("dotnet").join(project))
            .env("DOTNET_CLI_TELEMETRY_OPTOUT", "1")
            .env("DOTNET_NOLOGO", "1")
            .output()
            .unwrap();
        assert!(
            built.status.success(),
            "{}",
            String::from_utf8_lossy(&built.stdout)
        );
        std::fs::copy(&lib, out.join(lib.file_name().unwrap())).unwrap();
        let dll = out
            .join(project.split('/').next().unwrap())
            .with_extension("dll");
        let run = Command::new("dotnet").arg(dll).output().unwrap();
        passes(run, project);
        let _ = std::fs::remove_dir_all(out);
    }
}

fn include() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("include")
}

// The Go and Swift bindings link the library by name, which is not set up for Windows here.
#[test]
fn go_binding_round_trips() {
    let lib = library();
    if cfg!(windows) || !has("go", "version") {
        return;
    }
    let dir = lib.parent().unwrap().display().to_string();
    let run = Command::new("go")
        .args(["run", "./example"])
        .current_dir(bindings().join("go"))
        .env("CGO_ENABLED", "1")
        .env("CGO_CFLAGS", format!("-I{}", include().display()))
        .env("CGO_LDFLAGS", format!("-L{dir} -Wl,-rpath,{dir}"))
        .output()
        .unwrap();
    passes(run, "go");
}

#[test]
fn swift_binding_round_trips() {
    let lib = library();
    if cfg!(windows) || !has("swift", "--version") {
        return;
    }
    let out = scratch("swift");
    let dir = lib.parent().unwrap();
    let built = Command::new("swift")
        .args(["build", "-c", "release", "--package-path"])
        .arg(bindings().join("swift"))
        .arg("--scratch-path")
        .arg(&out)
        .arg("-Xcc")
        .arg(format!("-I{}", include().display()))
        .arg("-Xlinker")
        .arg(format!("-L{}", dir.display()))
        .args(["-Xlinker", "-rpath", "-Xlinker"])
        .arg(dir)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}{}",
        String::from_utf8_lossy(&built.stdout),
        String::from_utf8_lossy(&built.stderr)
    );
    let run = Command::new(out.join("release/Example")).output().unwrap();
    passes(run, "swift");
    let _ = std::fs::remove_dir_all(out);
}
