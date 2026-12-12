// swift-tools-version:5.9
import PackageDescription

// The compiler must find primejpeg.h and the linker libprimejpeg_capi: install both, or build with
// `-Xcc -I... -Xlinker -L...`.
let package = Package(
    name: "PrimeJPEG",
    products: [.library(name: "PrimeJPEG", targets: ["PrimeJPEG"])],
    targets: [
        .systemLibrary(name: "CPrimeJPEG"),
        .target(name: "PrimeJPEG", dependencies: ["CPrimeJPEG"]),
        .executableTarget(name: "Example", dependencies: ["PrimeJPEG"]),
    ]
)
