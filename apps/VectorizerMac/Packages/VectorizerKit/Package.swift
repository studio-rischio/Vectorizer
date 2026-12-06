// swift-tools-version: 6.0
// VectorizerKit: Swift wrapper over the Rust engine's C ABI (crates/vectorizer-ffi).
//
// Before `swift build`, run `Scripts/build-rust.sh`: it builds `libvectorizer_ffi.a` for
// aarch64-apple-darwin (release) into `Libraries/` and refreshes
// `Sources/CVectorizer/vectorizer.h`.
import PackageDescription

let libraries = "\(Context.packageDirectory)/Libraries"

let package = Package(
    name: "VectorizerKit",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "VectorizerKit", targets: ["VectorizerKit"]),
    ],
    targets: [
        // The C header plus `link "vectorizer_ffi"` (module.modulemap).
        .systemLibrary(name: "CVectorizer", path: "Sources/CVectorizer"),
        .target(
            name: "VectorizerKit",
            dependencies: ["CVectorizer"],
            linkerSettings: [
                .unsafeFlags(["-L", libraries]),
                .linkedLibrary("iconv"),
            ]
        ),
        .testTarget(
            name: "VectorizerKitTests",
            dependencies: ["VectorizerKit"]
        ),
    ]
)
