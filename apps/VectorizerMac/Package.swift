// swift-tools-version: 6.2
//
// VectorizerMac — SwiftUI front end for the vectorizer engine.
//
// The engine comes from the local package `Packages/VectorizerKit`. Build its
// Rust library first:  Packages/VectorizerKit/Scripts/build-rust.sh
// `KitEngine` is compiled only when `VectorizerKit` can be imported; `PreviewEngine` (canned
// regions) backs SwiftUI previews, tests, and `VECTORIZER_PREVIEW_ENGINE=1`.
//
// Build the app with ./build.sh at the repository root.
//
// (The dependency is deliberately unconditional: SwiftPM caches manifest evaluation by
// content, so a `FileManager.fileExists` switch goes stale when the package appears.)

import PackageDescription

let strict: [SwiftSetting] = [
    .swiftLanguageMode(.v6),
    .enableUpcomingFeature("ExistentialAny"),
    // Enables the code that uses VectorizerKit's palette API (paletteCandidates,
    // nearestColorPreview, VzPaletteMode.custom).
    .define("VECTORIZERKIT_PALETTES"),
]

let package = Package(
    name: "VectorizerMac",
    platforms: [.macOS("27.0")],
    products: [
        .executable(name: "VectorizerMac", targets: ["VectorizerMac"]),
    ],
    dependencies: [
        .package(path: "Packages/VectorizerKit"),
    ],
    targets: [
        // Engine abstraction, document model, wizard mapping, hit testing. No SwiftUI.
        .target(
            name: "VectorizerMacCore",
            dependencies: [.product(name: "VectorizerKit", package: "VectorizerKit")],
            swiftSettings: strict
        ),
        // SwiftUI / AppKit UI.
        .executableTarget(
            name: "VectorizerMac",
            dependencies: ["VectorizerMacCore"],
            resources: [.copy("Resources/AppIcon.icns")],
            swiftSettings: strict
        ),
        .testTarget(
            name: "VectorizerMacCoreTests",
            dependencies: ["VectorizerMacCore"],
            swiftSettings: strict
        ),
    ]
)
