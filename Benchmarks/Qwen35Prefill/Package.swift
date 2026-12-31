// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Qwen35Prefill",
    platforms: [.macOS(.v15)],
    dependencies: [.package(name: "mlx-swift-lm", path: "../..")],
    targets: [
        .executableTarget(
            name: "qwenprefill",
            dependencies: [
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "BenchmarkHelpers", package: "mlx-swift-lm"),
            ])
    ]
)
