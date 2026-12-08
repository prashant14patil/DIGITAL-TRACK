// swift-tools-version: 5.8
// Swift Playgrounds app package (open DTCapture.swiftpm in Swift Playgrounds 4.x on the iPad).
import PackageDescription
import AppleProductTypes

let package = Package(
    name: "DTCapture",
    platforms: [.iOS("16.0")],
    products: [
        .iOSApplication(
            name: "DTCapture",
            targets: ["AppModule"],
            bundleIdentifier: "local.digitaltrack.capture",
            teamIdentifier: "",
            displayVersion: "0.1",
            bundleVersion: "1",
            appIcon: .placeholder(icon: .camera),
            accentColor: .presetColor(.blue),
            supportedDeviceFamilies: [.pad],
            supportedInterfaceOrientations: [.portrait],
            capabilities: [
                .camera(purposeString: "Records colour video and LiDAR depth for the body scan.")
            ]
        )
    ],
    targets: [
        .executableTarget(name: "AppModule", path: ".")
    ]
)
