// DTCapture 0.1: records an ARKit LiDAR session in the Stray Scanner folder layout, so the Python pipeline
// (`dt scan-fuse`) reads it unchanged. UNTESTED: written without a Mac or iPad; check the first recording with
// `dt scan-fuse` and compare against a Stray Scanner recording of the same scene.
//
// Layout (as in a real Stray export, backend/tests/fixtures/stray_real_layout):
//   rgb.mp4                 H.264, one video frame per ARFrame written (frame n <-> depth n <-> odometry row n)
//   depth/NNNNNN.png        16-bit grayscale, millimetres (ARKit sceneDepth, 256 x 192)
//   confidence/NNNNNN.png   8-bit, 0 / 1 / 2 (ARConfidenceLevel)
//   odometry.csv            timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy, distortion_center_x, ..._y
//   imu.csv                 timestamp, a_x, a_y, a_z (g), alpha_x, alpha_y, alpha_z (rad/s)
//   camera_matrix.csv       3 x 3 intrinsics of the colour image
// Timestamps: ARFrame.timestamp and CMLogItem.timestamp share the device uptime clock.

import ARKit
import AVFoundation
import CoreMotion
import ImageIO
import UniformTypeIdentifiers

final class Recorder: NSObject, ObservableObject, ARSessionDelegate {
    let session = ARSession()
    @Published var status = "Ready"
    @Published var recording = false
    @Published var framesWritten = 0
    @Published var framesDropped = 0
    @Published var lastFolder: URL?

    private let io = DispatchQueue(label: "dtcapture.io")
    private let motion = CMMotionManager()
    private var folder: URL?
    private var writer: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var odometry: FileHandle?
    private var imu: FileHandle?
    private var firstTime: TimeInterval?
    private var frameIndex = 0
    private var wroteMatrix = false
    private var lastGyro = CMRotationRate(x: 0, y: 0, z: 0)

    static var supported: Bool { ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) }

    func startPreview() {
        guard Recorder.supported else { status = "This iPad has no LiDAR scene depth"; return }
        let c = ARWorldTrackingConfiguration()
        c.frameSemantics = [.sceneDepth]  // raw (not smoothed) depth, as Stray Scanner
        if let f = ARWorldTrackingConfiguration.supportedVideoFormats.first(where: {
            $0.imageResolution == CGSize(width: 1920, height: 1440) }) {
            c.videoFormat = f
        }
        session.delegate = self
        session.run(c)
        status = "Preview: fix the iPad on a tripod, whole body and some floor in view"
    }

    func start() {
        let stamp = DateFormatter()
        stamp.dateFormat = "yyyyMMdd_HHmmss"
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let dir = docs.appendingPathComponent("scan_" + stamp.string(from: Date()))
        do {
            for sub in ["depth", "confidence"] {
                try FileManager.default.createDirectory(at: dir.appendingPathComponent(sub),
                                                        withIntermediateDirectories: true)
            }
            odometry = try Recorder.newFile(dir.appendingPathComponent("odometry.csv"),
                "timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy, distortion_center_x, distortion_center_y\n")
            imu = try Recorder.newFile(dir.appendingPathComponent("imu.csv"),
                                       "timestamp, a_x, a_y, a_z, alpha_x, alpha_y, alpha_z\n")
            let w = try AVAssetWriter(outputURL: dir.appendingPathComponent("rgb.mp4"), fileType: .mp4)
            let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
                AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 1920, AVVideoHeightKey: 1440])
            input.expectsMediaDataInRealTime = true
            w.add(input)
            adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: nil)
            writer = w
            videoInput = input
        } catch {
            status = "Cannot create the recording: \(error.localizedDescription)"
            return
        }
        folder = dir
        firstTime = nil
        frameIndex = 0
        wroteMatrix = false
        framesWritten = 0
        framesDropped = 0
        startMotion()
        recording = true
        status = "Recording"
    }

    func stop() {
        recording = false
        motion.stopAccelerometerUpdates()
        motion.stopGyroUpdates()
        let w = writer, input = videoInput, dir = folder
        io.async {
            try? self.odometry?.close()
            try? self.imu?.close()
            input?.markAsFinished()
            w?.finishWriting {
                DispatchQueue.main.async {
                    self.lastFolder = dir
                    self.status = w?.status == .completed
                        ? "Saved \(self.framesWritten) frames (\(self.framesDropped) dropped)"
                        : "Video failed: \(w?.error?.localizedDescription ?? "unknown")"
                }
            }
        }
    }

    private func startMotion() {
        motion.accelerometerUpdateInterval = 0.01
        motion.gyroUpdateInterval = 0.01
        motion.startGyroUpdates(to: OperationQueue()) { [weak self] d, _ in
            if let d = d { self?.io.async { self?.lastGyro = d.rotationRate } }
        }
        motion.startAccelerometerUpdates(to: OperationQueue()) { [weak self] d, _ in
            guard let self = self, let d = d else { return }
            self.io.async {
                let g = self.lastGyro
                self.imu?.write("\(d.timestamp), \(d.acceleration.x), \(d.acceleration.y), \(d.acceleration.z), "
                                + "\(g.x), \(g.y), \(g.z)\n")
            }
        }
    }

    // MARK: ARSessionDelegate

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard recording, let depth = frame.sceneDepth, let writer = writer, let input = videoInput,
              let adaptor = adaptor else { return }
        if firstTime == nil {
            firstTime = frame.timestamp
            writer.startWriting()
            writer.startSession(atSourceTime: .zero)
        }
        // Video first: if it cannot take this frame, skip the whole frame so video, depth and odometry stay aligned.
        let t = CMTime(seconds: frame.timestamp - (firstTime ?? frame.timestamp), preferredTimescale: 600_000)
        guard input.isReadyForMoreMediaData, adaptor.append(frame.capturedImage, withPresentationTime: t) else {
            DispatchQueue.main.async { self.framesDropped += 1 }
            return
        }
        let n = frameIndex
        frameIndex += 1
        let depthMM = Recorder.depthMillimetres(depth.depthMap)
        let conf = depth.confidenceMap.map(Recorder.bytes)
        let k = frame.camera.intrinsics
        let m = frame.camera.transform
        let q = simd_quatf(m)
        let name = String(format: "%06d", n)
        let line = "\(frame.timestamp), \(name), \(m.columns.3.x), \(m.columns.3.y), \(m.columns.3.z), "
            + "\(q.imag.x), \(q.imag.y), \(q.imag.z), \(q.real), "
            + "\(k[0][0]), \(k[1][1]), \(k[2][0]), \(k[2][1]), , \n"
        let writeMatrix = !wroteMatrix
        wroteMatrix = true
        let dir = folder!
        io.async {
            Recorder.writePNG(depthMM.data, width: depthMM.w, height: depthMM.h, bits: 16,
                              to: dir.appendingPathComponent("depth/\(name).png"))
            if let c = conf {
                Recorder.writePNG(c.data, width: c.w, height: c.h, bits: 8,
                                  to: dir.appendingPathComponent("confidence/\(name).png"))
            }
            self.odometry?.write(line)
            if writeMatrix {
                let s = "\(k[0][0]), 0.0, \(k[2][0])\n0.0, \(k[1][1]), \(k[2][1])\n0.0, 0.0, 1.0"
                try? s.write(to: dir.appendingPathComponent("camera_matrix.csv"), atomically: true, encoding: .utf8)
            }
            DispatchQueue.main.async { self.framesWritten = n + 1 }
        }
    }

    // MARK: helpers

    private static func newFile(_ url: URL, _ header: String) throws -> FileHandle {
        FileManager.default.createFile(atPath: url.path, contents: header.data(using: .utf8))
        let h = try FileHandle(forWritingTo: url)
        h.seekToEndOfFile()
        return h
    }

    /// Float32 metres -> UInt16 millimetres (0 for invalid), copied out of the ARFrame's buffer.
    private static func depthMillimetres(_ pb: CVPixelBuffer) -> (data: Data, w: Int, h: Int) {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        let row = CVPixelBufferGetBytesPerRow(pb)
        let base = CVPixelBufferGetBaseAddress(pb)!
        var out = [UInt16](repeating: 0, count: w * h)
        for y in 0..<h {
            let src = (base + y * row).assumingMemoryBound(to: Float32.self)
            for x in 0..<w {
                let m = src[x]
                out[y * w + x] = (m.isFinite && m > 0) ? UInt16(min(m * 1000, 65535)) : 0
            }
        }
        return (out.withUnsafeBufferPointer { Data(buffer: $0) }, w, h)
    }

    /// UInt8 buffer (confidence 0 / 1 / 2) copied out row by row.
    private static func bytes(_ pb: CVPixelBuffer) -> (data: Data, w: Int, h: Int) {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        let row = CVPixelBufferGetBytesPerRow(pb)
        let base = CVPixelBufferGetBaseAddress(pb)!
        var d = Data(capacity: w * h)
        for y in 0..<h { d.append(Data(bytes: base + y * row, count: w)) }
        return (d, w, h)
    }

    /// Grayscale PNG, 8 or 16 bit. 16-bit samples are host order (little-endian): byteOrder16Little.
    private static func writePNG(_ data: Data, width: Int, height: Int, bits: Int, to url: URL) {
        let info: CGBitmapInfo = bits == 16 ? CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue
                                                           | CGBitmapInfo.byteOrder16Little.rawValue)
                                            : CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)
        guard let provider = CGDataProvider(data: data as CFData),
              let img = CGImage(width: width, height: height, bitsPerComponent: bits, bitsPerPixel: bits,
                                bytesPerRow: width * bits / 8, space: CGColorSpaceCreateDeviceGray(),
                                bitmapInfo: info, provider: provider, decode: nil, shouldInterpolate: false,
                                intent: .defaultIntent),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)
        else { return }
        CGImageDestinationAddImage(dest, img, nil)
        CGImageDestinationFinalize(dest)
    }
}

private extension FileHandle {
    func write(_ s: String) { if let d = s.data(using: .utf8) { write(d) } }
}
