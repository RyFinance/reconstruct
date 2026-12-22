import ARKit
import CoreImage
import SwiftUI

// Buffers, intrinsics and RGB are stored in the sensor's native orientation.
struct Snapshot: Codable {
    let width, height: Int
    let intrinsics: [Float]
    let transform: [Float]
    let timestamp: Double
    let jpeg, metres, confidence: Data
}
struct Survey: Encodable {
    let version = 1
    var frames: [Snapshot] = []
}

struct Preview: UIViewRepresentable {
    let session: ARSession
    func makeUIView(context: Context) -> ARSCNView {
        let preview = ARSCNView(frame: .zero)
        preview.session = session
        return preview
    }
    func updateUIView(_ view: ARSCNView, context: Context) {}
}

@MainActor
final class Recorder: ObservableObject {
    let session = ARSession()
    private let context = CIContext()
    private var survey = Survey()
    @Published var message = "Move slowly. Keep the subject in view."
    @Published var file: URL?
    @Published var count = 0
    private let hasDepth = ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)

    func start() {
        guard ARWorldTrackingConfiguration.isSupported else {
            message = "World tracking unavailable on this device."
            return
        }
        let config = ARWorldTrackingConfiguration()
        if hasDepth { config.frameSemantics.insert(.sceneDepth) }
        session.run(config)
        message = hasDepth ? "Hold in landscape. Move between captures." : "Photo only. This device has no scene depth."
    }

    func reset() {
        survey = Survey()
        file = nil
        count = 0
        message = "Ready for a new subject."
    }

    private func packed(_ image: CVPixelBuffer, stride: Int) -> Data? {
        guard CVPixelBufferLockBaseAddress(image, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(image) else { return nil }
        var data = Data()
        for row in 0..<CVPixelBufferGetHeight(image) {
            let ptr = base.advanced(by: row * CVPixelBufferGetBytesPerRow(image))
            data.append(ptr.assumingMemoryBound(to: UInt8.self), count: CVPixelBufferGetWidth(image)*stride)
        }
        return data
    }

    func capture() {
        guard let frame = session.currentFrame else { message = "Waiting for the camera."; return }
        guard case .normal = frame.camera.trackingState else {
            message = "Tracking is limited. Slow down or add light."
            return
        }
        guard let jpeg = context.jpegRepresentation(of: CIImage(cvPixelBuffer: frame.capturedImage),
                                                colorSpace: CGColorSpaceCreateDeviceRGB()) else {
            message = "Could not encode this frame."
            return
        }
        do {
            let base = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            if !hasDepth {
                let url = base.appendingPathExtension("jpg")
                try jpeg.write(to: url, options: .atomic)
                file = url
                message = "Single photograph ready to share."
                return
            }
            guard count<16 else { message = "Share this set before starting another."; return }
            guard let data = frame.sceneDepth, let confidence = data.confidenceMap,
                  let depths = packed(data.depthMap, stride: 4), let scores = packed(confidence,stride: 1) else {
                message = "Waiting for depth and confidence data."
                return
            }
            let w = CVPixelBufferGetWidth(data.depthMap), h = CVPixelBufferGetHeight(data.depthMap)
            let reliable = scores.filter { $0 >= 1 }.count
            guard reliable > w*h/6 else { message = "Low depth confidence. Move closer."; return }
            let camera = frame.camera, K = camera.intrinsics, pose = camera.transform
            let sx = Float(w)/Float(camera.imageResolution.width)
            let sy = Float(h)/Float(camera.imageResolution.height)
            var matrix: [Float] = []
            for row in 0..<4 { for col in 0..<4 { matrix.append(pose[col][row]) } }
            let snapshot = Snapshot(width: w, height: h, intrinsics: [K[0][0]*sx,K[1][1]*sy,K[2][0]*sx,K[2][1]*sy],
                                    transform: matrix,timestamp:frame.timestamp,jpeg:jpeg,metres:depths,confidence:scores)
            var next = survey
            next.frames.append(snapshot)
            let url = base.appendingPathExtension("rscan")
            try JSONEncoder().encode(next).write(to:url,options:.atomic)
            if let old = file { try? FileManager.default.removeItem(at:old) }
            survey = next
            count = survey.frames.count
            file = url
            message = "\(100*reliable/(w*h))% depth support. Keep overlapping views."
        } catch { message = error.localizedDescription }
    }
}

@main
struct ReconstructCapture: App {
    @StateObject private var recorder = Recorder()
    var body: some Scene {
        WindowGroup {
            ZStack(alignment: .bottom) {
                Preview(session:recorder.session).ignoresSafeArea()
                VStack {
                    Text(recorder.message).font(.callout)
                    HStack {
                        Button("New set") { recorder.reset() }
                        Button("Capture  \(recorder.count)") { recorder.capture() }.buttonStyle(.borderedProminent)
                        if let file = recorder.file { ShareLink("Share",item:file) }
                    }
                }.padding().background(Color.black.opacity(0.8)).foregroundColor(.white)
            }.onAppear { recorder.start() }.onDisappear { recorder.session.pause() }
        }
    }
}
