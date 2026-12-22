import Foundation
import Vision
import CoreImage

let url = URL(fileURLWithPath: CommandLine.arguments[1])
let handler = VNImageRequestHandler(url: url)
let classifier = VNClassifyImageRequest()
try handler.perform([classifier])
var result: [String: Float] = [:]
for observation in (classifier.results ?? []).prefix(40) where observation.confidence > 0.015 {
    result[observation.identifier] = observation.confidence
}
if #available(macOS 14.0, *), CommandLine.arguments.count > 2 {
    let request = VNGenerateForegroundInstanceMaskRequest()
    do {
        try handler.perform([request])
        if let mask = request.results?.first {
            let buffer = mask.instanceMask
            CVPixelBufferLockBaseAddress(buffer, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
            let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer)
            if let base = CVPixelBufferGetBaseAddress(buffer) {
                var data = Data("P5\n\(width) \(height)\n255\n".utf8)
                for i in 0..<height {
                    data.append(base.advanced(by: i * CVPixelBufferGetBytesPerRow(buffer)).assumingMemoryBound(to: UInt8.self),count:width)
                }
                try data.write(to:URL(fileURLWithPath:CommandLine.arguments[2]))
            }
        }
    } catch { /* use the geometric fallback */ }
}
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject:result))
