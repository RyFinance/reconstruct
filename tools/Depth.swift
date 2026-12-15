// Read only explicit auxiliary depth. Disparity and relative maps are not metre scales.
import Foundation
import ImageIO
import AVFoundation

let url = URL(fileURLWithPath: CommandLine.arguments[1])
guard let image = CGImageSourceCreateWithURL(url as CFURL, nil) else { exit(1) }
for kind in [kCGImageAuxiliaryDataTypeDepth, kCGImageAuxiliaryDataTypeDisparity] {
    guard let data = CGImageSourceCopyAuxiliaryDataInfoAtIndex(image, 0, kind) as? [AnyHashable: Any],
          let depth = try? AVDepthData(fromDictionaryRepresentation: data) else { continue }
    guard depth.depthDataAccuracy == .absolute else {
        print("Relative depth • no metric scale")
        exit(0)
    }
    let pixels = depth.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32).depthDataMap
    CVPixelBufferLockBaseAddress(pixels, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
    guard let start = CVPixelBufferGetBaseAddress(pixels) else { exit(1) }
    let w = CVPixelBufferGetWidth(pixels), h = CVPixelBufferGetHeight(pixels)
    var samples = [Float]()
    for y in (h*2/5)..<(h*3/5) {
        let row = start.advanced(by: y*CVPixelBufferGetBytesPerRow(pixels)).assumingMemoryBound(to: Float.self)
        for x in (w*2/5)..<(w*3/5) where row[x].isFinite && row[x] > 0 { samples.append(row[x]) }
    }
    guard samples.count > 20 else { break }
    samples.sort()
    print(String(format: "Centre range ≈ %.2f m", samples[samples.count/2]))
    exit(0)
}
print("No usable depth map")
