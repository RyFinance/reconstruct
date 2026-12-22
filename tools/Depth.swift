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
    let props = CGImageSourceCopyPropertiesAtIndex(image, 0, nil) as? [CFString:Any]
    let orientation = CGImagePropertyOrientation(rawValue: props?[kCGImagePropertyOrientation] as? UInt32 ?? 1) ?? .up
    let aligned = depth.applyingExifOrientation(orientation).converting(toDepthDataType: kCVPixelFormatType_DepthFloat32)
    let pixels = aligned.depthDataMap
    CVPixelBufferLockBaseAddress(pixels, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
    guard let start = CVPixelBufferGetBaseAddress(pixels) else { exit(1) }
    let w = CVPixelBufferGetWidth(pixels), h = CVPixelBufferGetHeight(pixels)
    if CommandLine.arguments.count > 2, let cal = aligned.cameraCalibrationData {
        let dims = cal.intrinsicMatrixReferenceDimensions
        let k = cal.intrinsicMatrix
        let sx = Float(w)/Float(dims.width), sy = Float(h)/Float(dims.height)
        let header: [Float] = [Float(w),Float(h),k[0][0]*sx,k[1][1]*sy,k[2][0]*sx,k[2][1]*sy]
        var map = header.withUnsafeBytes { Data($0) }
        for y in 0..<h {
            let row = start.advanced(by:y*CVPixelBufferGetBytesPerRow(pixels))
            map.append(row.assumingMemoryBound(to:UInt8.self), count:w*4)
        }
        try map.write(to:URL(fileURLWithPath:CommandLine.arguments[2]))
    }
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
