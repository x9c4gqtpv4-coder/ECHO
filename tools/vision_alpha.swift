// Use the canonical sRGB buffer for one synchronous request. No intermediate PNG.
import Foundation
import Vision
import CoreImage
import CoreVideo

private let context = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])

@_cdecl("echo_vision_v1")
public func visionAlpha(_ rgb: UnsafeRawPointer, _ width: Int32, _ height: Int32,
                        _ output: UnsafeMutableRawPointer) -> Int32 {
    return coverage(rgb, width, height, output, object: false)
}

@_cdecl("echo_object_v1")
public func objectAlpha(_ rgb: UnsafeRawPointer, _ width: Int32, _ height: Int32,
                        _ output: UnsafeMutableRawPointer) -> Int32 {
    return coverage(rgb, width, height, output, object: true)
}

private func coverage(_ rgb: UnsafeRawPointer, _ width: Int32, _ height: Int32,
                      _ output: UnsafeMutableRawPointer, object: Bool) -> Int32 {
    return autoreleasepool {
        let w = Int(width), h = Int(height)
        guard w > 0, h > 0, w*h <= 32000000,
              let provider = CGDataProvider(data: Data(bytes: rgb, count: w*h*3) as CFData),
              let image = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 24,
                  bytesPerRow: w*3, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
              else { return 1 }
        let handler = VNImageRequestHandler(cgImage: image, orientation: .up)
        do {
            let pixels: CVPixelBuffer
            if object {
                let request = VNGenerateForegroundInstanceMaskRequest()
                try handler.perform([request])
                guard let item = request.results?.first, item.allInstances.count == 1 else { return 2 }
                pixels = try item.generateScaledMaskForImage(forInstances: item.allInstances, from: handler)
            } else {
                let request = VNGeneratePersonSegmentationRequest()
                request.qualityLevel = .accurate
                request.outputPixelFormat = kCVPixelFormatType_OneComponent8
                try handler.perform([request])
                guard let item = request.results?.first else { return 2 }
                pixels = item.pixelBuffer
            }
            let mask = CIImage(cvPixelBuffer: pixels)
            let sized = mask.transformed(by: CGAffineTransform(scaleX: CGFloat(w)/mask.extent.width,
                                                                 y: CGFloat(h)/mask.extent.height))
            context.render(sized, toBitmap: output, rowBytes: w, bounds: CGRect(x:0,y:0,width:w,height:h),
                           format: .L8, colorSpace: nil)
            return 0
        } catch { return 3 }
    }
}
