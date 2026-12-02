import CoreGraphics
import Foundation
import Vision

let arguments = CommandLine.arguments
guard arguments.count == 3, let number = Int(arguments[2]), number >= 1,
      let document = CGPDFDocument(URL(fileURLWithPath: arguments[1]) as CFURL),
      let page = document.page(at: number) else {
    exit(1)
}

let bounds = page.getBoxRect(.cropBox)
let scale = min(3, 2400 / max(bounds.width, bounds.height))
let width = Int((bounds.width * scale).rounded(.up))
let height = Int((bounds.height * scale).rounded(.up))
guard let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                              bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                              bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
    exit(2)
}
let frame = CGRect(x: 0, y: 0, width: width, height: height)
context.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
context.fill(frame)
context.concatenate(page.getDrawingTransform(.cropBox, rect: frame, rotate: 0, preserveAspectRatio: true))
context.drawPDFPage(page)
guard let bitmap = context.makeImage() else {
    exit(2)
}

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.recognitionLanguages = ["en-US", "ko-KR"]
request.usesLanguageCorrection = false
do {
    if #available(macOS 14.0, *), let cpu = try request.supportedComputeStageDevices[.main]?.first(where: {
        String(describing: type(of: $0)).contains("CPU")
    }) {
        request.setComputeDevice(cpu, for: .main)
    }
    try VNImageRequestHandler(cgImage: bitmap).perform([request])
    for observation in request.results ?? [] {
        if let candidate = observation.topCandidates(1).first, candidate.confidence >= 0.5 {
            print(candidate.string)
        }
    }
} catch {
    let failure = error as NSError
    FileHandle.standardError.write(Data("\(failure.domain) \(failure.code)\n".utf8))
    exit(3)
}
