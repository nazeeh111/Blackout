import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

// Draw an eclipse and the transit line from the app mark at each icon resolution.
let out = URL(fileURLWithPath: CommandLine.arguments[1])
try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
for size in [16, 32, 128, 256, 512] {
  for factor in [1, 2] {
    let n = size * factor
    let c = CGContext(
      data: nil, width: n, height: n, bitsPerComponent: 8, bytesPerRow: 0,
      space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    let scale = CGFloat(n) / 1024
    c.scaleBy(x: scale, y: scale)
    c.addPath(
      CGPath(
        roundedRect: CGRect(x: 91, y: 91, width: 842, height: 842), cornerWidth: 187,
        cornerHeight: 187, transform: nil))
    c.clip()
    let colors = [
      CGColor(red: 0.88, green: 0.24, blue: 0.08, alpha: 1),
      CGColor(red: 0.25, green: 0.09, blue: 0.19, alpha: 1),
      CGColor(red: 0.015, green: 0.035, blue: 0.1, alpha: 1),
    ]
    let g = CGGradient(
      colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: colors as CFArray,
      locations: [0, 0.34, 1])!
    c.drawRadialGradient(
      g, startCenter: CGPoint(x: 544, y: 464), startRadius: 226, endCenter: CGPoint(x: 512, y: 512),
      endRadius: 425, options: .drawsAfterEndLocation)
    c.setFillColor(CGColor(red: 0.023, green: 0.048, blue: 0.118, alpha: 1))
    c.setStrokeColor(CGColor(red: 1, green: 0.64, blue: 0.34, alpha: 1))
    c.setLineWidth(n < 64 ? 52 : 33)
    c.addEllipse(in: CGRect(x: 249, y: 249, width: 526, height: 526))
    c.drawPath(using: .fillStroke)
    c.setLineWidth(90)
    c.setStrokeColor(CGColor(red: 0.023, green: 0.048, blue: 0.118, alpha: 1))
    c.move(to: CGPoint(x: 199, y: 372))
    c.addLine(to: CGPoint(x: 824, y: 655))
    c.strokePath()
    c.setFillColor(CGColor(red: 1, green: 0.76, blue: 0.46, alpha: 1))
    c.move(to: CGPoint(x: 136, y: 346))
    c.addLine(to: CGPoint(x: 461, y: 547))
    c.addLine(to: CGPoint(x: 899, y: 679))
    c.addLine(to: CGPoint(x: 575, y: 471))
    c.closePath()
    c.fillPath()
    let url = out.appendingPathComponent(
      "icon_\(size)x\(size)" + (factor == 2 ? "@2x" : "") + ".png")
    let dest = CGImageDestinationCreateWithURL(
      url as CFURL, UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, c.makeImage()!, nil)
    precondition(CGImageDestinationFinalize(dest))
  }
}
