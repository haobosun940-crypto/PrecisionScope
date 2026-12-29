import AppKit

let folder = URL(fileURLWithPath: CommandLine.arguments[1])
try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
for size in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let n = size * scale
        let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: n, pixelsHigh: n,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
        NSGraphicsContext.current!.cgContext.scaleBy(x: CGFloat(n)/1024, y: CGFloat(n)/1024)
        let box = NSBezierPath(roundedRect: NSRect(x: 74, y: 74, width: 876, height: 876),
                               xRadius: 204, yRadius: 204)
        let teal = NSColor(srgbRed: 0.04, green: 0.47, blue: 0.50, alpha: 1)
        let deep = NSColor(srgbRed: 0.04, green: 0.09, blue: 0.23, alpha: 1)
        NSGradient(starting: teal, ending: deep)!.draw(in: box, angle: -70)
        let mint = NSColor(srgbRed: 0.38, green: 1, blue: 0.81, alpha: 1)
        for (height, color) in [(CGFloat(721), NSColor.white), (CGFloat(482), mint)] {
            let curve = NSBezierPath()
            curve.move(to: NSPoint(x: 197, y: 328))
            curve.curve(to: NSPoint(x: 825, y: height),
                        controlPoint1: NSPoint(x: 393, y: 757),
                        controlPoint2: NSPoint(x: 531, y: height - 330))
            curve.lineWidth = 58
            curve.lineCapStyle = .round
            color.setStroke()
            curve.stroke()
            color.setFill()
            NSBezierPath(ovalIn: NSRect(x: 764, y: height - 61, width: 122, height: 122)).fill()
        }
        NSGraphicsContext.restoreGraphicsState()
        let suffix = scale == 1 ? "" : "@2x"
        let file = folder.appendingPathComponent("icon_\(size)x\(size)\(suffix).png")
        try bitmap.representation(using: .png, properties: [:])!.write(to: file)
    }
}
