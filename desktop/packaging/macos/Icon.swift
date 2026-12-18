import AppKit

let folder = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
for size in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let pixels = size * scale
        let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
        let factor = CGFloat(pixels) / 1024.0
        NSGraphicsContext.current!.cgContext.scaleBy(x: factor, y: factor)
        let tile = NSBezierPath(roundedRect: NSRect(x: 100, y: 100, width: 824, height: 824), xRadius: 186, yRadius: 186)
        NSGradient(starting: NSColor(srgbRed: 0.04, green: 0.18, blue: 0.17, alpha: 1),
                   ending: NSColor(srgbRed: 0.04, green: 0.37, blue: 0.32, alpha: 1))?.draw(in: tile, angle: 90)
        NSColor(srgbRed: 0.70, green: 1, blue: 0.88, alpha: 1).setStroke()
        for (index, height) in [105, 320, 495, 295, 105].enumerated() {
            let path = NSBezierPath()
            path.lineWidth = 70
            path.lineCapStyle = .round
            let x = CGFloat(index * 128 + 256)
            path.move(to: NSPoint(x: x, y: 512 - CGFloat(height) / 2))
            path.line(to: NSPoint(x: x, y: 512 + CGFloat(height) / 2))
            path.stroke()
        }
        NSGraphicsContext.restoreGraphicsState()
        let name = "icon_\(size)x\(size)" + (scale == 2 ? "@2x" : "") + ".png"
        try bitmap.representation(using: .png, properties: [:])!.write(to: folder.appendingPathComponent(name))
    }
}
