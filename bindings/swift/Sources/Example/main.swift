// Encodes a gradient losslessly, reads it back and checks every sample; then describes a file.
import PrimeJPEG

let w = 64, h = 48
let rgb = (0..<w * h * 3).map { UInt8(truncatingIfNeeded: $0 * 7) }
var eo = EncodeOptions()
eo.lossless = true
eo.jp2 = true
let file = try Document.encode(rgb, width: UInt32(w), height: UInt32(h), components: 3, options: eo)
let doc = try Document(data: file)
let info = try doc.info()
var raw = DecodeOptions()
raw.colour = false
let same = try doc.decode(raw).samples == rgb
print(
    "primejpeg \(Document.version): \(info.width)x\(info.height), \(info.components) components, lossless round trip \(same ? "exact" : "DIFFERS")"
)
guard same else { fatalError("round trip differs") }
if CommandLine.arguments.count > 1 {
    var half = DecodeOptions()
    half.reduce = 1
    let img = try Document(path: CommandLine.arguments[1]).decode(half)
    print("\(CommandLine.arguments[1]) at half size: \(img.width)x\(img.height), \(img.channels) channels")
}
do {
    _ = try Document(data: [1, 2, 3])
    fatalError("junk accepted")
} catch {
    print("junk refused: \(error)")
}
