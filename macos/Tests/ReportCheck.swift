import Foundation

@main
struct ReportCheck {
    static func main() throws {
        let sample = URL(fileURLWithPath: CommandLine.arguments[1])
        let directory = URL(fileURLWithPath: CommandLine.arguments[2])
        let report = try Report.read(sample)
        let fmt = "e4m3fn"
        let ordered = report.ranking(fmt, .grad, ascending: false)
        precondition(report.formats == ["bf16", "e4m3fn", "e5m2"])
        precondition(ordered.count > 1 && report.checkpoints.count > 1)
        let values = ordered.compactMap(\.mean)
        precondition(values == values.sorted(by: >))
        let flipped = report.ranking(fmt, .grad, ascending: true).compactMap(\.mean)
        precondition(flipped == values.sorted())

        let flat = directory.appendingPathComponent("measurements.csv")
        try report.exportCSV(to: flat)
        let lines = try String(contentsOf: flat, encoding: .utf8).components(separatedBy: "\r\n")
        precondition(lines.count == report.rows.count + 2)

        var raw = try JSONSerialization.jsonObject(with: Data(contentsOf: sample)) as! [String: Any]
        var meta = raw["meta"] as! [String: Any]
        var row = (raw["rows"] as! [[String: Any]])[0]
        meta["steps"] = 1
        raw["meta"] = meta
        row["grad_rel_l2"] = NSNull()
        row["target"] = "=unexpected"
        let custom = directory.appendingPathComponent("custom.json")
        raw["rows"] = [row]
        try JSONSerialization.data(withJSONObject: raw).write(to: custom)
        let single = try Report.read(custom)
        let layer = single.ranking(single.formats[0], .grad, ascending: false)[0]
        precondition(layer.valid == 0 && layer.mean == nil)
        let escaped = directory.appendingPathComponent("escaped.csv")
        try single.exportCSV(to: escaped)
        let contents = try String(contentsOf: escaped, encoding: .utf8)
        precondition(contents.contains("'=unexpected"))
        raw["rows"] = [row, row]
        try JSONSerialization.data(withJSONObject: raw).write(to: custom)
        precondition((try? Report.read(custom)) == nil)
        row["grad_rel_l2"] = nil
        raw["rows"] = [row]
        try JSONSerialization.data(withJSONObject: raw).write(to: custom)
        precondition((try? Report.read(custom)) == nil)
        print("Reader OK: \(report.rows.count) rows, \(ordered.count) targets, \(report.checkpoints.count) checkpoints")
        print("CSV, sorting, undefined ratios and duplicate rejection OK")
    }
}
