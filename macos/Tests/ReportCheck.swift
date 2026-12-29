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
        if CommandLine.arguments.count > 3 {
            let trace = try Report.read(URL(fileURLWithPath: CommandLine.arguments[3]))
            precondition(trace.rows.contains { $0.module_shares != nil })
            print("Trace fixture OK: \(trace.rows.count) rows, \(trace.meta.steps) sampled checkpoints")
        }
        try checkTrace(template: raw, meta: meta, row: row, file: custom, export: escaped)
        print("Reader OK: \(report.rows.count) rows, \(ordered.count) targets, \(report.checkpoints.count) checkpoints")
        print("CSV, sorting, undefined ratios and duplicate rejection OK")
    }

    static func checkTrace(template: [String: Any], meta: [String: Any], row: [String: Any],
                           file: URL, export: URL) throws {
        var object = template
        var config = meta
        config["steps"] = 5
        config["memory"] = "shared"
        config["every"] = 3
        config["grad_targets"] = ["encoder.weight", "head.bias"]
        object["meta"] = config
        var first = row
        first["step"] = 0
        first["grad_rel_l2"] = 0.7
        first["target"] = "encoder"
        first["format"] = "e4m3fn"
        first["module_shares"] = ["encoder": 0.8, "head": 0.17]
        first["route_changes"] = ["gate.0": ["changed": 1, "total": 5],
                                  "gate.1": ["changed": 2, "total": 5]]
        var second = first
        second["step"] = 3
        second["module_shares"] = ["head": 0.65, "stem": 0.24]
        var gap = first
        gap["step"] = 6
        gap["format"] = "e5m2"
        var identical = first
        identical["step"] = 9
        identical["grad_diff_l2"] = 0.0
        identical["grad_rel_l2"] = 0.0
        identical["top_param"] = NSNull()
        identical["top_share"] = NSNull()
        identical["module_shares"] = [String: Double]()
        var legacy = first
        legacy["step"] = 10
        legacy["module_shares"] = nil
        legacy["route_changes"] = nil
        object["rows"] = [identical, gap, first, legacy, second]
        try JSONSerialization.data(withJSONObject: object).write(to: file)
        let report = try Report.read(file)
        precondition(report.meta.grad_targets?.count == 2 && report.meta.every == 3)
        let t = ModuleTrace(rows: report.rows, format: "e4m3fn", steps: report.checkpoints)
        precondition(t.names == ["encoder", "head", "stem"])
        precondition(t.steps == [0, 3, 6, 9, 10])
        precondition(t.leader(at: 0)?.name == "encoder" && t.leader(at: 3)?.name == "head")
        precondition(t.cell("encoder", at: 0) == .measured(0.8))
        precondition(t.cell("encoder", at: 3) == .unlisted)
        precondition(t.cell("encoder", at: 6) == .missing)
        precondition(t.cell("encoder", at: 9) == .zeroDifference)
        precondition(t.cell("encoder", at: 10) == .unavailable)
        precondition(report.rows[0].routing?.changed == 3 && report.rows[0].routing?.total == 10)
        try report.exportCSV(to: export)
        let csv = try String(contentsOf: export, encoding: .utf8)
        precondition(csv.contains("module_shares") && csv.contains("gate.1"))
        config["steps"] = 1
        object["meta"] = config
        for invalid in [["head": 1.01], ["head": -0.4], ["a": 0.65, "b": 0.6], ["b": 0.0]] {
            var bad = first
            bad["module_shares"] = invalid
            object["rows"] = [bad]
            try JSONSerialization.data(withJSONObject: object).write(to: file)
            precondition((try? Report.read(file)) == nil)
        }
        first["route_changes"] = ["gate": ["changed": 6, "total": 5]]
        object["rows"] = [first]
        try JSONSerialization.data(withJSONObject: object).write(to: file)
        precondition((try? Report.read(file)) == nil)
        print("Module heatmap states, sampled steps, gradients and routing checks OK")
    }
}
