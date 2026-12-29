import Foundation

enum ScopeError: LocalizedError {
    case problem(String)
    var errorDescription: String? { if case let .problem(text) = self { return text }; return nil }
}

struct Measurement: Decodable, Identifiable {
    struct Key: Hashable { let target, format: String; let step: Int }
    let step, calls: Int
    let target, format: String
    let loss_ref, loss, loss_delta, grad_diff_l2, grad_ref_l2: Double
    let grad_rel_l2, grad_cosine, activation_rel_l2, zeroed_fraction: Double?
    let top_param: String?
    let top_share: Double?
    let ref_only, test_only: [String]
    var id: Key { Key(target: target, format: format, step: step) }

    struct Route: Codable {
        let changed, total: Int
    }
    let route_changes: [String: Route]?
    let routing: Route?
    let module_shares: [String: Double]?

    // Require every base key. A reported null differs from an omitted measurement.
    enum Keys: String, CodingKey {
        case top_param, top_share, module_shares, route_changes
        case step, calls, target, format, loss_ref, loss, loss_delta, grad_diff_l2, grad_ref_l2
        case grad_rel_l2, grad_cosine, activation_rel_l2, zeroed_fraction, ref_only, test_only
    }

    init(from decoder: Decoder) throws {
        let fields = try decoder.container(keyedBy: Keys.self)
        route_changes = try fields.decodeIfPresent([String: Route].self, forKey: .route_changes)
        if let routes = route_changes {
            var changed = 0, total = 0
            for (name, item) in routes {
                guard !name.isEmpty, item.changed >= 0, item.changed <= item.total,
                      item.total <= Int.max - total else { throw ScopeError.problem("路由改判计数无效。") }
                total += item.total
                changed += item.changed
            }
            routing = Route(changed: changed, total: total)
        } else { routing = nil }
        module_shares = try fields.decodeIfPresent([String: Double].self, forKey: .module_shares)
        if let shares = module_shares {
            guard shares.allSatisfy({ !$0.key.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty &&
                                     $0.value > 0 && $0.value <= 1 }),
                  shares.values.reduce(0, +) <= 1.000001 else {
                throw ScopeError.problem("模块贡献应是正比例，合计不能超过 100%。")
            }
        }
        top_param = try fields.decodeIfPresent(String.self, forKey: .top_param)
        top_share = try fields.decodeIfPresent(Double.self, forKey: .top_share)
        guard (top_param == nil) == (top_share == nil), (top_share ?? 1) > 0, (top_share ?? 1) <= 1
        else { throw ScopeError.problem("参数贡献占比无效。") }
        step = try fields.decode(Int.self, forKey: .step)
        calls = try fields.decode(Int.self, forKey: .calls)
        target = try fields.decode(String.self, forKey: .target)
        format = try fields.decode(String.self, forKey: .format)
        loss_ref = try fields.decode(Double.self, forKey: .loss_ref)
        loss = try fields.decode(Double.self, forKey: .loss)
        loss_delta = try fields.decode(Double.self, forKey: .loss_delta)
        grad_diff_l2 = try fields.decode(Double.self, forKey: .grad_diff_l2)
        grad_ref_l2 = try fields.decode(Double.self, forKey: .grad_ref_l2)
        grad_rel_l2 = try fields.decode(Double?.self, forKey: .grad_rel_l2)
        grad_cosine = try fields.decode(Double?.self, forKey: .grad_cosine)
        activation_rel_l2 = try fields.decode(Double?.self, forKey: .activation_rel_l2)
        zeroed_fraction = try fields.decode(Double?.self, forKey: .zeroed_fraction)
        ref_only = try fields.decode([String].self, forKey: .ref_only)
        test_only = try fields.decode([String].self, forKey: .test_only)
    }
}

enum Metric: String, CaseIterable {
    case grad = "梯度相对误差", change = "梯度差范数", base = "对照梯度范数", activation = "激活相对误差", loss = "损失绝对变化", zeroed = "归零比例"

    func value(_ row: Measurement) -> Double? {
        switch self {
        case .grad: return row.grad_rel_l2
        case .change: return row.grad_diff_l2
        case .base: return row.grad_ref_l2
        case .activation: return row.activation_rel_l2
        case .loss: return abs(row.loss_delta)
        case .zeroed: return row.zeroed_fraction
        }
    }

    var detail: String {
        switch self {
        case .change: return "测试梯度减去对照梯度后，所得向量的 L₂ 范数。"
        case .base: return "对照梯度的 L₂ 范数是计算梯度相对误差时的分母。"
        case .grad: return "梯度差的 L₂ 范数除以对照梯度的 L₂ 范数。"
        case .activation: return "比较测试组局部输入激活舍入前后的差异，以舍入前的 L₂ 范数为分母。"
        case .loss: return "损失变化取绝对值。下方的 Δ loss 保留正负号。"
        case .zeroed: return "原本非零的输入激活在舍入后变为零的比例。"
        }
    }

    func show(_ value: Double?) -> String {
        guard let value else { return "—" }
        if self == .loss || self == .change || self == .base { return number(value) }
        let percent = value * 100
        return (percent != 0 && abs(percent) < 0.01 ? String(format: "%.2g", percent)
            : String(format: "%.2f", percent)) + "%"
    }
}

func number(_ value: Double?) -> String {
    guard let value else { return "—" }
    return String(format: "%.6g", value)
}

struct Layer: Identifiable {
    let id: String
    let mean: Double?
    let valid, total: Int
}

struct Report: Decodable {
    struct Meta: Decodable {
        let model: String
        let scaling, scope, reference: String
        let seed, steps: Int
        let every: Int?
        let grad_targets: [String]?
        let memory: String?
        let max_modules, planned_updates, updates: Int?
        var coverage: String {
            if let names = grad_targets { return "指定的 \(names.count) 个参数张量" }
            return "全模型可训练参数"
        }
    }

    let schema_version: Int
    let meta: Meta
    let rows: [Measurement]

    static func read(_ url: URL) throws -> Report {
        let data = try Data(contentsOf: url)
        let report = try JSONDecoder().decode(Report.self, from: data)
        guard report.schema_version == 1, !report.rows.isEmpty,
              Set(report.rows.map(\.step)).count == report.meta.steps,
              (report.meta.every ?? 1) > 0, (report.meta.max_modules ?? 1) > 0,
              report.meta.memory.map({ ["shared","copy"].contains($0) }) ?? true,
              report.meta.grad_targets.map({ names in
                  !names.isEmpty && Set(names).count == names.count &&
                  names.allSatisfy { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
              }) ?? true,
              ["fp32","bf16"].contains(report.meta.reference),
              ["tensor","row"].contains(report.meta.scaling),
              ["single","joint"].contains(report.meta.scope)
        else { throw ScopeError.problem("需要有效的 PrecisionScope v1 报告，含至少一次观测。") }
        var seen = Set<Measurement.Key>()
        for r in report.rows {
            guard r.step >= 0, r.calls > 0, !r.target.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  ["bf16","e4m3fn","e5m2"].contains(r.format), r.format != report.meta.reference,
                  seen.insert(r.id).inserted, (r.grad_rel_l2 ?? 0) >= 0, (r.activation_rel_l2 ?? 0) >= 0,
                  r.grad_diff_l2 >= 0, r.grad_ref_l2 >= 0, abs(r.grad_cosine ?? 0) <= 1.000001,
                  (0...1).contains(r.zeroed_fraction ?? 0)
            else { throw ScopeError.problem("第 \(r.step) 步有重复或无效的观测。") }
        }
        return report
    }

    var formats: [String] { Set(rows.map(\.format)).sorted() }
    var checkpoints: [Int] { Set(rows.map(\.step)).sorted() }

    func ranking(_ format: String, _ metric: Metric, ascending: Bool) -> [Layer] {
        let groups = Dictionary(grouping: rows.filter { $0.format == format }, by: \.target)
        return groups.map { name, group in
            let values = group.compactMap { metric.value($0) }
            let avg = values.isEmpty ? nil : values.reduce(0, +) / Double(values.count)
            return Layer(id: name, mean: avg, valid: values.count, total: group.count)
        }.sorted { a, b in
            if a.mean == b.mean { return a.id < b.id }
            guard let av = a.mean else { return false }
            guard let bv = b.mean else { return true }
            return ascending ? av < bv : av > bv
        }
    }

    func exportCSV(to url: URL) throws {
        func quote(_ text: String) -> String {
            let guardFormula = text.trimmingCharacters(in: .whitespacesAndNewlines)
                .first.map { "=+-@".contains($0) } ?? false
            return "\"" + (guardFormula ? "'" : "") + text.replacingOccurrences(of: "\"", with: "\"\"") + "\""
        }
        func list(_ names: [String]) throws -> String {
            quote(String(decoding: try JSONEncoder().encode(names), as: UTF8.self))
        }
        var csv = "step,target,format,loss_ref,loss,loss_delta,grad_rel_l2,grad_cosine,grad_diff_l2,grad_ref_l2,activation_rel_l2,zeroed_fraction,calls,ref_only,test_only,top_param,top_share,module_shares,route_changes\r\n"
        for r in rows {
            let numbers: [Double?] = [r.loss_ref, r.loss, r.loss_delta, r.grad_rel_l2, r.grad_cosine,
                                      r.grad_diff_l2, r.grad_ref_l2, r.activation_rel_l2, r.zeroed_fraction]
            var fields = [String(r.step), quote(r.target), r.format]
            fields += numbers.map { $0.map { String($0) } ?? "" }
            fields += [String(r.calls), try list(r.ref_only), try list(r.test_only)]
            fields += [quote(r.top_param ?? ""), r.top_share.map { String($0) } ?? ""]
            if let shares = r.module_shares {
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.sortedKeys]
                fields.append(quote(String(decoding: try encoder.encode(shares), as: UTF8.self)))
            } else { fields.append("") }
            if let routes = r.route_changes {
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.sortedKeys]
                fields.append(quote(String(decoding: try encoder.encode(routes), as: UTF8.self)))
            } else { fields.append("") }
            csv += fields.joined(separator: ",") + "\r\n"
        }
        try csv.write(to: url, atomically: true, encoding: .utf8)
    }
}
